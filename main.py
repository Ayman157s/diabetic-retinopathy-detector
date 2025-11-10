import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
import random

# Preprocessing

def preprocess_image(img, size=(512, 512)):
    """Paper-style: resize, use green channel, gaussian blur, CLAHE"""
    img_resized = cv2.resize(img, size)
    g = img_resized[:, :, 1]  # green channel
    g_blur = cv2.GaussianBlur(g, (5,5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g_clahe = clahe.apply(g_blur)
    return img_resized, g_clahe

def histogram_roi_mask(img_resized):
    """Histogram-based ROI segmentation (paper-style). Returns mask (uint8 0/255)."""
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
    closed = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest).astype(np.uint8) * 255
    else:
        mask = closed
    # smooth edges
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7)))
    return mask

# Heuristic lesion detectors

def detect_exudates(img_resized, green_clahe, roi_mask,
                     bright_thresh=None, min_area=20, max_area=2000):
    """
    Exudates = small-to-medium bright blobs.
    Returns list of bounding boxes (x,y,w,h).
    """
    # use normalized intensity from green CLAHE
    img = green_clahe
    if bright_thresh is None:
        # threshold as high-percentile inside ROI (adaptable)
        vals = img[roi_mask>0]
        if vals.size == 0:
            t = 200
        else:
            t = max(180, int(np.percentile(vals, 92)))
    else:
        t = bright_thresh

    _, bw = cv2.threshold(img, t, 255, cv2.THRESH_BINARY)
    # small opening to remove noise, then closing to connect fragments
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    bw = cv2.bitwise_and(bw, bw, mask=roi_mask)
    # connected components
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        boxes.append((x,y,w,h))
    return boxes

def detect_hemorrhages(img_resized, green_clahe, roi_mask,
                       dark_thresh=None, min_area=80, max_area=5000):
    """
    Hemorrhages = darker medium-to-large blobs.
    Returns bounding boxes.
    """
    img = green_clahe
    # adaptive threshold for dark: take low percentile inside ROI
    vals = img[roi_mask>0]
    if dark_thresh is None:
        if vals.size == 0:
            t = 80
        else:
            t = min(90, int(np.percentile(vals, 15)))
    else:
        t = dark_thresh

    # dark regions => invert and threshold bright
    img_inv = 255 - img
    _, bw = cv2.threshold(img_inv, 255 - t, 255, cv2.THRESH_BINARY)
    # morphological cleanup
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    bw = cv2.bitwise_and(bw, bw, mask=roi_mask)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue
        x = stats[i, cv2.CC_STAT_LEFT]; y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]; h = stats[i, cv2.CC_STAT_HEIGHT]
        boxes.append((x,y,w,h))
    return boxes

def detect_microaneurysms(img_resized, green_clahe, roi_mask,
                          dark_thresh=None, min_area=3, max_area=80):
    """
    Microaneurysms = very small dark dots.
    We use morphological top-hat on inverted image or small-blob detection.
    """
    img = green_clahe
    img_inv = 255 - img
    # Use top-hat to emphasize small bright blobs in inverted (i.e., dark dots)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    tophat = cv2.morphologyEx(img_inv, cv2.MORPH_TOPHAT, kernel)
    # threshold using percentile
    vals = tophat[roi_mask>0]
    if vals.size == 0:
        t = 30
    else:
        t = int(np.percentile(vals, 95))
        t = max(20, t)
    _, bw = cv2.threshold(tophat, t, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    bw = cv2.bitwise_and(bw, bw, mask=roi_mask)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue
        x = stats[i, cv2.CC_STAT_LEFT]; y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]; h = stats[i, cv2.CC_STAT_HEIGHT]
        boxes.append((x,y,w,h))
    return boxes

def detect_soft_exudates(img_resized, green_clahe, roi_mask,
                         bright_thresh=None, min_area=200, max_area=10000):
    """
    Soft exudates (cotton wool spots) are larger, pale regions.
    We'll detect by thresholding bright regions but filtering by lower texture.
    """
    img = green_clahe
    vals = img[roi_mask>0]
    if vals.size == 0:
        t = 170
    else:
        t = int(np.percentile(vals, 88))
    _, bw = cv2.threshold(img, t, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    bw = cv2.bitwise_and(bw, bw, mask=roi_mask)
    # Remove small bright exudates (handled earlier) - keep larger regions
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue
        x = stats[i, cv2.CC_STAT_LEFT]; y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]; h = stats[i, cv2.CC_STAT_HEIGHT]
        boxes.append((x,y,w,h))
    return boxes

# Visualization

COLOR_EX = (0,255,255)   # yellow (BGR)
COLOR_HE = (255,0,255)   # pink
COLOR_MA = (255,0,0)     # blue
COLOR_SE = (0,255,0)     # green

def draw_boxes(image, boxes, color, thickness=2):
    for (x,y,w,h) in boxes:
        cv2.rectangle(image, (x,y), (x+w, y+h), color, thickness)

def process_folder(input_folder, output_folder_visual, out_preprocessed_folder=None, visualize_first=True):
    os.makedirs(output_folder_visual, exist_ok=True)
    if out_preprocessed_folder:
        os.makedirs(out_preprocessed_folder, exist_ok=True)

    files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff'))]
    files.sort()
    first = True
    for fname in files:
        path = os.path.join(input_folder, fname)
        img = cv2.imread(path)
        if img is None:
            continue

        img_resized, gclahe = preprocess_image(img, size=(512,512))
        mask = histogram_roi_mask(img_resized)

        # Detect lesions
        boxes_ex = detect_exudates(img_resized, gclahe, mask)
        boxes_he = detect_hemorrhages(img_resized, gclahe, mask)
        boxes_ma = detect_microaneurysms(img_resized, gclahe, mask)
        boxes_se = detect_soft_exudates(img_resized, gclahe, mask)

        # Build visualization overlay
        vis = img_resized.copy()
        draw_boxes(vis, boxes_ex, COLOR_EX, 2)   # exudates -> yellow
        draw_boxes(vis, boxes_he, COLOR_HE, 2)   # hemorrhages -> pink
        draw_boxes(vis, boxes_ma, COLOR_MA, 1)   # microaneurysms -> blue
        draw_boxes(vis, boxes_se, COLOR_SE, 2)   # soft exudates -> green

        # Add legend text
        legend_y = 20
        cv2.putText(vis, "Yellow: Exudates", (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_EX, 1)
        cv2.putText(vis, "Pink: Hemorrhages", (10, legend_y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_HE, 1)
        cv2.putText(vis, "Blue: Microaneurysms", (10, legend_y+36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_MA, 1)
        cv2.putText(vis, "Green: Soft exudates", (10, legend_y+54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_SE, 1)

        # Save visualization
        out_vpath = os.path.join(output_folder_visual, fname)
        cv2.imwrite(out_vpath, vis)

        # Optionally save preprocessed image for inspection
        if out_preprocessed_folder:
            cv2.imwrite(os.path.join(out_preprocessed_folder, fname), gclahe)

        # Show first image inline
        if first and visualize_first:
            first = False
            # convert BGR->RGB for matplotlib
            plt.figure(figsize=(12,6))
            plt.subplot(1,3,1)
            plt.title("Original")
            plt.imshow(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.subplot(1,3,2)
            plt.title("Preprocessed (green+CLAHE)")
            plt.imshow(gclahe, cmap='gray')
            plt.axis("off")
            plt.subplot(1,3,3)
            plt.title("Detection (color-coded boxes)")
            plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.show()

    print(f"Processed {len(files)} images. Visual outputs saved to: {output_folder_visual}")
    if out_preprocessed_folder:
        print(f"Preprocessed images saved to: {out_preprocessed_folder}")


# Example usage

if __name__ == "__main__":
    input_folder = r"C:\Users\ayman\Desktop\Graduatioon Project\4\augmented_resized_V2\train\0"
    output_visual = r"C:\Users\ayman\Desktop\Graduatioon Project\visual_detection"
    preproc_out = r"C:\Users\ayman\Desktop\Graduatioon Project\preprocessed_gclahe"

    process_folder(input_folder, output_visual, preproc_out, visualize_first=True)
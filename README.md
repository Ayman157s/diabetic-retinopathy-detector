# Retinal Lesion Detection using Classical Image Processing

This project implements a **paper-style retinal lesion detection pipeline** using classical computer vision techniques (OpenCV and morphological operations) to identify common diabetic retinopathy lesions such as **exudates, hemorrhages, microaneurysms, and soft exudates**.

The system preprocesses fundus images, segments the region of interest (ROI), and then applies heuristic lesion detection algorithms based on intensity, morphology, and size filtering.

---

## 🧠 Overview

The project performs the following main steps:

1. **Preprocessing**
   - Resizes the image to a fixed size (default: 512×512)
   - Extracts the **green channel** (most informative for retinal structures)
   - Applies **Gaussian blur** to reduce noise
   - Enhances contrast using **CLAHE (Contrast Limited Adaptive Histogram Equalization)**

2. **ROI Extraction**
   - Performs **histogram-based segmentation** to identify the retinal region
   - Uses **Otsu thresholding** and morphological operations to clean the mask

3. **Lesion Detection**
   - **Exudates**: Small to medium bright blobs  
   - **Hemorrhages**: Darker, medium to large blobs  
   - **Microaneurysms**: Very small dark dots using top-hat morphology  
   - **Soft Exudates (Cotton Wool Spots)**: Larger bright regions with low texture

4. **Visualization**
   - Draws **color-coded bounding boxes** for each lesion type:
     - 🟡 Exudates → Yellow  
     - 💗 Hemorrhages → Pink  
     - 🔵 Microaneurysms → Blue  
     - 🟢 Soft Exudates → Green  
   - Adds a legend overlay for interpretability
   - Saves processed images for each step (original, preprocessed, detection)

---

## 📦 Requirements

Install the dependencies before running the script:

```bash
pip install opencv-python numpy matplotlib scikit-image scikit-learn tensorflow

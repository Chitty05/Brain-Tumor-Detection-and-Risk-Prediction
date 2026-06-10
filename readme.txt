AI BASED BRAIN TUMOR DETECTION AND RISK LEVEL PREDICTION USING DEEP LEARNING ON MRI

PROJECT DESCRIPTION

This project presents an Artificial Intelligence based system for Brain Tumor Detection, Classification, Segmentation, 
Tumor Size Estimation, and Risk Level Prediction using MRI images. The system utilizes Deep Learning techniques to assist
in the early diagnosis of brain tumors and support clinical decision-making.

The proposed model combines a Convolutional Neural Network (CNN) for tumor classification and a U-Net model for
tumor segmentation. The system identifies different tumor types, estimates tumor size, and predicts risk levels based 
on the segmented tumor region.

OBJECTIVES

1. Detect brain tumors from MRI images,Classify tumors into:
   * Glioma
   * Meningioma
   * Pituitary
   * No Tumor
2. Segment and localize the tumor region using U-Net.
3. Estimate tumor size from the segmented mask.
4. Predict risk levels as Low, Medium, or High.

TECHNOLOGIES USED

* Python
* TensorFlow
* Keras
* CNN (Convolutional Neural Network)
* U-Net Architecture
* OpenCV
* NumPy
* Pillow (PIL)
* Matplotlib
* Google Colab

DATASET INFORMATION

Dataset Source: Kaggle
Dataset Size:
Approximately 5,000 Brain MRI Images
Classes:
1. Glioma
2. Meningioma
3. Pituitary
4. No Tumor

PROJECT WORKFLOW

Step 1: Collect MRI images from the dataset.
Step 2: Preprocess images by resizing them to 128 × 128 pixels and normalizing pixel values.
Step 3: Use CNN model to classify MRI images into tumor categories.
Step 4: Use U-Net model to generate tumor segmentation masks.
Step 5: Calculate tumor size percentage from the segmented region.
Step 6: Predict risk level:
* Less than 2% : Low Risk
* 2% to 5% : Medium Risk
* Greater than 5% : High Risk
* 0% : No Risk
Step 7: Display final results with tumor information and highlighted tumor region.

OUTPUTS

The system provides:
* Tumor Status
* Tumor Type
* Confidence Score
* Tumor Size Percentage
* Risk Level
* Segmented Tumor Mask
* Tumor Highlight Visualization

MODEL PERFORMANCE

CNN Classification Model:

* Accuracy : 94.4%
* Precision : 94.59%
* Recall : 94.4%
* F1 Score : 94.4%

U-Net Segmentation Model:

* Dice Score : 87%
* Segmentation Accuracy : 99%

SOURCE CODE FILES

1. brain_tumor_detection.py
2. cnn_model.keras
3. unet_model.keras
4. requirements.txt

HOW TO RUN

1. Install required libraries:
   pip install -r requirements.txt
2. Load the trained models:
   * cnn_model.keras
   * unet_model.keras
3. Execute:
   python brain_tumor_detection.py
4. Upload an MRI image when prompted.
5. View the generated results.

Note:
The trained model files (cnn_model.keras and unet_model.keras)
are included in the final project submission ZIP.
They are not uploaded to GitHub due to file size limitations.
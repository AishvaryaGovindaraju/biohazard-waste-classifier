import cv2
import numpy as np
import pandas as pd
import os
from skimage.feature import graycomatrix, graycoprops

# Paths
dataset_dir = "image_folder"
labels_df = pd.read_csv("image_list.csv")  # Must have columns: filename, label

def extract_features(image_path):
    # Read & resize
    img = cv2.imread(image_path)
    img = cv2.resize(img, (256, 256))
    
    # Color features (RGB)
    mean_rgb = np.mean(img, axis=(0,1))
    std_rgb = np.std(img, axis=(0,1))
    
    # Color features (HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_hsv = np.mean(hsv, axis=(0,1))
    std_hsv = np.std(hsv, axis=(0,1))
    
    # Texture features (GLCM)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, [5], [0], 256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    
    # Shape features
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        aspect_ratio = float(cv2.boundingRect(c)[2]) / cv2.boundingRect(c)[3]
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter != 0 else 0
    else:
        area, perimeter, aspect_ratio, circularity = 0, 0, 0, 0

    # Combine all features into one vector
    features = np.hstack([
        mean_rgb, std_rgb, mean_hsv, std_hsv,
        contrast, homogeneity, energy,
        area, perimeter, aspect_ratio, circularity
    ])
    
    return features

# Loop over all images and extract features
feature_list = []
for idx, row in labels_df.iterrows():
    img_path = os.path.join(dataset_dir, row['image_name'])
    feats = extract_features(img_path)
    feature_list.append(np.hstack([feats, row['labels']]))

# Create DataFrame
columns = [
    'mean_R','mean_G','mean_B','std_R','std_G','std_B',
    'mean_H','mean_S','mean_V','std_H','std_S','std_V',
    'contrast','homogeneity','energy',
    'area','perimeter','aspect_ratio','circularity',
    'label'
]
features_df = pd.DataFrame(feature_list, columns=columns)

# Save
features_df.to_csv("features.csv", index=False)
print("✅ Features extracted and saved to features.csv")

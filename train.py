import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle
from tqdm import tqdm
from PIL import Image
from torchvision import transforms

# --- Model and Device Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- CHANGE: Define a new Feature Extractor using MobileNetV3 ---
class MobileNetV3FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # Load a pretrained MobileNetV3 Small model
        mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        # We'll use all layers except the final classification head
        self.features = nn.Sequential(*list(mobilenet.children())[:-1])
        # Add an adaptive pooling layer to ensure a fixed-size output
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1) # Flatten the features
        return x

# Initialize the new feature extractor
try:
    feature_extractor = MobileNetV3FeatureExtractor().to(device)
    feature_extractor.eval()
except Exception as e:
    print(f"Error loading MobileNetV3 model: {e}")
    exit()

# Image Preprocessing
IMG_SIZE = 64
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

def extract_features(X_data, model):
    features = []
    with torch.no_grad():
        for img_array in tqdm(X_data, desc="Extracting MobileNetV3 Features"):
            # The model was trained on grayscale, so we make it 3-channel for the model
            rgb_frame = np.stack([img_array]*3, axis=-1)
            
            input_tensor = transform(rgb_frame).unsqueeze(0).to(device)
            
            feature = model(input_tensor)
            features.append(feature.cpu().numpy().flatten())
    return np.array(features)

def train_svm(features, labels):
    print("Training SVM classifier...")
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42, stratify=labels)
    
    svm = SVC(kernel='linear', probability=True, C=1.0, random_state=42)
    svm.fit(X_train, y_train)
    
    y_pred = svm.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"SVM Accuracy: {acc * 100:.2f}%")
    
    with open('svm_model.pkl', 'wb') as f:
        pickle.dump(svm, f)
    print("Trained SVM model saved as svm_model.pkl")

# --- Main Execution ---
if __name__ == "__main__":
    try:
        X = np.load('X.npy')
        y = np.load('Y.npy')
        print(f"Dataset loaded: {len(X)} images.")
        
        if len(X) == 0:
            print("Error: The dataset (X.npy) is empty. Please run preprocess.py first.")
        else:
            # Extract features using the new model
            mobilenet_features = extract_features(X, feature_extractor)
            
            # Train the SVM on the new features
            train_svm(mobilenet_features, y)
            
    except FileNotFoundError:
        print("Error: X.npy or Y.npy not found. Please run preprocess.py first.")


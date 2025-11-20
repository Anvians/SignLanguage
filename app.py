import cv2
import numpy as np
import torch
import torchvision.models as models
import torch.nn as nn
import pickle
from PIL import Image
from torchvision import transforms
import mediapipe as mp

# --- Model and Device Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- CHANGE: Use the same MobileNetV3 Feature Extractor as in training ---
class MobileNetV3FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(mobilenet.children())[:-1])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return x

try:
    feature_extractor = MobileNetV3FeatureExtractor().to(device)
    feature_extractor.eval()
except Exception as e:
    print(f"Error loading MobileNetV3 model: {e}")
    exit()

try:
    with open('svm_model.pkl', 'rb') as f:
        svm_model = pickle.load(f)
except FileNotFoundError:
    print("Error: svm_model.pkl not found. Please run train.py first.")
    exit()

try:
    labels_map = np.load('labels.npy', allow_pickle=True).item()
    labels_map = {v: k for k, v in labels_map.items()}
except FileNotFoundError:
    print("Error: labels.npy not found. Please run preprocess.py first.")
    exit()

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Image Preprocessing for the model
IMG_SIZE = 64
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

def preprocess_for_model(frame):
    """
    Applies the necessary transformations for the MobileNetV3 model.
    """
    # The model expects a 3-channel image, so we stack the grayscale frame 3 times.
    rgb_frame = np.stack([frame]*3, axis=-1)
    return transform(rgb_frame).unsqueeze(0)


# --- Main Application Logic ---
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

prediction_text = "No Hand Detected"

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = hands.process(frame_rgb)
    

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        
        h, w, _ = frame.shape
        x_coords = [landmark.x for landmark in hand_landmarks.landmark]
        y_coords = [landmark.y for landmark in hand_landmarks.landmark]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        padding = 30
        x1 = max(0, int(x_min * w) - padding)
        y1 = max(0, int(y_min * h) - padding)
        x2 = min(w, int(x_max * w) + padding)
        y2 = min(h, int(y_max * h) + padding)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        roi = frame[y1:y2, x1:x2]

        if roi.size > 0:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            model_input_display = cv2.resize(gray_roi, (200, 200))
            cv2.imshow("Model Input", model_input_display)

            try:
                input_tensor = preprocess_for_model(gray_roi).to(device)

                with torch.no_grad():
                    features = feature_extractor(input_tensor)
                
                prediction = svm_model.predict(features.cpu().numpy())
                predicted_char = labels_map.get(prediction[0], "...")
                prediction_text = f"Prediction: {predicted_char}"
            except Exception as e:
                prediction_text = "Error"
        else:
            prediction_text = "Hand too close to edge"

                
    else:
        prediction_text = "No Hand Detected"

    cv2.putText(frame, prediction_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imshow('Sign Language Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()


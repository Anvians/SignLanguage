import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import mediapipe as mp
import torch.nn.functional as F

# ---------- Adjust these paths ----------
# Ensure these point to the files created by train_resnet18.py
CHECKPOINT = 'output/resnet18_best.pth'
CENTROIDS = 'output/centroids.npy'
CLASSES = 'output/classes.npy'
IMG_SIZE = 128
# ---------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Re-create same model class used in training
class ResNetEmbedding(nn.Module):
    def __init__(self, num_classes, embedding_dim=256, pretrained=False):
        super().__init__()
        self.backbone = models.resnet18(weights=None) # No need for pretrained weights here
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.embedding = nn.Linear(in_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.relu = nn.ReLU()
    def forward(self, x):
        feat = self.backbone(x)
        embed = self.relu(self.embedding(feat))
        logits = self.classifier(embed)
        return embed, logits

# Load checkpoint and centroids
try:
    ckpt = torch.load(CHECKPOINT, map_location=device)
    classes = np.load(CLASSES, allow_pickle=True)
    centroids = np.load(CENTROIDS)
except FileNotFoundError:
    print("Error: Could not find model files in 'output/' directory.")
    print("Please run train_resnet18.py first.")
    exit()

num_classes = len(classes)
embedding_dim = ckpt.get('embedding_dim', 256)

model = ResNetEmbedding(num_classes=num_classes, embedding_dim=embedding_dim, pretrained=False)
model.load_state_dict(ckpt['model_state'])
model.to(device)
model.eval()

# Normalize centroids for cosine similarity
centroids_norm = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-10)

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# MediaPipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)

def get_embedding_and_logits(img_rgb):
    x = transform(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        embed, logits = model(x)
        embed = embed.cpu().numpy()[0]
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    return embed, probs

def cosine_similarity_vec(a, b_normed):
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    sims = np.dot(b_normed, a_norm)
    return sims

# Start webcam
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)
    prediction_text = "No Hand Detected"
    top_sim_text = ""

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        h, w, _ = frame.shape
        x_coords = [lm.x for lm in hand_landmarks.landmark]
        y_coords = [lm.y for lm in hand_landmarks.landmark]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        padding = int(0.10 * max(h, w)) # Reduced padding slightly
        x1 = max(0, int(x_min * w) - padding)
        y1 = max(0, int(y_min * h) - padding)
        x2 = min(w, int(x_max * w) + padding)
        y2 = min(h, int(y_max * h) + padding)

        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        roi = frame_rgb[y1:y2, x1:x2]

        if roi.size != 0 and roi.shape[0] > 20 and roi.shape[1] > 20:
            try:
                embed, probs = get_embedding_and_logits(roi)
        
                # Prediction based on similarity to centroids
                sims = cosine_similarity_vec(embed, centroids_norm)
                top_idx = int(np.argmax(sims))
                top_sim = float(sims[top_idx])
                prediction_text = f"Prediction: {classes[top_idx]} (Sim: {top_sim:.2f})"
                
                # Display top similarities for debugging/interest
                topk = 3
                topk_idx = np.argsort(sims)[-topk:][::-1]
                top_sim_list = [(classes[i], float(sims[i])) for i in topk_idx]
                top_sim_text = "Top Sim: " + ", ".join([f"{c}({s:.2f})" for c,s in top_sim_list])

            except Exception as e:
                prediction_text = "Error in model inference"
        else:
            prediction_text = "Hand too close to edge"

    # Draw texts
    cv2.putText(frame, prediction_text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    cv2.putText(frame, top_sim_text, (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,0), 2)
    cv2.imshow("ASL Realtime", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()

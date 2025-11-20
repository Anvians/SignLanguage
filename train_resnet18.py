import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from tqdm import tqdm

# --- Configuration ---
IMG_SIZE = 128
EMBEDDING_DIM = 256
BATCH_SIZE = 64
EPOCHS = 2 # You might need more epochs for better results
LEARNING_RATE = 0.001
OUTPUT_DIR = 'output'

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Custom Dataset ---
class ASLDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Image is already grayscale (H, W), needs to be (H, W, 3) for ResNet
        image = np.stack([self.images[idx]]*3, axis=-1)
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# --- Model Definition ---
# This class must be identical to the one in the inference script
class ResNetEmbedding(nn.Module):
    def __init__(self, num_classes, embedding_dim=256, pretrained=True):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity() # Remove the final classification layer
        self.embedding = nn.Linear(in_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        feat = self.backbone(x)
        embed = self.relu(self.embedding(feat))
        logits = self.classifier(embed)
        return embed, logits

# --- Main Training and Evaluation ---
def main():
    # 1. Load Data
    try:
        X = np.load('X.npy')
        y = np.load('Y.npy')
        labels_dict = np.load('labels.npy', allow_pickle=True).item()
    except FileNotFoundError:
        print("Error: X.npy, Y.npy, or labels.npy not found.")
        print("Please run preprocess_data.py first.")
        return

    num_classes = len(labels_dict)
    classes = np.array([key for key, val in sorted(labels_dict.items(), key=lambda item: item[1])])
    
    # 2. Create Datasets and DataLoaders
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    dataset = ASLDataset(X, y, transform=transform)
    
    # Split data into training and validation sets
    train_size = int(0.85 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    full_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2) # For centroid calculation

    # 3. Initialize Model, Loss, and Optimizer
    model = ResNetEmbedding(num_classes, embedding_dim=EMBEDDING_DIM, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 4. Training Loop
    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            images, labels = images.to(device), labels.to(device, dtype=torch.long)
            
            optimizer.zero_grad()
            _, logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device, dtype=torch.long)
                _, logits = model(images)
                _, predicted = torch.max(logits.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch+1} | Train Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")

        # Save the best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state': model.state_dict(),
                'embedding_dim': EMBEDDING_DIM
            }, os.path.join(OUTPUT_DIR, 'resnet18_best.pth'))
            print("  -> Saved new best model.")

    # 5. Calculate and Save Centroids
    print("\nTraining complete. Calculating class centroids...")
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'resnet18_best.pth'))['model_state'])
    model.eval()
    
    embeddings = [[] for _ in range(num_classes)]
    with torch.no_grad():
        for images, labels in tqdm(full_loader, desc="Extracting embeddings"):
            images = images.to(device)
            embed, _ = model(images)
            for i in range(len(labels)):
                embeddings[labels[i]].append(embed[i].cpu().numpy())
    
    centroids = np.array([np.mean(em, axis=0) for em in embeddings])
    
    # 6. Save final artifacts
    np.save(os.path.join(OUTPUT_DIR, 'centroids.npy'), centroids)
    np.save(os.path.join(OUTPUT_DIR, 'classes.npy'), classes)
    print("Centroids and class names saved to 'output/' directory.")


if __name__ == '__main__':
    main()

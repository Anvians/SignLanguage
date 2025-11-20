import os
import cv2
import numpy as np
from tqdm import tqdm

# Define the path to the dataset
DATA_DIR = 'dataset/asl_alphabet_train/asl_alphabet_train'

# Define the image size
IMG_SIZE = 64

def create_training_data():
    """
    Loads images from the dataset directory, resizes them, converts them to grayscale,
    and saves them into numpy arrays.
    """
    X = []
    y = []
    labels = {}
    label_idx = 0

    folders = os.listdir(DATA_DIR)
    # --- CHANGE: Added a check for an empty directory ---
    if not folders:
        print(f"Warning: The directory '{DATA_DIR}' is empty. No data will be processed.")
        # Save empty files so the next script can detect the issue
        np.save('X.npy', np.array([]))
        np.save('Y.npy', np.array([]))
        np.save('labels.npy', {})
        return

    # Iterate through each gesture folder in the dataset directory
    for folder_name in tqdm(folders, desc="Processing folders"):
        folder_path = os.path.join(DATA_DIR, folder_name)
        if not os.path.isdir(folder_path):
            continue
            
        labels[folder_name] = label_idx

        # Iterate through each image in the folder
        for img_name in os.listdir(folder_path):
            try:
                img_path = os.path.join(folder_path, img_name)
                # Read the image in grayscale
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                # Resize the image
                resized_img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                X.append(resized_img)
                y.append(label_idx)
            except Exception as e:
                print(f"Error reading image {img_path}: {e}")
        
        label_idx += 1
    
    # Convert lists to numpy arrays
    X = np.array(X)
    y = np.array(y)

    print(f"\nPreprocessing complete. Found {len(X)} images.")

    # Save the processed data
    np.save('X.npy', X)
    np.save('Y.npy', y)
    np.save('labels.npy', labels)
    print("Data saved to X.npy, Y.npy, and labels.npy")
    print("Labels dictionary:", labels)


if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print(f"Error: Dataset directory not found at '{DATA_DIR}'")
        print("Please download the ASL Alphabet dataset and place it in the 'dataset' folder.")
    else:
        create_training_data()


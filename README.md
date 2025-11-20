# Real-Time ASL Alphabet Detection using Metric Learning

This project implements a real-time American Sign Language (ASL) alphabet detector using a webcam. It uses a deep learning model (ResNet18) trained with a metric learning approach to identify 29 classes (A-Z, delete, nothing, space).

The core of the project is that it doesn't just classify an image. It learns an "embedding" — a vector representation — for each sign. It then identifies a live sign by finding the closest "average" sign (centroid) it learned during training.

## Technologies Used

* **Python 3.11**

* **PyTorch**: The primary deep learning framework for building and training the model.

* **OpenCV (cv2)**: Used for capturing the webcam feed, all real-time image processing (cropping, resizing), and rendering the final video stream.

* **MediaPipe (by Google)**: Provides a high-performance, real-time hand tracking model. This is used to automatically find and frame the user's hand, making the application robust and user-friendly.

* **NumPy**: Used for all numerical operations, manipulating image arrays, and handling the embedding/centroid vectors.

* **tqdm**: A utility for displaying smart progress bars during data processing and training.

## How It Works: A Detailed Breakdown

The project is divided into three main phases:

**Phase 1: Data Preprocessing (`preprocess_data.py`)**

The goal of this phase is to convert a folder of images into a format suitable for training.

1. **Scan Dataset:** The script scans the `dataset/asl_alphabet_train` directory, which should contain sub-folders for each sign (e.g., 'A', 'B', 'C', ... 'space').

2. **Read and Convert:** It iterates through every image in each sub-folder. Each image is read using OpenCV, converted to grayscale, and resized to a uniform `64x64` pixels.

3. **Create Arrays:** The script builds two large NumPy arrays:

* `X.npy`: An array containing all the processed image data (shape: `[num_images, 64, 64]`).

* `Y.npy`: A corresponding array of numerical labels (e.g., 'A' -> 0, 'B' -> 1).

4. **Save Mappings:** It also saves `labels.npy`, a dictionary that maps the string names ('A') to their numerical indices (0).

**Phase 2: Model Training (`train_resnet18.py`)**

This is the most critical phase, where we use metric learning to train our model.

1. **Load Data:** The `X.npy` and `Y.npy` files are loaded into a custom PyTorch `Dataset`.

2. **Define Model:** We use a `ResNet18` model, pretrained on ImageNet, as a powerful feature extractor. We replace its final classification layer with a custom "head" composed of:

    * An **Embedding Layer:** A linear layer that maps the ResNet features to a 256-dimension vector.

    * A **Classifier Layer:** A final linear layer that maps the 256-dim embedding to the number of classes (for calculating loss).

3. **Train the Model:** The model is trained for several epochs. The `CrossEntropyLoss` function optimizes the model to create an **embedding space** where vectors for the same sign (e.g., all 'A's) are clustered together, and vectors for different signs ('A' vs 'B') are pushed far apart.

4. **Calculate Centroids:** After training, the model is put in evaluation mode. It passes the entire dataset through the network one more time to get the final 256-dim embedding for every single image.

5. **Average Embeddings:** It then calculates the **centroid** (the geometric center) for each class by averaging all the embeddings belonging to that class. For example, the 'A' centroid is the average vector of all 'A' image embeddings.

6. **Save Artifacts:** This script saves three crucial files in the `output`/ directory:

    * `resnet18_best.pth`: The weights of the trained model.

    * `centroids.npy`: The array of calculated class centroids (shape: `[num_classes, 256]`).

    * `classes.npy`: An array of the class names, stored in the correct order.

**Phase 3: Real-Time Inference (`realtime_inference.py`)**

This script ties everything together for the live application.

1. **Load Artifacts:** It starts by loading the `resnet18_best.pth` model, the `centroids.npy` vectors, and the `classes.npy` names. The centroids are pre-normalized for efficient similarity calculation.

2. **Start Webcam:** It opens the webcam feed using `cv2.VideoCapture`.

3. **Hand Detection:** For each frame from the webcam, it uses **MediaPipe Hands** to detect the presence and location of a hand.

4. **Crop ROI:** If a hand is found, the script calculates a bounding box around it and crops out this **Region of Interest (ROI)**.

5. **Live Preprocessing:** This cropped image is preprocessed exactly like the training images: it's resized to `128x128` (the input size for ResNet) and normalized.

6. **Generate Live Embedding:** The processed ROI is fed into the loaded ResNet model, which outputs a single 256-dim **live embedding vector**.

7. **Find Closest Match:** This live vector is compared against all the class centroids using **Cosine Similarity**. This calculation is extremely fast and efficiently finds which "average" sign vector the live vector is most similar to.

8. **Predict and Display:** The class corresponding to the centroid with the highest similarity is chosen as the prediction. This prediction is then drawn onto the video frame and displayed to the user.

## How to Run

1. **Clone or Download:** Get all the project files (`.py`, `requirements.txt`) into a single directory.

2. **Create Environment:** It is highly recommended to use a virtual environment.

    *  **Using Conda (Recommended):**

            conda create -n signenv python=3.11
            conda activate signenv


    *  **Using venv:**

            (Assuming you have Python 3.11 installed and accessible)
            py -3.11 -m venv venv
            .\venv\Scripts\activate


3. **Install Requirements:**

       pip install -r requirements.txt


4. **Get the Dataset:**

    * Download the ASL Alphabet dataset (e.g., from Kaggle `https://www.kaggle.com/datasets/grassknoted/asl-alphabet`).

    * Unzip it. You should have a folder named `asl_alphabet_train`.

    * Place this folder inside a `dataset` directory so the path is: `YourProject/dataset/asl_alphabet_train/`.

**Step 1: Preprocess the Data**

    python preprocess_data.py


(This will create `X.npy`, `Y.npy`, and `labels.npy`)

**Step 2: Train the Model**

    # This will take a significant amount of time, especially without a GPU.
python train_resnet18.py


(This will create the `output`/ folder with your model and centroid files)

**Step 3: Run the Application!**

    python realtime_inference.py


(Your webcam will turn on. Press 'q' to quit.)

**Project File Structure**

    .
    ├── dataset/
    │   └── asl_alphabet_train/
    │       ├── A/
    │       │   ├── A1.jpg
    │       │   └── ...
    │       ├── B/
    │       └── ...
    ├── output/
    │   ├── resnet18_best.pth   (Generated by train.py)
    │   ├── centroids.npy       (Generated by train.py)
    │   └── classes.npy         (Generated by train.py)
    ├── preprocess_data.py      (Run this first)
    ├── train_resnet18.py       (Run this second)
    ├── realtime_inference.py   (Run this last)
    ├── requirements.txt
    └── README.md

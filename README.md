# 🛩️ Aerial Object Classification & Detection

A deep learning-based computer vision project that classifies aerial images into **Bird** or **Drone** categories and detects and localizes objects using YOLOv8.

The project combines image classification and object detection in an interactive Streamlit application.

##  Live Application

- **GitHub Repository:** https://github.com/Khushubansal29/Aerial-Object-Classification
- **Live Demo:** Add your deployed Streamlit URL here.

##  Features

### 1. Image Classification
- Classifies uploaded aerial images as Bird or Drone.
- Uses transfer learning with MobileNetV2.
- Includes a custom CNN for model comparison.
- Displays predicted class and confidence score.

### 2. Object Detection
- Uses YOLOv8 for object detection.
- Identifies birds and drones in aerial images.
- Draws bounding boxes around detected objects.
- Displays detection confidence scores and object counts.

### 3. Interactive Web Application
- Built using Streamlit.
- Supports JPG, JPEG and PNG uploads.
- Displays uploaded images and annotated detection results.
- Provides separate interfaces for classification and detection.

##  Models and Technologies

| Component | Technology |
|---|---|
| Image classification | MobileNetV2 |
| Baseline classification | Custom CNN |
| Object detection | YOLOv8 |
| Deep learning | TensorFlow / Keras |
| Detection framework | Ultralytics |
| Image processing | OpenCV, Pillow |
| Data processing | NumPy, Pandas |
| Evaluation | Scikit-learn |
| Frontend / deployment | Streamlit |
| Language | Python |

##  Model Performance

### Image Classification

The MobileNetV2 model achieved the following test results:

| Metric | Result |
|---|---:|
| Test Accuracy | 97.21% |
| Test F1-score | 0.9721 |
| Validation Accuracy | 95.93% |

### Object Detection – YOLOv8

The trained YOLOv8 model was evaluated on the validation dataset.

| Metric | Result |
|---|---:|
| Precision | 76.3% |
| Recall | 70.1% |
| mAP@50 | 74.1% |
| mAP@50–95 | 46.5% |

*These are the observed results from the recorded training runs. Classification and detection metrics measure different tasks and should not be compared directly.*

##  Project Structure

```text
Aerial-Object-Classification/
│
├── app.py
│
├── train.py
├── train_yolo.py
├── check_dataset.py
│
├── models/
│   ├── best_model_name.txt
│   ├── best_yolo.pt
│   ├── custom_cnn.keras
│   └── mobilenetv2.keras
│
├── outputs/
│   ├── class_names.json
│   ├── evaluation_results.json
│   ├── model_comparison.json
│   ├── custom_cnn_confusion_matrix.png
│   ├── custom_cnn_curves.png
│   ├── mobilenetv2_confusion_matrix.png
│   └── mobilenetv2_curves.png
│
├── datasets/
│
├── requirements.txt
├── requirements-yolo.txt
├── README.md
└── .gitignore
```

##  Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Khushubansal29/Aerial-Object-Classification.git

cd Aerial-Object-Classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

For classification and the Streamlit application:

```bash
pip install -r requirements.txt
```

For YOLO object detection:

```bash
pip install -r requirements-yolo.txt
pip install opencv-python-headless
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL provided in the terminal.

##  Model Training

### Train image classification models

```bash
python train.py
```

This trains and evaluates the classification models and saves the trained models and evaluation outputs.

### Train the YOLOv8 detector

```bash
python train_yolo.py
```

The best trained YOLO weights are saved as:

```text
models/best_yolo.pt
```

The dataset must be configured according to the paths and annotations expected by the respective training scripts.

##  Evaluation and Visualizations

The `outputs/` directory contains:
- Confusion matrices for classification models.
- Training and validation learning curves.
- Model comparison results.
- Evaluation metrics in JSON format.
- Class-name configuration.

These files provide insights into model performance and help compare the classification architectures.

##  How to Use

1. Open the deployed application.
2. Select Image Classification or Object Detection from the sidebar.
3. Upload an aerial image.
4. For classification, click **Classify image**.
5. For detection, click **Detect objects**.
6. View the prediction, confidence score, and bounding boxes where applicable.

##  Project Objective

The objective is to explore deep learning-based aerial image analysis through two complementary computer vision approaches:

- Image classification for distinguishing birds from drones.
- Object detection for identifying and localizing objects within aerial images.

The application demonstrates how trained deep learning models can be integrated into an accessible web interface.

##  Limitations

- Model performance depends on dataset quality and diversity.
- Predictions may be affected by lighting, image resolution, object size and background complexity.
- Confidence scores are model estimates, not guarantees.
- The project is an academic demonstration and is not validated for real-world aviation, security or safety decisions.

##  Author

**Khushboo**


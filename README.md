# Aerial Object Classification & Detection

This project uses the instructor-provided datasets and includes:
- Binary Bird vs Drone classification using a custom CNN and MobileNetV2 transfer learning.
- Optional YOLOv8 object detection using the supplied YOLO-format annotations.
- A Streamlit application with separate classification and detection modes.

## Dataset counts found in the supplied archives

Classification:
- Train: Bird 1,414; Drone 1,248
- Validation: Bird 217; Drone 225
- Test: Bird 121; Drone 94

Object detection:
- Train: 2,728 images and label files
- Validation: 448 images and label files
- Test: 224 images and label files
- Total: 3,400 images. This differs from the project brief's stated total; report the counts actually supplied.

The detection dataset README identifies its license as CC BY 4.0 and includes its Roboflow source URL.

## Windows / VS Code setup

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Check datasets

```powershell
python check_dataset.py
```

## Train classifiers

Quick smoke test only:
```powershell
python train.py --cnn-epochs 1 --mobilenet-epochs 1
```

Fuller run:
```powershell
python train.py
```

The laptop has Intel Iris Xe integrated graphics, not an NVIDIA CUDA GPU. CPU training can be slow; use Google Colab with a GPU runtime for faster training if available. The best app model is selected using validation accuracy. Test metrics are reported separately. Never invent accuracy.

## Train YOLOv8 (optional)

```powershell
pip install -r requirements-yolo.txt
python train_yolo.py --epochs 30 --imgsz 640 --batch 8
```

YOLO CPU training may be slow; use Colab GPU if possible. Best weights are copied to `models/best_yolo.pt`.

## Run Streamlit

```powershell
streamlit run app.py
```

Classification requires trained `.keras` model files. Object detection requires `models/best_yolo.pt`.

## Deliverables

Submit the source code, README, trained weights (if allowed), training curves, confusion matrices, JSON evaluation results, model comparison, and a screen recording of the Streamlit app. The classifier assigns one label to a whole image; only YOLO produces bounding boxes.

This is an academic demonstration, not a validated aviation/security safety system.

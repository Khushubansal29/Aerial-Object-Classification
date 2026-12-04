from pathlib import Path
import argparse
import shutil
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "object_detection_Dataset" / "data_project.yaml"


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 to detect birds and drones."
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    if not DATA.exists():
        raise FileNotFoundError(
            f"Missing YOLO data config: {DATA}\n"
            "Check that datasets/object_detection_Dataset/data_project.yaml exists."
        )

    (ROOT / "models").mkdir(parents=True, exist_ok=True)

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=8,
        project=str(ROOT / "runs"),
        name="bird_drone_yolov8",
        exist_ok=True,
        workers=2,
        device="cpu"
    )

    best = ROOT / "runs" / "bird_drone_yolov8" / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(
            f"Training finished but best.pt was not found at: {best}"
        )

    target = ROOT / "models" / "best_yolo.pt"
    shutil.copy2(best, target)
    print(f"\nBest YOLO model copied to: {target}")
    print("You can now run: streamlit run app.py")


if __name__ == "__main__":
    main()

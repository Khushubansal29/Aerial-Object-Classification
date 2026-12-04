import base64
from io import BytesIO

from pathlib import Path
import json
import numpy as np
import streamlit as st
from PIL import Image
from io import BytesIO

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

st.set_page_config(
    page_title="Aerial Object AI",
    page_icon="🛩️",
    layout="wide"
)

st.title("🛩️ Aerial Object Classification & Detection")
st.write(
    "Classify an aerial image as **Bird** or **Drone**, "
    "or detect and localize objects using YOLOv8."
)

mode = st.sidebar.radio(
    "Choose task",
    ["Image Classification", "Object Detection"]
)

uploaded = st.file_uploader(
    "Upload an aerial image",
    type=["jpg", "jpeg", "png"]
)


def load_uploaded_image(uploaded_file):
    """Read the upload once and return a detached RGB PIL image."""
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")
    image = Image.open(BytesIO(raw_bytes))
    image.load()
    return image.convert("RGB")


def show_image(image, caption):
    buffer = BytesIO()

    image.convert("RGB").save(
        buffer,
        format="PNG"
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    st.markdown(
        f"""
        <div style="text-align:center;">
            <img
                src="data:image/png;base64,{encoded}"
                style="max-width:100%; height:auto;
                       border-radius:12px;"
            />
            <p style="color:gray;">{caption}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


@st.cache_resource
def load_classifier():
    import tensorflow as tf

    name_file = MODELS / "best_model_name.txt"
    names_file = OUTPUTS / "class_names.json"

    if not name_file.exists() or not names_file.exists():
        raise FileNotFoundError(
            "Classifier files are missing. Run `python train.py` first."
        )

    model_name = name_file.read_text(encoding="utf-8").strip()
    model_path = MODELS / f"{model_name}.keras"

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    model = tf.keras.models.load_model(model_path)
    class_names = json.loads(names_file.read_text(encoding="utf-8"))
    return model, class_names, model_name


@st.cache_resource
def load_detector():
    from ultralytics import YOLO

    weights = MODELS / "best_yolo.pt"
    if not weights.exists():
        raise FileNotFoundError(
            "YOLO weights are not available yet. Install YOLO dependencies "
            "and train the detector with `python train_yolo.py`."
        )
    return YOLO(str(weights))


if uploaded is None:
    if mode == "Image Classification":
        st.info("Upload a bird or drone image to classify it.")
    else:
        st.info("Upload an aerial image to run object detection.")
else:
    try:
        image = load_uploaded_image(uploaded)
        st.subheader("Uploaded image")
        show_image(image, uploaded.name)

        if mode == "Image Classification":
            if st.button("Classify image", type="primary"):
                try:
                    model, class_names, model_name = load_classifier()

                    # Keep the same 224 x 224 RGB input shape used by training.
                    image_array = np.asarray(
                        image.resize((224, 224)),
                        dtype=np.float32
                    )[None, ...]

                    prediction = float(
                        model.predict(image_array, verbose=0).reshape(-1)[0]
                    )

                    # This project uses two classes: index 0 = Bird, index 1 = Drone.
                    predicted_index = 1 if prediction >= 0.5 else 0
                    confidence = (
                        prediction if predicted_index == 1 else 1.0 - prediction
                    )
                    predicted_label = str(class_names[predicted_index]).upper()

                    st.success(f"Prediction: **{predicted_label}**")
                    st.metric("Model confidence", f"{confidence * 100:.2f}%")
                    st.caption(
                        f"Model: {model_name}. Confidence is a model score, "
                        "not a guarantee."
                    )
                    st.progress(float(np.clip(confidence, 0.0, 1.0)))

                except Exception as exc:
                    st.error(f"Classification failed: {exc}")

        else:
            if st.button("Detect objects", type="primary"):
                try:
                    detector = load_detector()
                    result = detector.predict(
                        source=image,
                        conf=0.25,
                        verbose=False
                    )[0]

                    annotated_bgr = result.plot()
                    annotated_rgb = annotated_bgr[:, :, ::-1].copy()
                    st.subheader("Detection result")
                    show_image(
                        Image.fromarray(annotated_rgb),
                        "YOLOv8 detections"
                    )

                    rows = []
                    if result.boxes is not None and len(result.boxes) > 0:
                        for box in result.boxes:
                            class_id = int(box.cls.item())
                            rows.append({
                                "Class": detector.names[class_id],
                                "Confidence": round(float(box.conf.item()), 4)
                            })
                        st.dataframe(rows, use_container_width=True)
                        st.success(f"Detected {len(rows)} object(s).")
                    else:
                        st.warning(
                            "No objects detected above the 0.25 confidence threshold."
                        )

                except ModuleNotFoundError:
                    st.error(
                        "YOLO dependencies are missing. In the VS Code terminal run: "
                        "`pip install -r requirements-yolo.txt`"
                    )
                except Exception as exc:
                    st.error(f"Object detection failed: {exc}")

    except Exception as exc:
        st.error(f"Could not read or display this image: {exc}")

st.divider()
st.caption(
    "Academic demonstration only; not validated for real-world aviation, "
    "security, or safety decisions."
)

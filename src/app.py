"""Minimal OOP Streamlit app for uploading an image and viewing YOLO detections."""

import csv
import io
from pathlib import Path
from typing import Dict, List

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent


class DetectionApp:
    """Interactive Streamlit UI for site-safety object detection."""

    def __init__(self):
        st.set_page_config(page_title="Site Safety Detector (CV-1)", layout="wide")
        self.model_options = self._discover_models()

    def _discover_models(self) -> Dict[str, Path]:
        candidates = {
            "Baseline PyTorch (yolov8n, imgsz=640)": BASE_DIR / "models" / "baseline" / "best.pt",
            "Baseline ONNX (yolov8n, imgsz=640)": BASE_DIR / "models" / "baseline" / "best.onnx",
            "Experiment PyTorch (yolov8n, imgsz=800)": BASE_DIR / "models" / "improved" / "best.pt",
            "YOLOv8s 50-ep PyTorch": BASE_DIR / "runs" / "detect" / "exp_yolov8s_50ep" / "weights" / "best.pt",
        }
        return {label: path for label, path in candidates.items() if path.exists()}

    @staticmethod
    @st.cache_resource
    def _load_model(weights_path: str) -> YOLO:
        return YOLO(weights_path, task="detect")

    @staticmethod
    def _rows_to_csv(rows: List[Dict]) -> bytes:
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=["image_name", "class", "confidence", "x_min", "y_min", "x_max", "y_max"],
        )
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue().encode("utf-8")

    def render(self):
        st.title("Site Safety Object Detection (CV-1)")
        st.caption("Upload a construction site image to run detection and export CSV results.")

        if not self.model_options:
            st.error("No trained model weights found in `models/`.")
            return

        with st.sidebar:
            st.header("Settings")
            selected_label = st.selectbox("Model", list(self.model_options.keys()))
            conf = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)
            imgsz = st.selectbox("Image size", [640, 800], index=0)

        uploaded = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"]
        )
        if uploaded is None:
            st.info("Upload an image above to view detections.")
            return

        image = Image.open(uploaded).convert("RGB")
        model = self._load_model(str(self.model_options[selected_label]))
        results = model.predict(
            source=np.array(image), conf=conf, imgsz=imgsz, device="cpu", verbose=False
        )
        res = results[0]

        # Plot returns BGR numpy array; convert to RGB for display
        annotated_rgb = res.plot()[:, :, ::-1]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Detections")
            st.image(annotated_rgb, use_container_width=True)

        rows: List[Dict] = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls.item())
                x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                rows.append(
                    {
                        "image_name": uploaded.name,
                        "class": model.names.get(cls_id, str(cls_id)),
                        "confidence": round(float(box.conf.item()), 4),
                        "x_min": x1,
                        "y_min": y1,
                        "x_max": x2,
                        "y_max": y2,
                    }
                )

        st.subheader(f"Detected Objects ({len(rows)})")
        if rows:
            st.dataframe(rows, use_container_width=True)
            st.download_button(
                label="Download Detections CSV",
                data=self._rows_to_csv(rows),
                file_name=f"{Path(uploaded.name).stem}_detections.csv",
                mime="text/csv",
            )
        else:
            st.warning("No detections found at this confidence threshold.")


def main():
    DetectionApp().render()


if __name__ == "__main__":
    main()

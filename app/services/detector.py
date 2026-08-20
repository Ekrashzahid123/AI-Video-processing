import os
import time
import cv2
import numpy as np
from typing import Dict, List, Tuple, Any
from ultralytics import YOLO
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
FALLBACK_MODEL_PATH = os.path.join(BASE_DIR, "model", "best.pt")
GENERIC_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")


class YOLODetector:
    """
    Custom YOLO Object Detector for 3 classes: 'cup', 'hand', 'phone'.
    Draws individual bounding boxes on every detected instance (e.g. separate boxes for 2 cups).
    """
    _instance = None

    def __new__(cls, model_path: str = None):
        if cls._instance is None:
            cls._instance = super(YOLODetector, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path: str = None):
        if self._initialized:
            return

        resolved_path = model_path or os.environ.get("YOLO_MODEL_PATH")
        if not resolved_path or not os.path.exists(resolved_path):
            if os.path.exists(DEFAULT_MODEL_PATH):
                resolved_path = DEFAULT_MODEL_PATH
            elif os.path.exists(FALLBACK_MODEL_PATH):
                resolved_path = FALLBACK_MODEL_PATH
            else:
                resolved_path = "yolov8n.pt"

        self.model_path = resolved_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[YOLODetector] Loading YOLO model from '{self.model_path}' on device '{self.device}'...")
        
        try:
            self.model = YOLO(self.model_path)
            self.class_names = self.model.names if hasattr(self.model, "names") else {}
        except Exception as e:
            print(f"[YOLODetector] Warning: Failed to load '{self.model_path}': {e}. Falling back to 'yolov8n.pt'...")
            self.model = YOLO("yolov8n.pt")
            self.class_names = self.model.names

        # Distinct BGR color palette for custom classes (cup, hand, phone)
        self.class_color_map = {
            "cup": (0, 215, 255),    # Vibrant Yellow / Gold
            "hand": (0, 255, 127),   # Bright Green
            "phone": (255, 105, 180) # Cyan / Magenta Pink
        }
        
        self.fallback_colors = [
            (0, 215, 255),
            (0, 255, 127),
            (255, 105, 180),
            (30, 144, 255),
            (255, 69, 0),
        ]
        
        self._initialized = True
        print(f"[YOLODetector] Initialized successfully. Model classes: {self.class_names}")

    def get_color(self, class_name: str, class_id: int) -> Tuple[int, int, int]:
        """Return a distinct BGR color for class."""
        if class_name.lower() in self.class_color_map:
            return self.class_color_map[class_name.lower()]
        return self.fallback_colors[class_id % len(self.fallback_colors)]

    def detect_and_annotate(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        frame_idx: int = 1,
        total_frames: int = 1,
        cumulative_detections: int = 0,
        fps_display: float = 0.0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, int]]:
        """
        Runs YOLO inference on the given frame.
        Draws individual bounding boxes for each separate object detected (e.g. 2 separate cups).
        """
        results = self.model.predict(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False
        )

        detections = []
        class_counts = {}
        annotated_frame = frame.copy()
        h, w = frame.shape[:2]

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                # Each detected object is processed individually
                for i, box in enumerate(boxes):
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    cls_name = self.class_names.get(cls_id, f"class_{cls_id}")

                    detections.append({
                        "box": xyxy.tolist(),
                        "confidence": round(conf, 4),
                        "class_id": cls_id,
                        "class_name": cls_name,
                    })

                    class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

                    # Draw separate bounding box for this individual object
                    x1, y1, x2, y2 = xyxy
                    # Clamp coordinates to frame boundary
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    color = self.get_color(cls_name, cls_id)
                    thickness = max(2, int(min(w, h) / 350))

                    # 1. Main rectangle around this individual object
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)

                    # 2. Individual label badge: e.g. "cup 92%"
                    label_text = f"{cls_name} {conf:.0%}"
                    font_scale = max(0.45, min(w, h) / 1200)
                    font_thick = max(1, thickness - 1)
                    (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)

                    tag_y1 = max(0, y1 - text_h - baseline - 6)
                    tag_y2 = y1
                    tag_x2 = min(w, x1 + text_w + 10)
                    cv2.rectangle(annotated_frame, (x1, tag_y1), (tag_x2, tag_y2), color, -1)

                    # Label text in contrasting dark color
                    cv2.putText(
                        annotated_frame,
                        label_text,
                        (x1 + 5, tag_y2 - baseline - 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (0, 0, 0),
                        font_thick,
                        cv2.LINE_AA,
                    )

        # Draw simple HUD Header Overlay
        annotated_frame = self._draw_hud(
            annotated_frame,
            frame_idx=frame_idx,
            total_frames=total_frames,
            frame_detections=len(detections),
            cumulative_detections=cumulative_detections + len(detections),
            fps=fps_display,
            width=w,
            height=h
        )

        return annotated_frame, detections, class_counts

    def _draw_hud(
        self,
        frame: np.ndarray,
        frame_idx: int,
        total_frames: int,
        frame_detections: int,
        cumulative_detections: int,
        fps: float,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Draw clean info banner on top of the frame."""
        hud_height = max(36, int(height * 0.05))
        overlay = frame.copy()
        
        # Semi-transparent dark banner
        cv2.rectangle(overlay, (0, 0), (width, hud_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        font_scale = max(0.42, min(width, height) / 1400)
        font_thick = 1

        progress_pct = int((frame_idx / max(1, total_frames)) * 100)
        t1 = f"Frame: {frame_idx}/{total_frames} ({progress_pct}%)"
        t2 = f"FPS: {fps:.1f}"
        t3 = f"Detections: {frame_detections}"
        t4 = "Model: cup, hand, phone"

        y_pos = int(hud_height * 0.65)

        cv2.putText(frame, t1, (12, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 215, 255), font_thick, cv2.LINE_AA)
        
        (w1, _), _ = cv2.getTextSize(t1, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        pos2 = 12 + w1 + 25
        cv2.putText(frame, t2, (pos2, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 127), font_thick, cv2.LINE_AA)
        
        (w2, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        pos3 = pos2 + w2 + 25
        cv2.putText(frame, t3, (pos3, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 200, 50), font_thick, cv2.LINE_AA)

        (w4, _), _ = cv2.getTextSize(t4, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        if width - w4 - 15 > pos3 + 100:
            cv2.putText(frame, t4, (width - w4 - 15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (200, 200, 200), font_thick, cv2.LINE_AA)

        return frame

"""Stage 2: YOLO Person Detector with Automatic Fallback and Hardware Acceleration."""
import os
import torch
import logging
import numpy as np
from typing import List, Tuple, Dict, Any, Optional

# Fallback YOLO_CONFIG_DIR when AppData\Roaming\Ultralytics is restricted
if "YOLO_CONFIG_DIR" not in os.environ:
    from pathlib import Path as _Path
    _appdata_yolo = _Path(os.environ.get("APPDATA", "")) / "Ultralytics" / "settings.json"
    try:
        _exists = _appdata_yolo.exists()
        if _exists:
            with open(_appdata_yolo, "rb"):
                pass
    except (PermissionError, OSError):
        _local_yolo_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "storage", ".ultralytics"))
        os.makedirs(_local_yolo_cfg, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = _local_yolo_cfg

from ultralytics import YOLO

logger = logging.getLogger("VisShopAI.YOLODetector")

class YOLOPersonDetector:
    """YOLO Person Detector with automatic fallback (v11n -> v8n) and device auto-detection."""

    def __init__(
        self,
        primary_model_path: str = "models/yolo11n.pt",
        fallback_model_path: str = "models/yolov8n.pt",
        confidence_threshold: float = 0.50,
        iou_threshold: float = 0.45,
        target_classes: Optional[Any] = None,
        device_mode: str = "auto"
    ):
        self.primary_model_path = primary_model_path
        self.fallback_model_path = fallback_model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        # "all" or "*" enables all 80 COCO object classes (classes=None in Ultralytics)
        if isinstance(target_classes, str) and target_classes.lower() in ("all", "*"):
            self.target_classes = None
        elif target_classes is not None:
            self.target_classes = target_classes
        else:
            # COCO classes: 0=person, 24=backpack, 26=handbag, 28=suitcase, 39=bottle, 67=cell phone
            self.target_classes = [0, 24, 26, 28, 39, 67]
        self.device = self._resolve_device(device_mode)

        self.model: Optional[YOLO] = None
        self.active_model_name: str = "none"
        self._load_model()

    def _resolve_device(self, device_mode: str) -> str:
        """Determines computation device (cuda vs cpu)."""
        if device_mode == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            return "cpu"
        elif device_mode == "cpu":
            return "cpu"
        else:  # 'auto'
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Auto-selected compute device for YOLO: {dev.upper()}")
            return dev

    def _load_model(self):
        """Attempts to load primary model; falls back to secondary if missing or corrupt."""
        paths_to_try = [
            (self.primary_model_path, "YOLOv11n"),
            (self.fallback_model_path, "YOLOv8n"),
            ("yolo11n.pt", "YOLOv11n (root)"),
            ("yolov8n.pt", "YOLOv8n (root)")
        ]

        for path, name in paths_to_try:
            if os.path.exists(path):
                try:
                    logger.info(f"Loading {name} detector from: {path} on {self.device}")
                    self.model = YOLO(path)
                    self.model.to(self.device)
                    self.active_model_name = name
                    logger.info(f"Successfully loaded {name}.")
                    return
                except Exception as e:
                    logger.warning(f"Failed to load {name} from {path}: {e}")

        # If none of the local paths worked, load standard yolo11n
        try:
            logger.info(f"Loading YOLOv11n from default ultralytics cache on {self.device}...")
            self.model = YOLO("yolo11n.pt")
            self.model.to(self.device)
            self.active_model_name = "YOLOv11n (cached)"
        except Exception as e:
            logger.error(f"Failed to initialize any YOLO model: {e}")
            raise RuntimeError(f"YOLO detector could not be loaded: {e}")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Runs person detection on frame.
        Returns:
            List of detection dicts:
            [
                {
                    "box_xyxy": [x1, y1, x2, y2],
                    "box_ltwh": [x1, y1, w, h],
                    "confidence": float,
                    "class_id": int,
                    "class_name": str
                }, ...
            ]
        """
        if self.model is None or frame is None:
            return []

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            device=self.device,
            verbose=False
        )

        detections = []
        if not results or len(results) == 0:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = xyxy
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)

            detections.append({
                "box_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "box_ltwh": [float(x1), float(y1), float(w), float(h)],
                "confidence": conf,
                "class_id": cls_id,
                "class_name": self.model.names.get(cls_id, "person")
            })

        return detections

    def format_for_deepsort(self, detections: List[Dict[str, Any]]) -> List[Tuple[List[float], float, str]]:
        """
        Formats person detections for deep-sort-realtime:
        [ ([left, top, w, h], confidence, 'person'), ... ]
        """
        output = []
        for det in detections:
            if det.get("class_id", 0) == 0 or det.get("class_name") == "person":
                output.append((det["box_ltwh"], det["confidence"], det["class_name"]))
        return output

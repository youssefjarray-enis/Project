"""Stage 1: Video Capture Module with Robust Reconnection and FPS Tracking."""
import cv2
import time
import logging
from typing import Optional, Tuple, Union
import numpy as np

logger = logging.getLogger("VisShopAI.VideoCapture")

class VideoCaptureStream:
    """Robust video capture stream supporting USB webcams, RTSP, IP cameras, and local files."""

    def __init__(
        self,
        source: Union[int, str],
        camera_id: str = "cam_0",
        target_resolution: Optional[Tuple[int, int]] = (1280, 720),
        target_fps: int = 30,
        reconnect_interval_sec: float = 3.0,
        auto_reconnect: bool = True
    ):
        self.source = source
        self.camera_id = camera_id
        self.target_resolution = target_resolution
        self.target_fps = target_fps
        self.reconnect_interval_sec = reconnect_interval_sec
        self.auto_reconnect = auto_reconnect

        self.cap: Optional[cv2.VideoCapture] = None
        self.is_connected: bool = False
        self.is_file_source: bool = False
        self.last_reconnect_attempt: float = 0.0

        # FPS calculation state
        self.source_fps: float = float(target_fps)
        self._fps: float = 0.0
        self._frame_count: int = 0
        self._start_time: float = time.time()
        self._last_frame_time: float = time.time()
        self._current_timestamp: float = time.time()

        self._initialize_capture()

    def _initialize_capture(self) -> bool:
        """Attempt to open the video capture source."""
        # Check if source is integer (USB webcam index)
        if isinstance(self.source, str) and self.source.isdigit():
            actual_source = int(self.source)
            self.is_file_source = False
        elif isinstance(self.source, int):
            actual_source = self.source
            self.is_file_source = False
        else:
            actual_source = str(self.source)
            self.is_file_source = not (actual_source.startswith("rtsp://") or actual_source.startswith("http://"))

        logger.info(f"Connecting to video source: {self.source} (Camera ID: {self.camera_id})")

        try:
            if isinstance(actual_source, int):
                # Use DSHOW on Windows for fast webcam enumeration
                self.cap = cv2.VideoCapture(actual_source, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(actual_source)

            if self.cap.isOpened():
                raw_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if 1.0 <= raw_fps <= 240.0:
                    self.source_fps = raw_fps
                else:
                    self.source_fps = float(self.target_fps)
                if self.target_resolution and not self.is_file_source:
                    w, h = self.target_resolution
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                self.is_connected = True
                self._start_time = time.time()
                self._frame_count = 0
                logger.info(f"Camera {self.camera_id} successfully opened (Source FPS: {self.source_fps:.1f}).")
                return True
            else:
                logger.warning(f"Failed to open video source: {self.source}")
                self.is_connected = False
                return False
        except Exception as e:
            logger.error(f"Error initializing camera {self.camera_id}: {e}")
            self.is_connected = False
            return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Reads a frame from the stream.
        Returns:
            (success: bool, frame: Optional[np.ndarray], timestamp: float)
        """
        now = time.time()
        self._current_timestamp = now

        if not self.is_connected or self.cap is None or not self.cap.isOpened():
            if self.auto_reconnect and (now - self.last_reconnect_attempt > self.reconnect_interval_sec):
                self.last_reconnect_attempt = now
                logger.info(f"Attempting to reconnect camera {self.camera_id}...")
                if self._initialize_capture():
                    return self.read_frame()
            return False, None, now

        ret, frame = self.cap.read()

        if not ret or frame is None:
            if self.is_file_source:
                # Video file reached EOF, loop back to start for continuous surveillance test
                logger.debug(f"Looping video file source for camera {self.camera_id}")
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    self.is_connected = False
                    return False, None, now
            else:
                logger.warning(f"Camera stream disconnected or dropped frame: {self.camera_id}")
                self.is_connected = False
                return False, None, now

        # Normalize frame dimensions if target_resolution specified
        if self.target_resolution:
            tw, th = self.target_resolution
            if frame.shape[1] != tw or frame.shape[0] != th:
                frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)

        # Update FPS measurement (moving average)
        self._frame_count += 1
        elapsed = now - self._start_time
        if elapsed > 1.0:
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self._start_time = now

        self._last_frame_time = now
        return True, frame, now

    @property
    def fps(self) -> float:
        """Measured real-time FPS."""
        return self._fps if self._fps > 0 else float(self.target_fps)

    @property
    def stream_fps(self) -> float:
        """Native FPS reported by the video source (or target_fps fallback)."""
        return self.source_fps

    def release(self):
        """Cleanly releases capture resources."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as e:
                logger.error(f"Error releasing camera {self.camera_id}: {e}")
            finally:
                self.cap = None
                self.is_connected = False
        logger.info(f"Camera {self.camera_id} released.")

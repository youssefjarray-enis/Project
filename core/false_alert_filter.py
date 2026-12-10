"""Stage 6: Four-Level Anti-False-Positive Filter Architecture.

Level 1: Contextual Rules (Interaction Duration & Physical Proximity)
Level 2: Temporal Smoothing (Weighted Moving Average over Sliding Window)
Level 3: Hysteresis (Dual Activation / Deactivation Thresholds)
Level 4: Cooldown / Anti-Spam (Suppression of Continuous Duplicate Alerts)
"""

import time
import logging
from collections import deque
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("VisShopAI.FalseAlertFilter")

BEHAVIOR_TO_SCORE_KEY = {
    "pocket_concealment": "pocket_score",
    "under_clothing_concealment": "clothing_score",
    "backpack_concealment": "backpack_score",
    "handbag_concealment": "handbag_score"
}

class TrackBehaviorState:
    """Maintains sliding window observations, smoothed scores, hysteresis state, and cooldowns per track."""

    def __init__(self, track_id: int, window_size: int = 20):
        self.track_id = track_id
        self.window_size = window_size
        # Sliding windows for each behavior
        self.windows: Dict[str, deque] = {
            "pocket_concealment": deque(maxlen=window_size),
            "under_clothing_concealment": deque(maxlen=window_size),
            "backpack_concealment": deque(maxlen=window_size),
            "handbag_concealment": deque(maxlen=window_size)
        }
        # Hysteresis active flags
        self.is_active: Dict[str, bool] = {
            "pocket_concealment": False,
            "under_clothing_concealment": False,
            "backpack_concealment": False,
            "handbag_concealment": False
        }
        # Last alert timestamp for cooldown
        self.last_alert_time: Dict[str, float] = {
            "pocket_concealment": 0.0,
            "under_clothing_concealment": 0.0,
            "backpack_concealment": 0.0,
            "handbag_concealment": 0.0
        }


class FalseAlertFilter:
    """Advanced four-level anti-false-positive filter."""

    def __init__(
        self,
        window_size: int = 20,
        activation_threshold: float = 0.68,
        deactivation_threshold: float = 0.35,
        cooldown_seconds: float = 3.0,
        min_interaction_frames: int = 5,
        sticky_active: bool = False,
    ):
        self.window_size = window_size
        self.activation_threshold = activation_threshold
        self.deactivation_threshold = deactivation_threshold
        self.cooldown_seconds = cooldown_seconds
        self.min_interaction_frames = min_interaction_frames
        self.sticky_active = bool(sticky_active)

        self.track_states: Dict[int, TrackBehaviorState] = {}

    def _get_state(self, track_id: int) -> TrackBehaviorState:
        if track_id not in self.track_states:
            self.track_states[track_id] = TrackBehaviorState(track_id, self.window_size)
        return self.track_states[track_id]

    def _calculate_weighted_moving_average(self, values: deque) -> float:
        """
        Level 2: Weighted moving average favoring recent observations.
        Linear ramp weights from 1 to N.
        """
        if not values:
            return 0.0
        n = len(values)
        weights = list(range(1, n + 1))
        total_weight = sum(weights)
        weighted_sum = sum(v * w for v, w in zip(values, weights))
        return weighted_sum / float(total_weight)

    def process(
        self,
        track_id: int,
        raw_scores: Dict[str, float],
        current_time: Optional[float] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Evaluates raw behavior scores through all four filter levels.

        Returns per-behavior verdict:
        {
            "pocket_concealment": {
                "raw_score": float,
                "smoothed_score": float,
                "is_active_hysteresis": bool,
                "passed_cooldown": bool,
                "trigger_alert": bool
            }, ...
        }
        """
        now = time.time() if current_time is None else current_time
        state = self._get_state(track_id)
        verdicts = {}

        for b_name, score_key in BEHAVIOR_TO_SCORE_KEY.items():
            raw_val = float(raw_scores.get(score_key, 0.0))

            # Level 1 & 2: Push into sliding window and smooth
            window = state.windows[b_name]
            window.append(raw_val)
            smoothed = self._calculate_weighted_moving_average(window)

            # Level 3: Hysteresis evaluation
            currently_active = state.is_active[b_name]
            if not currently_active:
                # Need smoothed score >= activation_threshold AND sufficient observations
                if smoothed >= self.activation_threshold and len(window) >= self.min_interaction_frames:
                    state.is_active[b_name] = True
                    currently_active = True
            else:
                # Remains active permanently if sticky_active, else until smoothed drops below deactivation
                if not self.sticky_active and smoothed < self.deactivation_threshold:
                    state.is_active[b_name] = False
                    currently_active = False

            # Level 4: Cooldown / anti-spam mechanism
            passed_cooldown = (now - state.last_alert_time[b_name]) >= self.cooldown_seconds
            trigger_alert = False

            if currently_active and passed_cooldown:
                trigger_alert = True
                state.last_alert_time[b_name] = now

            verdicts[b_name] = {
                "raw_score": raw_val,
                "smoothed_score": round(smoothed, 3),
                "is_active_hysteresis": currently_active,
                "passed_cooldown": passed_cooldown,
                "trigger_alert": trigger_alert
            }

        return verdicts

    def cleanup_old_tracks(self, active_track_ids: List[int]):
        """Prunes tracking states for people who left the scene."""
        current_active = set(active_track_ids)
        stale_ids = [tid for tid in self.track_states if tid not in current_active]
        for tid in stale_ids:
            del self.track_states[tid]

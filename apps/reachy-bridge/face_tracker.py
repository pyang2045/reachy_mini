"""Face detection, tracking, and gaze analysis for Reachy Mini using MediaPipe."""

import logging
import math
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import mediapipe as mp
import numpy as np
from reachy_mini import ReachyMini

from pet.emotions import Pose, pose
from pet.motion import MotionMixer, to_head

logger = logging.getLogger(__name__)

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
MODEL_PATH = Path(__file__).parent / "face_landmarker.task"

# Blendshape indices for eye gaze direction (MediaPipe FaceLandmarker)
_EYE_LOOK_DOWN_LEFT = 11
_EYE_LOOK_DOWN_RIGHT = 12
_EYE_LOOK_IN_LEFT = 13
_EYE_LOOK_IN_RIGHT = 14
_EYE_LOOK_OUT_LEFT = 15
_EYE_LOOK_OUT_RIGHT = 16
_EYE_LOOK_UP_LEFT = 17
_EYE_LOOK_UP_RIGHT = 18

# Only lateral (In/Out) and upward (Up) gaze indicate looking away.
# DownL/DownR are excluded because the camera sits below the face,
# so looking down IS looking at the camera.
_GAZE_BLENDSHAPE_INDICES = [
    _EYE_LOOK_IN_LEFT,
    _EYE_LOOK_IN_RIGHT,
    _EYE_LOOK_OUT_LEFT,
    _EYE_LOOK_OUT_RIGHT,
    _EYE_LOOK_UP_LEFT,
    _EYE_LOOK_UP_RIGHT,
]

_GAZE_BLENDSHAPE_NAMES = [
    "InL", "InR", "OutL", "OutR", "UpL", "UpR",
]

# Thresholds
_BLENDSHAPE_STRAIGHT_THRESHOLD = 0.5  # Below this, eyes are looking at camera (tolerates side angles)
_HEAD_YAW_THRESHOLD = 30.0  # degrees
_HEAD_PITCH_THRESHOLD = 30.0  # degrees

# Clamp tracking coords to this fraction of frame to avoid IK collisions at edges
_TRACK_MARGIN = 0.25  # 25% margin on each side → safe 50% central region

# Gaze debounce: require sustained gaze/loss before state transitions
_GAZE_ON_DELAY = 0.3   # seconds of sustained gaze before tracking starts
_GAZE_OFF_DELAY = 5.0  # seconds of sustained loss before tracking stops
_BLIND_AFTER = 5.0  # seconds without a picture before the camera counts as off

# Body rotation: maps face horizontal offset to body yaw
_BODY_YAW_GAIN = 1.2  # radians of body yaw per unit of normalized offset (~69° max)
_BODY_YAW_SMOOTHING = 0.3  # EMA alpha for body yaw

# Landmark indices
_NOSE_TIP = 1
_LEFT_EAR = 234
_RIGHT_EAR = 454


class FaceSearch:
    """Where to look when nobody is in view.

    First it waits where the face was, then it glances around, mostly upwards:
    the robot sits on a desk, so a face is usually above the level view.
    """

    HOLD = 2.0
    GLANCE = 1.8
    AGAIN_AFTER = 20.0  # shortest time between searches started by a voice
    GLANCES = (
        pose(pitch=-20),
        pose(pitch=-20, yaw=25, body=15),
        pose(pitch=-20, yaw=-25, body=-15),
        pose(pitch=-8),
    )

    def __init__(self) -> None:
        """Start idle."""
        self._began: float | None = None
        self._ended = float("-inf")

    @property
    def active(self) -> bool:
        """Whether a search is going on."""
        return self._began is not None

    def begin(self, now: float, hold: bool = True) -> None:
        """Start searching, after waiting a moment if `hold`."""
        self._began = now if hold else now - self.HOLD

    def heard(self, now: float) -> None:
        """Search because someone out of view is talking."""
        if not self.active and now - self._ended > self.AGAIN_AFTER:
            self.begin(now, hold=False)

    def found(self, now: float) -> None:
        """End the search where the head is."""
        self._began = None
        self._ended = now

    def look(self, now: float) -> Pose | None:
        """Return where to look now, or None to stay put. Ends by itself."""
        if self._began is None or now < self._began + self.HOLD:
            return None
        i = int((now - self._began - self.HOLD) / self.GLANCE)
        if i < len(self.GLANCES):
            return self.GLANCES[i]
        self.found(now)
        return pose()


def _ensure_model() -> str:
    """Download the FaceLandmarker model if not already cached."""
    if not MODEL_PATH.exists():
        logger.info(f"Downloading face landmarker model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        logger.info("Model downloaded")
    return str(MODEL_PATH)


class FaceTracker:
    """Detects faces via MediaPipe and drives Reachy Mini head to follow the largest face."""

    def __init__(
        self,
        mini: ReachyMini,
        mixer: MotionMixer,
        emotion_playing: threading.Event,
        hearing: Callable[[], bool] = lambda: False,
        smoothing_alpha: float = 0.4,
        face_lost_timeout: float = 1.0,
        detection_confidence: float = 0.5,
    ) -> None:
        """Set up idle state; nothing connects until started."""
        self.mini = mini
        self.mixer = mixer
        self.emotion_playing = emotion_playing
        self._hearing = hearing
        self._search = FaceSearch()
        self.smoothing_alpha = smoothing_alpha
        self.face_lost_timeout = face_lost_timeout
        self.detection_confidence = detection_confidence

        self._enabled = threading.Event()
        self._enabled.set()  # enabled by default
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # Tracking state (read by status endpoint)
        self.face_detected = False
        self.fps: float = 0.0
        self.looking_at_camera = False
        self.gaze_confidence: float = 0.0
        self._last_frame = float("-inf")

        # Internal state
        self._smooth_u: float = 0.0
        self._smooth_v: float = 0.0
        self._smooth_body_yaw: float = 0.0
        self._was_tracking = False  # True when head is actively following a face
        # Gaze debounce state
        self._raw_gaze = False  # raw per-frame gaze result (before debounce)
        self._gaze_last_change = 0.0  # when _raw_gaze last changed

    def start(self) -> None:
        """Load the face model and start the tracking thread."""
        _ensure_model()
        self._stop.clear()
        self._thread = threading.Thread(target=self._tracking_loop, daemon=True)
        self._thread.start()
        logger.info("FaceTracker started")

    def stop(self) -> None:
        """Stop the tracking thread."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("FaceTracker stopped")

    def enable(self) -> None:
        """Turn tracking on."""
        self._enabled.set()
        logger.info("FaceTracker enabled")

    def disable(self) -> None:
        """Turn tracking off."""
        self._enabled.clear()
        self.face_detected = False
        self.looking_at_camera = False
        self.gaze_confidence = 0.0
        self.mixer.look_away()
        logger.info("FaceTracker disabled")

    @property
    def enabled(self) -> bool:
        """Whether tracking is turned on."""
        return self._enabled.is_set()

    @property
    def someone_here(self) -> bool | None:
        """Whether a face is in view, or None while there are no pictures."""
        if not self.enabled or time.monotonic() - self._last_frame > _BLIND_AFTER:
            return None
        return self.face_detected

    @property
    def paused_for_emotion(self) -> bool:
        """Whether tracking is yielding to an emotion move."""
        return self.emotion_playing.is_set()

    def _analyze_gaze(self, face_blendshapes, transformation_matrix) -> tuple[bool, float]:
        """Analyze gaze direction from blendshapes and head pose.

        Returns (looking_at_camera, confidence) where confidence is 0.0–1.0.
        """
        # --- Eye gaze from blendshapes ---
        gaze_scores = [face_blendshapes[i].score for i in _GAZE_BLENDSHAPE_INDICES]
        max_gaze = max(gaze_scores)
        eyes_straight = max_gaze < _BLENDSHAPE_STRAIGHT_THRESHOLD
        # Confidence: 1.0 when all scores are 0, drops toward 0 at threshold
        eye_confidence = max(0.0, 1.0 - max_gaze / _BLENDSHAPE_STRAIGHT_THRESHOLD)

        # Log blendshape scores for debugging
        scores_str = " ".join(f"{n}={s:.2f}" for n, s in zip(_GAZE_BLENDSHAPE_NAMES, gaze_scores))
        logger.debug("Blendshapes: %s | max=%.2f eyes_straight=%s", scores_str, max_gaze, eyes_straight)

        # --- Head pose from transformation matrix ---
        mat = np.array(transformation_matrix).reshape(4, 4)
        # Extract rotation sub-matrix — ZYX Euler angles (Tait-Bryan)
        r20 = mat[2, 0]
        r21, r22 = mat[2, 1], mat[2, 2]

        # Yaw (Y rotation) and pitch (X rotation) in degrees
        yaw = math.degrees(math.atan2(-r20, math.sqrt(r21 * r21 + r22 * r22)))
        pitch = math.degrees(math.atan2(r21, r22))

        head_facing = abs(yaw) < _HEAD_YAW_THRESHOLD and abs(pitch) < _HEAD_PITCH_THRESHOLD
        # Head confidence: 1.0 when centered, drops toward 0 at threshold
        yaw_conf = max(0.0, 1.0 - abs(yaw) / _HEAD_YAW_THRESHOLD)
        pitch_conf = max(0.0, 1.0 - abs(pitch) / _HEAD_PITCH_THRESHOLD)
        head_confidence = min(yaw_conf, pitch_conf)

        looking = eyes_straight and head_facing
        confidence = min(eye_confidence, head_confidence)

        return looking, round(confidence, 3)

    def _update_gaze_debounced(self, raw_looking: bool, now: float) -> None:
        """Update looking_at_camera with debounce to prevent flickering."""
        if raw_looking != self._raw_gaze:
            # Raw state changed — reset the timer
            self._raw_gaze = raw_looking
            self._gaze_last_change = now

        held_duration = now - self._gaze_last_change

        if raw_looking and not self.looking_at_camera:
            # Wants to start tracking — require sustained gaze
            if held_duration >= _GAZE_ON_DELAY:
                self.looking_at_camera = True
                logger.info("Gaze locked (sustained %.1fs)", held_duration)
        elif not raw_looking and self.looking_at_camera:
            # Wants to stop tracking — require sustained loss
            if held_duration >= _GAZE_OFF_DELAY:
                self.looking_at_camera = False
                logger.info("Gaze unlocked (lost %.1fs)", held_duration)

    def _compute_body_yaw(self, smooth_u: float, w: int) -> float:
        """Compute body yaw from face horizontal position.

        Face at center → 0. Face to the right → negative yaw (turn right).
        Face to the left → positive yaw (turn left).
        """
        norm_x = (smooth_u - w / 2) / (w / 2)  # -1 (left) to +1 (right)
        target_yaw = -norm_x * _BODY_YAW_GAIN
        # EMA smoothing for body rotation (slower than head)
        self._smooth_body_yaw = (
            _BODY_YAW_SMOOTHING * target_yaw
            + (1 - _BODY_YAW_SMOOTHING) * self._smooth_body_yaw
        )
        return self._smooth_body_yaw

    def _tracking_loop(self) -> None:
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_face_detection_confidence=self.detection_confidence,
            min_face_presence_confidence=self.detection_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=4,
        )

        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            last_face_time = 0.0
            lost = True  # not merely paused while the pet plays a move
            frame_count = 0
            fps_start = time.monotonic()
            self._search.begin(fps_start, hold=False)

            while not self._stop.is_set():
                # Wait if disabled
                if not self._enabled.is_set():
                    time.sleep(0.05)
                    continue

                # Pause while emotion is playing
                if self.emotion_playing.is_set():
                    self.face_detected = False
                    time.sleep(0.05)
                    continue

                frame = self.mini.media.get_frame()
                if frame is None:
                    time.sleep(0.03)
                    continue

                # FPS tracking
                frame_count += 1
                now = self._last_frame = time.monotonic()
                elapsed = now - fps_start
                if elapsed >= 1.0:
                    self.fps = frame_count / elapsed
                    frame_count = 0
                    fps_start = now

                h, w, _ = frame.shape

                # MediaPipe tasks API expects RGB mp.Image
                rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect(mp_image)

                if result.face_landmarks:
                    # Pick largest face by ear-to-ear landmark distance
                    best_idx = 0
                    best_size = 0.0
                    for i, landmarks in enumerate(result.face_landmarks):
                        left_ear = landmarks[_LEFT_EAR]
                        right_ear = landmarks[_RIGHT_EAR]
                        dx = (left_ear.x - right_ear.x) * w
                        dy = (left_ear.y - right_ear.y) * h
                        size = math.sqrt(dx * dx + dy * dy)
                        if size > best_size:
                            best_size = size
                            best_idx = i

                    landmarks = result.face_landmarks[best_idx]
                    nose = landmarks[_NOSE_TIP]
                    raw_u = nose.x * w
                    raw_v = nose.y * h

                    # EMA smoothing
                    if not self.face_detected:
                        # First detection — snap to position
                        self._smooth_u = raw_u
                        self._smooth_v = raw_v
                        self._smooth_body_yaw = 0.0
                    else:
                        a = self.smoothing_alpha
                        self._smooth_u = a * raw_u + (1 - a) * self._smooth_u
                        self._smooth_v = a * raw_v + (1 - a) * self._smooth_v

                    if lost:
                        lost = False
                        if last_face_time:
                            gone = now - last_face_time
                            logger.info("Face found again after %.1f s", gone)
                        else:
                            logger.info("Face found")
                    self.face_detected = True
                    last_face_time = now
                    if self._search.active:
                        self._search.found(now)

                    # Analyze gaze if blendshapes and transformation matrix available
                    if (
                        result.face_blendshapes
                        and result.facial_transformation_matrixes
                        and len(result.face_blendshapes) > best_idx
                        and len(result.facial_transformation_matrixes) > best_idx
                    ):
                        raw_looking, self.gaze_confidence = self._analyze_gaze(
                            result.face_blendshapes[best_idx],
                            result.facial_transformation_matrixes[best_idx],
                        )
                        self._update_gaze_debounced(raw_looking, now)
                    else:
                        self._update_gaze_debounced(False, now)
                        self.gaze_confidence = 0.0

                    # Only move head + body when person is looking at camera (debounced)
                    if self.looking_at_camera:
                        self._was_tracking = True
                        try:
                            # Clamp head tracking to safe region
                            clamped_u = max(w * _TRACK_MARGIN, min(self._smooth_u, w * (1 - _TRACK_MARGIN)))
                            clamped_v = max(h * _TRACK_MARGIN, min(self._smooth_v, h * (1 - _TRACK_MARGIN)))
                            pose = self.mini.look_at_image(
                                int(clamped_u),
                                int(clamped_v),
                                perform_movement=False,
                            )
                            # Body rotates toward face based on horizontal position
                            body_yaw = self._compute_body_yaw(self._smooth_u, w)

                            logger.debug(
                                "Tracking: raw=(%.0f,%.0f) clamped=(%d,%d) frame=%dx%d "
                                "nose_norm=(%.3f,%.3f) body_yaw=%.1f°",
                                self._smooth_u, self._smooth_v,
                                int(clamped_u), int(clamped_v), w, h,
                                nose.x, nose.y,
                                math.degrees(body_yaw),
                            )
                            self.mixer.look(pose, body_yaw)
                        except Exception as e:
                            logger.warning(
                                "IK failed: raw=(%.0f,%.0f) clamped=(%d,%d) frame=%dx%d "
                                "nose_norm=(%.3f,%.3f) — %s",
                                self._smooth_u, self._smooth_v,
                                int(clamped_u), int(clamped_v), w, h,
                                nose.x, nose.y, e,
                            )
                    elif self._was_tracking:
                        # Looking elsewhere, but still here: keep them in view.
                        self._was_tracking = False
                        logger.info("Gaze lost (debounced), staying put")

                elif self.face_detected and (now - last_face_time > self.face_lost_timeout):
                    was_looking = self.looking_at_camera
                    self.face_detected = False
                    self.looking_at_camera = False
                    self.gaze_confidence = 0.0
                    self._raw_gaze = False
                    if was_looking:
                        logger.info("Gaze lost (face disappeared)")
                    self._was_tracking = False
                    self._smooth_body_yaw = 0.0
                    lost = True
                    logger.info("Face lost, searching")
                    self._search.begin(now)

                if not self.face_detected:
                    if self._hearing():
                        self._search.heard(now)
                    target = self._search.look(now)
                    if target is not None:
                        self.mixer.look(to_head(target), float(target[8]))

                # Target ~30 Hz
                time.sleep(0.033)

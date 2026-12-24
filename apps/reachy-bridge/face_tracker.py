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
from pet.motion import MotionMixer, to_head, to_pose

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

# Share of the way that the body turns along with the head.
_BODY_SHARE = 0.6

# Landmark indices
_NOSE_TIP = 1
_LEFT_EAR = 234
_RIGHT_EAR = 454
_FOREHEAD = 10
_CHIN = 152


class Aim:
    """Where a face is, steadied, as the head pitch and yaw that face it.

    Kept as a direction in the room, not as a place in the picture: that moves
    whenever the head does, and chasing it made the head overshoot.
    """

    FOLLOW = 0.35  # share of each new sighting that is believed
    DEADBAND = math.radians(2.0)

    def __init__(self) -> None:
        """Start without a face."""
        self.direction: tuple[float, float] | None = None
        self._believed = (0.0, 0.0)

    def reset(self) -> None:
        """Forget where the face was."""
        self.direction = None

    def update(self, pitch: float, yaw: float) -> tuple[float, float]:
        """Take in a sighting and return where to aim, in radians."""
        if self.direction is None:
            self._believed = self.direction = (pitch, yaw)
            return self.direction
        self._believed = (
            self._believed[0] + self.FOLLOW * (pitch - self._believed[0]),
            self._believed[1] + self.FOLLOW * (yaw - self._believed[1]),
        )
        if math.dist(self._believed, self.direction) > self.DEADBAND:
            self.direction = self._believed
        return self.direction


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


class Views:
    """Which square of the picture to search for a face, one per frame.

    The face model shrinks what it is given to a small square, so in the whole
    wide picture it only finds faces close to the camera. While a face is
    followed it gets a square around that face; otherwise the squares take turns.
    """

    AROUND = 3.0  # side of the square around a face, in face heights
    SMALLEST = 0.35  # of the picture's height
    MISSES = 3  # frames without the face before looking elsewhere
    CHECK_EVERY = 15  # frames between looks for somebody closer

    def __init__(self) -> None:
        """Start without a face."""
        self._face: tuple[float, float, float] | None = None
        self._misses = 0
        self._frame = 0
        self._turn = 0
        self._checking = False

    @staticmethod
    def squares(w: int, h: int) -> list[tuple[int, int, int]]:
        """Return squares (left, top, side) covering the picture, large ones first."""
        tall, small = min(w, h), int(min(w, h) * 0.6)
        found = []
        for side, columns, rows in ((tall, 3, 1), (small, 4, 2)):
            for row in range(rows):
                for column in range(columns):
                    left = (w - side) * column // (columns - 1)
                    top = (h - side) * row // max(rows - 1, 1)
                    found.append((left, top, side))
        return found

    def next(self, w: int, h: int) -> tuple[int, int, int]:
        """Return the square (left, top, side) to search in this frame."""
        self._frame += 1
        self._checking = self._face is not None and self._frame % self.CHECK_EVERY == 0
        squares = self.squares(w, h)
        if self._face is None or self._checking:
            # Only the large squares can show somebody closer.
            self._turn = (self._turn + 1) % (3 if self._checking else len(squares))
            return squares[self._turn]
        u, v, size = self._face
        side = int(min(max(size * self.AROUND, h * self.SMALLEST), w, h))
        left = int(min(max(u - side / 2, 0), w - side))
        top = int(min(max(v - side / 2, 0), h - side))
        return left, top, side

    def seen(self, u: float, v: float, size: float) -> bool:
        """Take in a face. Return False if it is not the one to follow."""
        if self._checking and self._face is not None and size < self._face[2] * 1.3:
            return False
        self._face = (u, v, size)
        self._misses = 0
        return True

    def missed(self) -> None:
        """Take in that the square held no face."""
        if self._checking:
            return
        self._misses += 1
        if self._misses >= self.MISSES:
            self._face = None


def _ensure_model() -> str:
    """Download the FaceLandmarker model if not already cached."""
    if not MODEL_PATH.exists():
        logger.info(f"Downloading face landmarker model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        logger.info("Model downloaded")
    return str(MODEL_PATH)


def _face_size(landmarks) -> float:
    """Return a face's size as a share of the square, also when seen from the side."""

    def apart(a: int, b: int) -> float:
        return math.hypot(landmarks[a].x - landmarks[b].x, landmarks[a].y - landmarks[b].y)

    return max(apart(_LEFT_EAR, _RIGHT_EAR), apart(_FOREHEAD, _CHIN))


class FaceTracker:
    """Detects faces via MediaPipe and drives Reachy Mini head to follow the largest face."""

    def __init__(
        self,
        mini: ReachyMini,
        mixer: MotionMixer,
        emotion_playing: threading.Event,
        hearing: Callable[[], bool] = lambda: False,
        face_lost_timeout: float = 1.0,
        detection_confidence: float = 0.5,
    ) -> None:
        """Set up idle state; nothing connects until started."""
        self.mini = mini
        self.mixer = mixer
        self.emotion_playing = emotion_playing
        self._hearing = hearing
        self._search = FaceSearch()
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
        self._picture: np.ndarray | None = None

        # Internal state
        self._aim = Aim()
        self._views = Views()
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

    def view(self) -> np.ndarray | None:
        """Return what the camera sees now, or None if it gives no picture."""
        if time.monotonic() - self._last_frame < 0.5:
            return self._picture
        # Tracking is paused or off, so nobody else is reading the camera.
        return self.mini.media.get_frame()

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

    def _follow(self, u: float, v: float, w: int, h: int) -> None:
        """Turn towards a face seen at a pixel, wherever the person looks."""
        # The camera model is least accurate at the edges. Aiming inside them
        # still gets there, as the face nears the middle.
        u = max(w * _TRACK_MARGIN, min(u, w * (1 - _TRACK_MARGIN)))
        v = max(h * _TRACK_MARGIN, min(v, h * (1 - _TRACK_MARGIN)))
        try:
            seen = to_pose(
                self.mini.look_at_image(int(u), int(v), perform_movement=False)
            )
        except Exception as e:
            logger.warning("Cannot aim at the face: %s", e)
            return
        pitch, yaw = self._aim.update(float(seen[4]), float(seen[5]))
        self.mixer.look(
            to_head(pose(pitch=math.degrees(pitch), yaw=math.degrees(yaw))),
            yaw * _BODY_SHARE,
        )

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

                self._picture = frame

                h, w, _ = frame.shape

                # MediaPipe tasks API expects RGB mp.Image
                left, top, side = self._views.next(w, h)
                square = frame[top : top + side, left : left + side]
                rgb_frame = np.ascontiguousarray(square[:, :, ::-1])
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect(mp_image)

                # Pick the largest face
                best_idx, best_size = 0, 0.0
                for i, landmarks in enumerate(result.face_landmarks):
                    size = _face_size(landmarks) * side
                    if size > best_size:
                        best_idx, best_size = i, size

                following = False
                if result.face_landmarks:
                    nose = result.face_landmarks[best_idx][_NOSE_TIP]
                    u, v = left + nose.x * side, top + nose.y * side
                    following = self._views.seen(u, v, best_size)
                else:
                    self._views.missed()

                if following:
                    raw_u, raw_v, raw_size = u, v, best_size
                    if not self.face_detected:
                        self._aim.reset()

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

                    self._follow(raw_u, raw_v, w, h)

                elif self.face_detected and (now - last_face_time > self.face_lost_timeout):
                    was_looking = self.looking_at_camera
                    self.face_detected = False
                    self.looking_at_camera = False
                    self.gaze_confidence = 0.0
                    self._raw_gaze = False
                    if was_looking:
                        logger.info("Gaze lost (face disappeared)")
                    lost = True
                    pitch, yaw = np.degrees(self._aim.direction or (0.0, 0.0))
                    logger.info(
                        "Face lost, searching (head aimed %.0f up, %.0f left; "
                        "face was at %.2f, %.2f of the picture, %.0f%% of its height)",
                        -pitch, yaw, raw_u / w, raw_v / h, 100 * raw_size / h,
                    )
                    self._search.begin(now)

                if not self.face_detected:
                    if self._hearing():
                        self._search.heard(now)
                    target = self._search.look(now)
                    if target is not None:
                        self.mixer.look(to_head(target), float(target[8]))

                # Target ~30 Hz
                time.sleep(0.033)

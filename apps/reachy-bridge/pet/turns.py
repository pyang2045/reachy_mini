"""Works out when the person starts and finishes speaking."""

import hashlib
import logging
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

Audio = npt.NDArray[np.float32]

SAMPLE_RATE = 16000
FRAME = 512  # samples per VAD step at 16 kHz, fixed by the model
FRAME_SECONDS = FRAME / SAMPLE_RATE
_CONTEXT = 64  # samples of the previous frame the model expects in front

MODEL_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/"
    "src/silero_vad/data/silero_vad.onnx"
)
MODEL_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
MODEL_PATH = Path(__file__).parent / "silero_vad.onnx"


class SpeechDetector:
    """Silero VAD on the CPU, so it keeps up while the GPU is busy talking."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        """Load the model, downloading it the first time."""
        import onnxruntime

        if not model_path.exists():
            logger.info("Downloading the speech detector to %s", model_path)
            with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
                raise RuntimeError("speech detector download does not match its hash")
            tmp = model_path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(model_path)

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        """Forget earlier audio."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)

    def __call__(self, frame: Audio) -> float:
        """Return the probability that one FRAME of audio holds speech."""
        window = np.concatenate([self._context, frame[None, :]], axis=1)
        out, self._state = self._session.run(
            None,
            {
                "input": window,
                "state": self._state,
                "sr": np.array(SAMPLE_RATE, dtype=np.int64),
            },
        )
        self._context = window[:, -_CONTEXT:]
        return float(out[0, 0])


@dataclass(frozen=True)
class TurnTuning:
    """Timings, in seconds, that trade speed against cutting people off."""

    start: float = 0.10  # speech needed to open a turn
    # While the pet talks, its own voice can leak into the microphone, so an
    # interruption has to be longer and clearer.
    barge_in: float = 0.35
    threshold: float = 0.5
    barge_in_threshold: float = 0.8
    check: float = 0.22  # silence before asking whether the sentence is over
    # Silence that ends the turn whatever the answer. Going on after this still
    # works: the unanswered part is joined to what follows.
    give_up: float = 0.7
    lead_in: float = 0.4  # audio kept from before speech was noticed
    longest: float = 30.0


class TurnTaker:
    """Turns a stream of microphone audio into finished utterances."""

    def __init__(
        self,
        detect: Callable[[Audio], float],
        finished: Callable[[Audio], bool],
        tuning: TurnTuning = TurnTuning(),
    ) -> None:
        """`finished` judges from the audio whether a pause ends the turn."""
        self._detect = detect
        self._finished = finished
        self._tuning = tuning
        self._pending = np.zeros(0, dtype=np.float32)
        self.last_silence = 0.0  # the pause that ended the latest utterance
        self.ended_by = ""  # "model", "silence" or "length"
        self.reset()

    def reset(self) -> None:
        """Drop any audio held so far."""
        self._frames: list[Audio] = []
        self._pending = np.zeros(0, dtype=np.float32)
        self._voiced = 0.0
        self._silence = 0.0
        self._checked = False
        self.speaking = False

    def feed(self, audio: Audio, pet_talking: bool) -> Optional[Audio]:
        """Add 16 kHz mono audio. Returns the utterance once a turn ends."""
        self._pending = np.concatenate([self._pending, audio])
        while len(self._pending) >= FRAME:
            frame, self._pending = self._pending[:FRAME], self._pending[FRAME:]
            utterance = self._step(frame, pet_talking)
            if utterance is not None:
                return utterance
        return None

    def _step(self, frame: Audio, pet_talking: bool) -> Optional[Audio]:
        t = self._tuning
        self._frames.append(frame)
        probability = self._detect(frame)

        if not self.speaking:
            threshold = t.barge_in_threshold if pet_talking else t.threshold
            needed = t.barge_in if pet_talking else t.start
            if probability >= threshold:
                self._voiced += FRAME_SECONDS
            else:
                self._voiced = max(0.0, self._voiced - FRAME_SECONDS)
            if self._voiced >= needed:
                self.speaking = True
                self._silence = 0.0
                self._checked = False
            else:
                keep = int((t.lead_in + t.barge_in) / FRAME_SECONDS)
                self._frames = self._frames[-keep:]
            return None

        if probability >= t.threshold - 0.15:
            self._silence = 0.0
            self._checked = False
        else:
            self._silence += FRAME_SECONDS

        too_long = len(self._frames) * FRAME_SECONDS >= t.longest
        over = self._silence >= t.give_up or too_long
        ended_by = "length" if too_long else "silence"
        if not over and not self._checked and self._silence >= t.check:
            self._checked = True
            over = self._finished(np.concatenate(self._frames))
            ended_by = "model"
        if not over:
            return None
        utterance = np.concatenate(self._frames)
        pending = self._pending
        self.last_silence = self._silence
        self.ended_by = ended_by
        self.reset()
        self._pending = pending
        return utterance

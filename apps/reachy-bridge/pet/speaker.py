"""Streams the pet's voice to the robot and tracks what has been heard."""

import threading
import time
from collections.abc import Callable
from math import gcd
from typing import Any

import numpy as np
import scipy.signal

from .turns import Audio


class StreamResampler:
    """Resamples audio that arrives in pieces, without clicks at the joins."""

    def __init__(self, source: int, target: int) -> None:
        """Convert from one sample rate to another."""
        g = gcd(source, target)
        self._up, self._down = target // g, source // g
        # Context on both sides of each piece hides the filter's edges.
        self._pad = 32 * self._down
        self.reset()

    def reset(self) -> None:
        """Forget earlier audio."""
        self._held = np.zeros(self._pad, dtype=np.float32)

    def feed(self, audio: Audio) -> Audio:
        """Convert a piece; a few milliseconds are held back for the next."""
        if self._up == self._down:
            return audio
        data = np.concatenate([self._held, audio])
        usable = (len(data) - 2 * self._pad) // self._down * self._down
        if usable <= 0:
            self._held = data
            return np.zeros(0, dtype=np.float32)
        window = data[: usable + 2 * self._pad]
        self._held = data[usable:]
        out = scipy.signal.resample_poly(window, self._up, self._down)
        edge = self._pad // self._down * self._up
        length = usable // self._down * self._up
        return np.asarray(out[edge : edge + length], dtype=np.float32)

    def flush(self) -> Audio:
        """Return the held-back tail and start afresh."""
        if self._up == self._down:
            return np.zeros(0, dtype=np.float32)
        out = self.feed(np.zeros(2 * self._pad, dtype=np.float32))
        self.reset()
        return out


class Speaker:
    """Plays streamed speech and knows when it will have been heard."""

    def __init__(
        self,
        media: Any,
        source_rate: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Prepare to play `source_rate` audio on the robot."""
        self._media = media
        self._clock = clock
        self._rate = media.get_output_audio_samplerate()
        self._channels = media.get_output_channels()
        self._resampler = StreamResampler(source_rate, self._rate)
        self._lock = threading.Lock()
        self._heard_until = 0.0

    @property
    def talking(self) -> bool:
        """Whether queued speech is still playing."""
        return self._clock() < self._heard_until

    @property
    def next_sound_at(self) -> float:
        """When audio written now would start playing."""
        return max(self._clock(), self._heard_until)

    def write(self, audio: Audio) -> None:
        """Queue a piece of speech."""
        self._push(self._resampler.feed(audio))

    def end_line(self) -> None:
        """Finish the current line."""
        self._push(self._resampler.flush())

    def _push(self, samples: Audio) -> None:
        if not samples.size:
            return
        samples = np.clip(samples, -1.0, 1.0)
        if self._channels > 1:
            samples = np.tile(samples[:, None], (1, self._channels))
        with self._lock:
            self._media.push_audio_sample(samples)
            self._heard_until = self.next_sound_at + len(samples) / self._rate

    def silence(self) -> None:
        """Stop at once and drop everything queued."""
        with self._lock:
            self._media.audio.clear_player()
            self._resampler.reset()
            self._heard_until = 0.0

import numpy as np
import pytest
import scipy.signal

from pet.speaker import Speaker, StreamResampler
from pet.turns import FRAME, FRAME_SECONDS, SAMPLE_RATE, TurnTaker


def audio(seconds, level):
    """Fake audio whose level is the speech probability the detector reports."""
    return np.full(round(seconds / FRAME_SECONDS) * FRAME, level, dtype=np.float32)


def taker(finished=lambda a: True):
    return TurnTaker(lambda frame: float(frame[0]), finished)


def test_a_finished_sentence_ends_quickly():
    turns = taker()
    assert turns.feed(audio(1.0, 0.9), False) is None
    utterance = turns.feed(audio(0.5, 0.0), False)

    assert utterance is not None
    assert turns.last_silence < 0.3
    assert len(utterance) / SAMPLE_RATE == pytest.approx(1.25, abs=0.1)


def test_a_mid_sentence_pause_waits_longer():
    turns = taker(finished=lambda a: False)
    turns.feed(audio(1.0, 0.9), False)

    assert turns.feed(audio(0.8, 0.0), False) is None
    assert turns.feed(audio(0.5, 0.0), False) is not None


def test_talking_again_after_a_pause_continues_the_turn():
    turns = taker(finished=lambda a: False)
    turns.feed(audio(1.0, 0.9), False)
    turns.feed(audio(0.6, 0.0), False)
    assert turns.feed(audio(1.0, 0.9), False) is None
    utterance = turns.feed(audio(1.5, 0.0), False)

    assert len(utterance) / SAMPLE_RATE > 3.0


def test_clicks_are_not_speech():
    turns = taker()
    for _ in range(10):
        turns.feed(audio(0.064, 0.95), False)
        turns.feed(audio(0.3, 0.0), False)

    assert not turns.speaking


def test_the_pets_own_echo_does_not_interrupt_it():
    turns = taker()
    turns.feed(audio(2.0, 0.6), True)
    turns.feed(audio(0.2, 0.95), True)
    assert not turns.speaking

    turns.feed(audio(0.5, 0.95), True)
    assert turns.speaking


def test_memory_stays_bounded_in_a_silent_room():
    turns = taker()
    turns.feed(audio(120, 0.0), False)

    assert len(turns._frames) * FRAME_SECONDS < 1.0


@pytest.mark.parametrize(("source", "target"), [(24000, 16000), (24000, 48000)])
def test_streamed_resampling_matches_doing_it_at_once(source, target):
    t = np.arange(source) / source
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    resampler = StreamResampler(source, target)
    pieces = [resampler.feed(p) for p in np.array_split(tone, 37)]
    streamed = np.concatenate([*pieces, resampler.flush()])[:target]

    whole = scipy.signal.resample_poly(tone, target, source)
    assert len(streamed) >= target * 0.999
    assert np.abs(streamed[200:-200] - whole[200:-200]).max() < 5e-3


def test_the_speaker_knows_when_a_line_has_been_heard():
    now = [10.0]
    pushed = []

    class Media:
        class audio:
            @staticmethod
            def clear_player():
                pushed.clear()

        get_output_audio_samplerate = staticmethod(lambda: 16000)
        get_output_channels = staticmethod(lambda: 2)
        push_audio_sample = staticmethod(pushed.append)

    speaker = Speaker(Media(), 24000, clock=lambda: now[0])
    speaker.write(np.zeros(24000, dtype=np.float32))
    speaker.end_line()

    assert speaker.talking
    assert speaker.next_sound_at == pytest.approx(11.0, abs=0.02)
    assert pushed[0].shape[1] == 2
    now[0] = 11.1
    assert not speaker.talking

    speaker.write(np.zeros(24000, dtype=np.float32))
    speaker.silence()
    assert not speaker.talking
    assert pushed == []

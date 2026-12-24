import random

import pytest

from pet.emotions import EMOTIONS
from pet.mood import (
    ASLEEP_AFTER,
    BORED_AFTER,
    FEELINGS,
    JOY_HALF_LIFE,
    LONELY_AFTER,
    IdleLife,
    Mood,
)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


def make_mood(clock, hour=14):
    return Mood(clock=clock, hour=lambda: hour)


def test_every_feeling_shows_known_gestures():
    for _, gestures in FEELINGS.values():
        assert set(gestures) <= set(EMOTIONS)


def test_feelings_change_as_nobody_chats(clock):
    mood = make_mood(clock)
    assert mood.feeling() == "calm"
    clock.now += BORED_AFTER + 1
    assert mood.feeling() == "bored"
    clock.now += LONELY_AFTER
    assert mood.feeling() == "lonely"
    mood.note_chat()
    assert mood.feeling() == "calm"


def test_joy_builds_up_and_fades(clock):
    mood = make_mood(clock)
    for _ in range(4):
        mood.feel("happy")
    assert mood.feeling() == "happy"
    clock.now += JOY_HALF_LIFE * 2
    mood.note_chat()
    assert mood.feeling() == "calm"


def test_it_is_sleepy_at_night(clock):
    assert make_mood(clock, hour=23).feeling() == "sleepy"
    assert make_mood(clock, hour=6).feeling() == "sleepy"


class Pet:
    def __init__(self, clock, hour=14, speak_every=600, muted=False):
        self.clock = clock
        self.mood = make_mood(clock, hour)
        self.gestures, self.postures, self.spoken = [], [], []
        self.busy = False
        self.life = IdleLife(
            self.mood,
            express=self.gestures.append,
            set_posture=self.postures.append,
            speak=self.spoken.append,
            busy=lambda: self.busy,
            may_speak=lambda: not muted,
            speak_every=speak_every,
            clock=clock,
            rng=random.Random(1),
        )

    def live(self, seconds, seen=True):
        for _ in range(int(seconds)):
            self.clock.now += 1
            if seen:
                self.mood.note_presence()
            self.life.tick()


def test_it_stirs_and_shares_feelings_in_company(clock):
    pet = Pet(clock)
    pet.live(3600)

    assert len(pet.gestures) > 60
    assert 3 <= len(pet.spoken) <= 6
    assert set(pet.spoken) <= set(FEELINGS)


@pytest.mark.parametrize(
    "options", [{"hour": 23}, {"speak_every": 0}, {"muted": True}]
)
def test_it_stays_quiet_when_it_should(clock, options):
    pet = Pet(clock, **options)
    pet.live(3600)

    assert pet.spoken == []
    assert pet.gestures


def test_it_does_not_talk_to_an_empty_room(clock):
    pet = Pet(clock)
    pet.live(3600, seen=False)

    assert pet.spoken == []


def test_it_dozes_off_alone_and_wakes_for_company(clock):
    pet = Pet(clock)
    pet.live(ASLEEP_AFTER + 60, seen=False)
    assert pet.postures == ["asleep"]
    asleep_gestures = len(pet.gestures)
    pet.live(600, seen=False)
    assert len(pet.gestures) == asleep_gestures

    pet.live(2)
    assert pet.postures == ["asleep", "neutral"]
    assert pet.gestures[-1] == "surprised"


def test_it_does_nothing_while_the_robot_is_busy(clock):
    pet = Pet(clock)
    pet.busy = True
    pet.live(3600)

    assert not (pet.gestures or pet.spoken or pet.postures)

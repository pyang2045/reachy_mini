import numpy as np
import pytest

from pet.emotions import EMOTIONS, POSTURES
from pet.motion import _LIMIT, _LOWEST, _SPEED, RATE_HZ, MotionMixer, Reach, to_head, to_pose


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def mixer(clock):
    return MotionMixer(mini=None, clock=clock)


def run(mixer, clock, seconds):
    poses = []
    for _ in range(int(seconds * RATE_HZ)):
        clock.now += 1 / RATE_HZ
        poses.append(mixer.tick().copy())
    return np.array(poses)


def test_pose_survives_the_trip_through_a_head_matrix():
    p = np.array([0.01, -0.005, 0.012, 0.2, -0.3, 0.4, -0.1, 0.1, 0.5])

    assert np.allclose(to_pose(to_head(p), p[6:8], p[8]), p)


@pytest.mark.parametrize("name", EMOTIONS)
def test_every_emotion_moves_visibly_and_ends_at_rest(name):
    emotion = EMOTIONS[name]
    path = np.array([emotion.at(t) for t in np.linspace(0, emotion.duration, 200)])

    # Three degrees, or 5 mm, is about the least that reads as movement.
    assert np.abs(path[:, 3:]).max() > np.radians(3) or np.abs(path[:, :3]).max() > 5e-3
    assert not path[0].any() and not path[-1].any()


@pytest.mark.parametrize("name", EMOTIONS)
def test_motion_stays_within_limits_and_never_snaps(mixer, clock, name):
    # Interrupt a gesture halfway with its opposite while looking far aside.
    head = to_head(np.array([0, 0, 0, 0, 0.6, 1.5, 0, 0, 0]))
    mixer.look(head, 1.5)
    run(mixer, clock, 1)
    mixer.express("sad")
    first = run(mixer, clock, 0.7)
    mixer.express(name)
    path = np.vstack([first, run(mixer, clock, 4)])

    assert (path <= _LIMIT + 1e-9).all() and (path >= _LOWEST - 1e-9).all()
    assert (np.abs(np.diff(path, axis=0)) <= _SPEED / RATE_HZ + 1e-9).all()


def test_gaze_and_gesture_are_blended(mixer, clock):
    mixer.look(to_head(np.array([0, 0, 0, 0, 0, 0.3, 0, 0, 0])), 0.2)
    run(mixer, clock, 2)
    mixer.express("sad")
    path = run(mixer, clock, 1.5)

    assert path[-1][4] > np.radians(8)  # head down for sad
    assert path[-1][5] > 0.2  # still facing the person


def test_a_gesture_waits_for_its_line_to_be_heard(mixer, clock):
    run(mixer, clock, 2)
    mixer.express("sad", at=clock.now + 1.0)
    before = run(mixer, clock, 0.95)
    after = run(mixer, clock, 1.0)

    assert np.abs(before[:, 4]).max() < np.radians(3)
    assert after[:, 4].max() > np.radians(8)


def test_a_barge_in_drops_gestures_that_have_not_started(mixer, clock):
    mixer.express("sad", at=clock.now + 1.0)
    mixer.cancel_gestures()

    assert np.abs(run(mixer, clock, 3)[:, 4]).max() < np.radians(3)


def test_scheduled_gestures_play_in_order(mixer, clock):
    mixer.express("sad", at=clock.now + 0.1)
    mixer.express("proud", at=clock.now + 3.5)

    pitch = run(mixer, clock, 5.5)[:, 4]

    assert pitch[: int(3 * RATE_HZ)].max() > np.radians(8)
    assert pitch[int(3.5 * RATE_HZ) :].min() < np.radians(-6)


class NodMove:
    duration = 1.0

    def evaluate(self, t):
        return to_head(np.array([0, 0, 0, 0, 0.3, 0, 0, 0, 0])), [0.5, -0.5], 0.0


def test_a_recorded_move_plays_and_reports_its_end(mixer, clock):
    done = mixer.play(NodMove())
    path = run(mixer, clock, 0.6)
    assert not done.is_set()
    assert path[-1][4] == pytest.approx(0.3, abs=0.03)

    run(mixer, clock, 1.0)
    assert done.is_set()
    assert not mixer.playing_move


def test_a_broken_move_does_not_block_the_robot(mixer, clock):
    class Broken(NodMove):
        def evaluate(self, t):
            raise ValueError("corrupt recording")

    done = mixer.play(Broken())
    run(mixer, clock, 0.1)

    assert done.is_set()
    assert not mixer.playing_move


def test_postures_hold_until_changed(mixer, clock):
    mixer.set_posture("asleep")
    assert run(mixer, clock, 3)[-1][4] > np.radians(12)

    mixer.set_posture("neutral")
    settled = run(mixer, clock, 3)[-1]
    assert np.allclose(settled, POSTURES["neutral"], atol=np.radians(4))


def test_every_target_is_within_the_robots_reach(mixer, clock):
    # The first real run failed here: a recorded move, high up, plus speech sway.
    reach = Reach()
    rng = np.random.default_rng(0)

    class HighMove:
        duration = 4.0

        def evaluate(self, t):
            lift = np.array([0, 0, 0.024, 0, 0.35 * np.sin(4 * t), 0, 0, 0, 0])
            return to_head(lift), np.zeros(2), 0.0

    mixer.play(HighMove())
    sent = []
    for _ in range(40):
        mixer.set_sway(rng.uniform(-1, 1, 6) * [7e-3, 6e-3, 4e-3, 0.06, 0.12, 0.2])
        sent.extend(run(mixer, clock, 0.1))

    assert all(reach.allows(p) for p in sent)
    assert np.ptp([p[4] for p in sent]) > np.radians(10)


def test_poses_within_reach_are_left_alone():
    p = np.array([0, 0, 0.005, 0.1, 0.1, 0.2, 0.3, -0.3, 0.2])

    assert np.array_equal(Reach().limit(p), p)


def test_the_head_sways_with_the_voice(mixer, clock):
    before = run(mixer, clock, 0.2)[-1]
    mixer.set_sway([0, 0, 0, 0, 0, 0.1])

    assert run(mixer, clock, 0.4)[-1][5] - before[5] == pytest.approx(0.1, abs=0.01)

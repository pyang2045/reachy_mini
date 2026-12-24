import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from face_tracker import Aim, FaceSearch, FaceTracker, Face, Faces
from pet.emotions import pose
from pet.motion import to_head, to_pose


def test_it_waits_then_looks_up_and_around_then_gives_up():
    search = FaceSearch()
    search.begin(0.0)
    assert search.look(1.0) is None

    seen = [search.look(t) for t in np.arange(2.0, 9.0, 0.1)]
    pitches = {round(float(p[4]), 3) for p in seen}
    yaws = {round(float(p[5]), 3) for p in seen}
    assert min(pitches) < -0.3 and len(yaws) == 3

    assert not search.look(20.0).any()  # back to the front
    assert not search.active and search.look(21.0) is None


def test_a_voice_starts_a_search_but_not_constantly():
    search = FaceSearch()
    search.heard(0.0)
    assert search.look(0.1) is not None
    search.found(1.0)

    search.heard(5.0)
    assert not search.active
    search.heard(30.0)
    assert search.active


def test_finding_a_face_keeps_the_head_where_it_is():
    search = FaceSearch()
    search.begin(0.0, hold=False)
    search.found(2.0)

    assert search.look(2.1) is None


def test_the_head_settles_on_a_still_face_without_overshooting():
    # The head turns towards the aim while the sightings lag behind by 0.2 s,
    # so that each is wrong by as much as the head turned meanwhile.
    aim, head, past = Aim(), 0.0, [0.0] * 3
    face, path = np.radians(30), []
    for _ in range(60):
        in_picture = face - past[0]
        _, target = aim.update(0.0, head + in_picture)
        head += (target - head) * 0.33
        past = past[1:] + [head]
        path.append(head)

    assert max(path) < face * 1.25
    assert np.ptp(path[-20:]) < np.radians(1.5)
    assert abs(path[-1] - face) < np.radians(3)


def test_small_movements_of_a_face_are_ignored():
    aim = Aim()
    first = aim.update(0.1, 0.1)

    assert aim.update(0.11, 0.09) == first


def test_the_head_follows_a_face_high_above_it():
    looks = []
    robot = SimpleNamespace(
        look_at_image=lambda u, v, perform_movement: to_head(pose(pitch=-35, yaw=20))
    )
    mixer = SimpleNamespace(look=lambda head, body: looks.append((head, body)))
    tracker = FaceTracker(robot, mixer, threading.Event())
    tracker._follow(600, 10, 1280, 720)

    head, body = looks[0]
    assert np.degrees(to_pose(head)[4:6]) == pytest.approx([-35, 20])
    assert np.degrees(body) == pytest.approx(12)


def test_the_view_is_the_latest_picture():
    frames = iter(["direct"])
    robot = SimpleNamespace(media=SimpleNamespace(get_frame=lambda: next(frames)))
    tracker = FaceTracker(robot, None, threading.Event())
    assert tracker.view() == "direct"

    tracker._picture, tracker._last_frame = "tracked", time.monotonic()
    assert tracker.view() == "tracked"


@pytest.fixture
def faces(monkeypatch):
    monkeypatch.setattr("face_tracker.cv2.FaceDetectorYN", SimpleNamespace(create=lambda *a: None))
    return Faces()


def test_the_largest_clear_face_is_followed_first(faces):
    small, large, doubtful = Face(100, 100, 50), Face(600, 300, 90), Face(900, 300, 200)
    assert faces.choose([(small, 0.9), (large, 0.8), (doubtful, 0.5)]) == large


def test_it_stays_with_a_face_unless_somebody_is_clearly_closer(faces):
    faces._last = Face(600, 300, 90)
    same, other, closer = Face(620, 310, 85), Face(200, 300, 100), Face(200, 300, 150)
    assert faces.choose([(same, 0.45), (other, 0.9)]) == same
    assert faces.choose([(same, 0.45), (closer, 0.9)]) == closer
    assert faces.choose([(Face(100, 100, 85), 0.45)]) is None
    assert faces.choose([(same, 0.3)]) is None

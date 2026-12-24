import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from face_tracker import Aim, FaceSearch, FaceTracker, Views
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


def test_every_part_of_the_picture_is_searched_when_nobody_is_known():
    views = Views()
    covered = np.zeros((720, 1280), bool)
    for _ in Views.squares(1280, 720):
        left, top, side = views.next(1280, 720)
        assert left >= 0 and top >= 0 and left + side <= 1280 and top + side <= 720
        covered[top : top + side, left : left + side] = True
    assert covered.all()


def test_a_known_face_gets_a_closer_look_until_it_is_gone():
    views = Views()
    views.next(1280, 720)
    assert views.seen(1200, 100, 60)
    left, top, side = views.next(1280, 720)
    assert side < 300 and left <= 1200 <= left + side <= 1280 and top <= 100
    for _ in range(Views.MISSES):
        views.missed()
    assert views.next(1280, 720) in Views.squares(1280, 720)


def test_only_somebody_closer_takes_over():
    views = Views()
    views.next(1280, 720)
    views.seen(640, 360, 100)
    while views.next(1280, 720)[2] != 720:
        views.missed() if views._checking else views.seen(640, 360, 100)
    assert not views.seen(200, 360, 90)
    assert views.seen(200, 360, 200)

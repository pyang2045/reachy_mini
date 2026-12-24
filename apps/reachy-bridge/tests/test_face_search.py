import numpy as np

from face_tracker import FaceSearch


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

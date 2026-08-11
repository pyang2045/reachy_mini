import threading

from buddy.tracker import BUDDY_TUNING, BuddyGovernor


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_first_admit_succeeds():
    assert BuddyGovernor(clock=FakeClock()).admit(muted=False, robot_busy=False) is True


def test_muted_blocks():
    assert BuddyGovernor(clock=FakeClock()).admit(muted=True, robot_busy=False) is False


def test_robot_busy_blocks():
    assert BuddyGovernor(clock=FakeClock()).admit(muted=False, robot_busy=True) is False


def test_second_admit_blocked_by_pending_slot():
    g = BuddyGovernor(clock=FakeClock())
    g.admit(muted=False, robot_busy=False)

    assert g.admit(muted=False, robot_busy=False) is False


def test_cooldown_blocks_until_elapsed():
    clock = FakeClock()
    g = BuddyGovernor(clock=clock)
    g.admit(muted=False, robot_busy=False)
    g.release()

    assert g.admit(muted=False, robot_busy=False) is False

    clock.advance(BUDDY_TUNING["cooldown_seconds"] + 1)

    assert g.admit(muted=False, robot_busy=False) is True


def test_force_bypasses_cooldown():
    g = BuddyGovernor(clock=FakeClock())
    g.admit(muted=False, robot_busy=False)
    g.release()

    assert g.admit(muted=False, robot_busy=False, force=True) is True


def test_force_does_not_bypass_mute():
    assert BuddyGovernor(clock=FakeClock()).admit(
        muted=True, robot_busy=False, force=True
    ) is False


def test_force_does_not_bypass_robot_busy():
    assert BuddyGovernor(clock=FakeClock()).admit(
        muted=False, robot_busy=True, force=True
    ) is False


def test_force_does_not_bypass_pending_slot():
    g = BuddyGovernor(clock=FakeClock())
    g.admit(muted=False, robot_busy=False)

    assert g.admit(muted=False, robot_busy=False, force=True) is False


def test_single_session_is_not_ambiguous():
    g = BuddyGovernor(clock=FakeClock())
    g.note_session("s1")

    assert g.ambiguous() is False


def test_two_sessions_are_ambiguous():
    g = BuddyGovernor(clock=FakeClock())
    g.note_session("s1")
    g.note_session("s2")

    assert g.ambiguous() is True


def test_stale_session_drops_out_of_ambiguity():
    clock = FakeClock()
    g = BuddyGovernor(clock=clock)
    g.note_session("s1")
    clock.advance(BUDDY_TUNING["attribution_window_seconds"] + 1)
    g.note_session("s2")

    assert g.ambiguous() is False


def test_cooldown_is_global_across_sessions():
    """Three sessions must still yield one reaction, not three."""
    clock = FakeClock()
    g = BuddyGovernor(clock=clock)
    admitted = 0
    for session in ("s1", "s2", "s3"):
        g.note_session(session)
        if g.admit(muted=False, robot_busy=False):
            admitted += 1
            g.release()

    assert admitted == 1


def test_concurrent_admits_only_one_succeeds():
    """Verify that only one thread can claim the pending slot under contention."""
    g = BuddyGovernor()  # Use real time.monotonic for thread safety
    results = []
    barrier = threading.Barrier(20)

    def try_admit():
        barrier.wait()  # Synchronize all threads to call admit() simultaneously
        result = g.admit(muted=False, robot_busy=False)
        results.append(result)

    threads = [threading.Thread(target=try_admit) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # Exactly one thread should have been admitted
    assert results.count(True) == 1
    assert results.count(False) == 19

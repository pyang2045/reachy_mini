from buddy.tracker import SessionTracker


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def tracker(rand_value=1.0):
    return SessionTracker("s1", clock=FakeClock(), rand=lambda: rand_value)


def failure(tool="Bash", command="pytest"):
    return {
        "hook_event_name": "PostToolUseFailure",
        "tool_name": tool,
        "tool_input": {"command": command},
    }


def success(tool="Bash", command="pytest"):
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": tool,
        "tool_input": {"command": command},
    }


def test_two_failures_do_not_fire():
    t = tracker()
    assert t.observe(failure()) is None
    assert t.observe(failure()) is None


def test_third_consecutive_failure_fires():
    t = tracker()
    t.observe(failure())
    t.observe(failure())

    signal = t.observe(failure())

    assert signal is not None
    assert signal.reason == "fail_streak"
    assert signal.detail["count"] == 3


def test_success_resets_fail_streak():
    t = tracker()
    t.observe(failure())
    t.observe(failure())
    t.observe(success())

    assert t.observe(failure()) is None


def test_red_to_green_fires_after_two_failures():
    t = tracker()
    t.observe(failure(command="pytest tests/"))
    t.observe(failure(command="pytest tests/"))

    signal = t.observe(success(command="pytest tests/"))

    assert signal is not None
    assert signal.reason == "red_to_green"


def test_non_test_command_does_not_trigger_red_to_green():
    t = tracker()
    t.observe(failure(command="ls /nope"))
    t.observe(failure(command="ls /nope"))

    signal = t.observe(success(command="ls /nope"))

    assert signal is None


def test_fourth_edit_to_same_file_fires():
    t = tracker()
    edit = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "tool_input": {"file_path": "/a/b.py"},
    }
    for _ in range(3):
        assert t.observe(edit) is None

    signal = t.observe(edit)

    assert signal is not None
    assert signal.reason == "repeat_edit"
    assert signal.detail["file"] == "/a/b.py"


def test_edits_to_different_files_do_not_fire():
    t = tracker()
    for i in range(5):
        event = {
            "hook_event_name": "PostToolUse",
            "tool_name": "Edit",
            "tool_input": {"file_path": f"/a/{i}.py"},
        }
        assert t.observe(event) is None


def test_long_turn_fires_on_stop():
    clock = FakeClock()
    t = SessionTracker("s1", clock=clock, rand=lambda: 1.0)
    t.observe({"hook_event_name": "UserPromptSubmit"})
    clock.advance(200)

    signal = t.observe({"hook_event_name": "Stop"})

    assert signal is not None
    assert signal.reason == "long_turn"


def test_short_turn_does_not_fire_when_roll_fails():
    clock = FakeClock()
    t = SessionTracker("s1", clock=clock, rand=lambda: 1.0)
    t.observe({"hook_event_name": "UserPromptSubmit"})
    clock.advance(5)

    assert t.observe({"hook_event_name": "Stop"}) is None


def test_end_of_turn_fires_when_roll_succeeds():
    clock = FakeClock()
    t = SessionTracker("s1", clock=clock, rand=lambda: 0.0)
    t.observe({"hook_event_name": "UserPromptSubmit"})
    clock.advance(5)

    signal = t.observe({"hook_event_name": "Stop"})

    assert signal is not None
    assert signal.reason == "end_of_turn"


def test_idle_notification_fires():
    t = tracker()

    signal = t.observe({"hook_event_name": "Notification", "title": "idle_prompt"})

    assert signal is not None
    assert signal.reason == "idle_return"


def test_stop_resets_edit_counts():
    t = tracker()
    edit = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "tool_input": {"file_path": "/a/b.py"},
    }
    t.observe(edit)
    t.observe(edit)
    t.observe({"hook_event_name": "Stop"})

    for _ in range(3):
        assert t.observe(edit) is None
    assert t.observe(edit).reason == "repeat_edit"


def test_unknown_event_is_ignored():
    assert tracker().observe({"hook_event_name": "SomethingElse"}) is None


def test_malformed_event_does_not_raise():
    assert tracker().observe({}) is None


def test_red_to_green_fires_after_long_fail_streak():
    """Bug 2 regression: red_to_green should survive a 3+ streak."""
    t = tracker()
    t.observe(failure(command="pytest tests/"))
    t.observe(failure(command="pytest tests/"))

    signal = t.observe(failure(command="pytest tests/"))
    assert signal is not None
    assert signal.reason == "fail_streak"
    assert signal.detail["count"] == 3

    signal = t.observe(success(command="pytest tests/"))
    assert signal is not None
    assert signal.reason == "red_to_green"
    assert signal.detail["failures"] == 3


def test_unrelated_failures_do_not_fake_red_to_green():
    """Bug 1 regression: _red_cmd should not resurrect on unrelated failures."""
    t = tracker()
    t.observe(failure(command="pytest tests/"))
    t.observe(failure(command="pytest tests/"))
    t.observe(success(tool="Read"))

    t.observe(failure(command="git push"))
    t.observe(failure(command="git push"))

    signal = t.observe(success(command="pytest tests/"))
    assert signal is not None
    assert signal.reason == "red_to_green"

    signal = t.observe(success(command="git push"))
    assert signal is None


def test_single_failure_then_success_does_not_fire():
    """red_to_green needs >= 2 failures."""
    t = tracker()
    t.observe(failure(command="pytest tests/"))

    signal = t.observe(success(command="pytest tests/"))
    assert signal is None


def test_different_test_command_resets_red_tracking():
    """Switching to a different test command resets _red_cmd."""
    t = tracker()
    t.observe(failure(command="pytest tests/"))

    t.observe(failure(command="mypy src/"))
    t.observe(failure(command="mypy src/"))

    signal = t.observe(success(command="mypy src/"))
    assert signal is not None
    assert signal.reason == "red_to_green"
    assert signal.detail["failures"] == 2


def test_edits_between_failures_do_not_reset_the_streak():
    # fail, tweak, fail, tweak, fail is the struggle this signal exists for.
    t = tracker()
    edit = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "tool_input": {"file_path": "/x/a.py"},
    }
    t.observe(failure())
    t.observe(edit)
    t.observe(failure())
    t.observe(edit)

    assert t.observe(failure()).reason == "fail_streak"

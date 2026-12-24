"""Tells the person that Claude Code is waiting for them.

Claude Code's hooks report here. The words are fixed: nothing that Claude Code
wrote or asked is read aloud, since others in the room can hear it.
"""

import logging
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Optional

from . import person

logger = logging.getLogger(__name__)

SETTLE = 1.0  # two hooks may report the same thing
QUESTION_SETTLE = 6.0  # reported as it appears: whoever is there may answer first
CHAT_GAP = 1.5  # in a chat, wait until nobody has talked for this long
STALE_AFTER = 10 * 60.0  # nobody needs to hear it this late
REPEAT_AFTER = 30.0  # the same thing again within this time is not news

LINES = {
    "permission": "{who}在等你同意一件事，去看一下喔！",
    "question": "{who}有問題想問你，去看一下喔！",
    "plan": "{who}的計畫寫好了，等你看一下喔！",
    "done": "{who}做完了，在等你的下一步喔！",
    "input": "{who}在等你回覆，去看一下喔！",
}
_SEVERAL = "有{count}個 Claude Code 都在等你，去看一下喔！"

_NOTIFICATIONS = {
    "permission_prompt": "permission",
    "idle_prompt": "done",
    "elicitation_dialog": "input",
    "elicitation_url_dialog": "input",
    "agent_needs_input": "input",
}
# What the older emotion hook calls them. It reads a field that Claude Code may
# leave empty, and then cannot tell which kind it is.
_OLDER_HOOK = {
    "permission_prompt": "permission",
    "idle_prompt": "done",
    "notification_other": "input",
}
_TOOLS = {"AskUserQuestion": "question", "ExitPlanMode": "plan"}
# The person dealt with it, or Claude Code went on by itself.
_MOVED_ON = {
    "UserPromptSubmit",
    "PostToolUse",
    "PostToolUseFailure",
    "Stop",
    "SessionEnd",
}
# A folder name that sounds like something when read aloud.
_SPEAKABLE = re.compile(r"[A-Za-z][A-Za-z _-]{1,23}|[\u4e00-\u9fff]{2,12}")


@dataclass
class _Notice:
    kind: str
    project: str
    since: float
    due: float
    tries: int = 0


class Notices:
    """What Claude Code is waiting for, until the person has been told."""

    def __init__(
        self,
        tell: Callable[[str, str], "Optional[Future[bool]]"],
        busy: Callable[[], bool],
        chatting: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Wire up the pet.

        `tell` gets the words, and the same words without the project's name.
        Its future says whether they were heard to the end.
        """
        self._tell = tell
        self._busy = busy
        self._chatting = chatting
        self._clock = clock
        self._lock = threading.Lock()
        self._waiting: dict[str, _Notice] = {}
        self._told: dict[str, tuple[str, float]] = {}
        self._quiet_since: Optional[float] = None

    def observe(self, event: dict[str, Any]) -> Optional[str]:
        """Take in a hook's report; None if it is not about waiting."""
        name = event.get("hook_event_name")
        session = str(event.get("session_id", ""))
        if name in _MOVED_ON:
            # A subagent finishing something says nothing about the person.
            if not event.get("agent_id"):
                with self._lock:
                    self._waiting.pop(session, None)
                    if name == "UserPromptSubmit":
                        self._told.pop(session, None)
            return None
        kind, settle = None, SETTLE
        if name == "Notification":
            kind = _NOTIFICATIONS.get(str(event.get("notification_type", "")))
        elif name == "PreToolUse":
            kind, settle = _TOOLS.get(str(event.get("tool_name", ""))), QUESTION_SETTLE
        if kind is None:
            return None
        folder = os.path.basename(str(event.get("cwd", "")).rstrip("/"))
        return self._add(session, kind, folder, settle)

    def observe_older_hook(self, event: Optional[str]) -> Optional[str]:
        """Take in a report from the older hook, which names no session."""
        if event == "user_prompt":
            with self._lock:
                self._waiting.pop("", None)
            return None
        kind = _OLDER_HOOK.get(event or "")
        return self._add("", kind, "", SETTLE) if kind else None

    def _add(self, session: str, kind: str, folder: str, settle: float) -> str:
        now = self._clock()
        project = ""
        if _SPEAKABLE.fullmatch(folder):
            project = re.sub(r"[ _-]+", " ", folder).strip()
        with self._lock:
            self._forget_old(now)
            told_kind = self._told.get(session, ("", 0.0))[0]
            # A question may also be reported as a permission, a little later.
            same = told_kind == kind or kind == "permission"
            if told_kind and same:
                return "known"
            if session:
                # The older hook may have reported the same thing, less exactly.
                self._waiting.pop("", None)
            elif self._waiting or self._told:
                return "known"
            waiting = self._waiting.get(session)
            if waiting and kind == "permission":
                return "known"
            self._waiting[session] = _Notice(kind, project, now, now + settle)
        return "noticed"

    def _forget_old(self, now: float) -> None:
        self._told = {s: t for s, t in self._told.items() if now - t[1] < REPEAT_AFTER}

    def tick(self) -> None:
        """Tell the person, if there is something to tell and a good moment."""
        now = self._clock()
        if self._busy():
            self._quiet_since = None
            return
        if self._quiet_since is None:
            self._quiet_since = now
        chatting = self._chatting()
        if chatting and now - self._quiet_since < CHAT_GAP:
            return
        with self._lock:
            for session, notice in list(self._waiting.items()):
                if now - notice.since > STALE_AFTER:
                    del self._waiting[session]
            ready = {s: n for s, n in self._waiting.items() if n.due <= now}
            for session, notice in ready.items():
                del self._waiting[session]
                self._told[session] = (notice.kind, now)
        if not ready:
            return
        words, plain = _words(list(ready.values()), chatting)
        logger.info(
            "Claude Code is waiting: %s", ", ".join(n.kind for n in ready.values())
        )
        heard = self._tell(words, plain)
        if heard is not None:
            heard.add_done_callback(lambda f: self._after(f, ready))

    def _after(self, heard: "Future[bool]", notices: dict[str, _Notice]) -> None:
        """Say it once more if the person talked over it."""
        if not heard.cancelled() and (heard.exception() or heard.result()):
            return
        with self._lock:
            for session, notice in notices.items():
                # Unless Claude Code has moved on, or reported something newer.
                if notice.tries == 0 and session in self._told:
                    notice.tries = 1
                    self._waiting.setdefault(session, notice)


def _words(notices: list[_Notice], chatting: bool) -> tuple[str, str]:
    """Word it, with and without the project's name."""
    opening = ("對了" if chatting else "") + person.names()[0]
    if opening:
        opening += "，"
    if len(notices) > 1:
        words = opening + _SEVERAL.format(count=len(notices))
        return words, words
    line, project = LINES[notices[0].kind], notices[0].project
    plain = opening + line.format(who=" Claude Code ").strip()
    who = f" {project} 的 Claude Code " if project else " Claude Code "
    return opening + line.format(who=who).strip(), plain

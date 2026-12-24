"""Apple's on-device language model, as another brain for the pet.

macOS runs the model, so there is nothing to download, and nothing leaves the
Mac: Private Cloud Compute is never used. Apple's Python package, apple-fm-sdk,
is imported only when this brain is chosen, because installing it needs Xcode.
"""

import asyncio
import logging
import queue
import re
import threading
import time
from collections.abc import Iterator
from typing import Any, Optional

from .script import language_of

logger = logging.getLogger(__name__)

# The model holds 8192 tokens. A character is at most about one token, in
# Chinese, so this leaves room for the reply.
MAX_CONVERSATION_CHARS = 6500
# macOS rests the model after a few seconds without use, and waking it takes
# about 1.5 s.
RESTS_AFTER = 3.0
PATIENCE = 20.0  # give up on a reply that brings nothing for this long

# Added to the pet's instructions: things this model gets wrong without them.
RULES = """

最重要的規則：
- 你在跟對方面對面說話，用「你」稱呼他。先回應對方剛說的那句話。對方問問題，就直接說出答案，不要把問題重複一遍或丟回去。
- 標籤要配合這一句的內容：對方難過、受傷、生氣或很累，用 [sad] 或 [love] 安慰；好消息用 [excited]、[happy] 或 [proud]；被稱讚用 [shy] 或 [happy]；被批評用 [sad] 或 [annoyed]；收到禮物用 [excited]；意外的事用 [surprised]；好奇用 [curious]。
- 記得對方前面說過的事，被問到就說出來。只說跟對方的話有關的事，不要編自己看到什麼。
- 對方說中文，整個回覆就全部用中文；說英文就全部用英文。
- 每句話都要有標點符號。
- 要查或要看的時候只寫標記，寫完就停，不要先猜答案。產品、價格和新聞用 [search: ]，只有天氣才用 [weather: ]。例如問 "What is the newest MacBook?" 就寫 [search: newest MacBook]。
- 對方只是稱讚你的聲音時，不要寫 [volume: ]。

回答的樣子（不要照抄）：
問：為什麼海是鹹的？ 答：[curious] 因為河水把石頭裡的鹽帶進海裡，越積越多喔！
問：我跟我媽吵架了。 答：[sad] 啊，吵架一定很不好受。[love] 想說的話，我陪你聊聊。"""

# This model repeats the sample replies word for word, whatever it is told.
_SAMPLES = re.compile(r"(例如：)?(\n  對方說[^\n]*)+")

_DECLINED = {
    "chinese": "[confused] 這個我不太會回答耶，我們聊點別的好嗎？",
    "english": "[confused] I'm not sure how to answer that. Can we talk about something else?",
}


class Unavailable(RuntimeError):
    """Apple's model was chosen but cannot be used."""

    def __init__(self, problem: str) -> None:
        """Keep the problem, in words the person can act on."""
        super().__init__(problem)
        self.problems = [problem]


_REASONS = {
    "APPLE_INTELLIGENCE_NOT_ENABLED": "Turn on Apple Intelligence in System Settings > Apple Intelligence & Siri.",
    "DEVICE_NOT_ELIGIBLE": "This Mac does not support it.",
    "MODEL_NOT_READY": "macOS is still downloading or preparing it. Try again later.",
}


def _sdk() -> Any:
    try:
        import apple_fm_sdk
    except ImportError as e:
        raise Unavailable(
            "Apple's model needs a package that is missing: pip install "
            f"apple-fm-sdk==0.2.3 (needs macOS 26 or later, and Xcode). {e}"
        ) from e
    return apple_fm_sdk


def check() -> None:
    """Raise Unavailable unless Apple's model is ready on this Mac."""
    available, reason = _sdk().SystemLanguageModel().is_available()
    if not available:
        name = getattr(reason, "name", str(reason))
        why = _REASONS.get(name, f"macOS gives no reason ({name}).")
        raise Unavailable(f"Apple's on-device model is not available. {why}")


def _instructions(system: str) -> str:
    return _SAMPLES.sub("", system) + RULES


class Brain:
    """Streams replies from Apple's model, and holds the conversation.

    A reply is always read to its end, on a thread of its own, even if the pet
    was interrupted: the package can crash if a reply is dropped half-way. A
    conversation takes one request at a time, so its next reply waits for that.
    """

    def __init__(self) -> None:
        """Connect to the model, or raise Unavailable."""
        check()
        self._fm = _sdk()
        self._model = self._fm.SystemLanguageModel()
        self._session: Optional[Any] = None
        self._turn = threading.Lock()  # held while the conversation is replying
        self._chars = 0
        self._used = float("-inf")
        self._instructions = "Reply briefly."
        logger.info("Pet: chatting with Apple's on-device model")

    def wake(self) -> None:
        """Have the model ready by the time the person has finished talking.

        Returns at once.
        """
        if time.monotonic() - self._used < RESTS_AFTER:
            return
        self._used = time.monotonic()

        async def nudge() -> None:
            session = self._fm.LanguageModelSession(self._instructions, self._model)
            options = self._fm.GenerationOptions(maximum_response_tokens=1)
            async for _ in session.stream_response("Hi", options=options):
                pass

        def run() -> None:
            try:
                asyncio.run(nudge())
            except Exception as e:
                # The reply itself will say if something is wrong.
                logger.debug("Pet: could not wake Apple's model: %s", type(e).__name__)

        threading.Thread(target=run, name="pet-apple-wake", daemon=True).start()

    def forget(self) -> None:
        """Start the next reply as a new conversation."""
        self._session = None

    def reply(self, system: str, text: str, max_tokens: int) -> Iterator[str]:
        """Stream the next reply in the conversation."""
        if self._session is None or self._chars > MAX_CONVERSATION_CHARS:
            self._start(system)
        session = self._session
        said = ""
        try:
            for piece in self._stream(session, text, max_tokens, self._turn):
                said += piece
                yield piece
        except self._fm.ExceededContextWindowSizeError:
            self.forget()
            if said:
                return
            self._start(system)
            yield from self._stream(self._session, text, max_tokens, self._turn)
        except (self._fm.GuardrailViolationError, self._fm.RefusalError) as e:
            # Whatever it objected to is still in the conversation.
            self.forget()
            logger.info("Pet: Apple's model declined to answer (%s)", type(e).__name__)
            if not said:
                yield _DECLINED[language_of(text.rpartition("）")[2])]
        except BaseException:
            # Interrupted, which is fine, or broken: then begin afresh.
            if not said:
                self.forget()
            raise
        finally:
            self._chars += len(text) + len(said)

    def stream(self, system: str, prompt: str, max_tokens: int) -> Iterator[str]:
        """Stream the answer to a single prompt, outside the conversation."""
        session = self._fm.LanguageModelSession(_instructions(system), self._model)
        try:
            yield from self._stream(session, prompt, max_tokens, threading.Lock())
        except (self._fm.GuardrailViolationError, self._fm.RefusalError) as e:
            logger.info("Pet: Apple's model declined to answer (%s)", type(e).__name__)
            english = "Reply only in English" in prompt
            yield _DECLINED["english" if english else "chinese"]

    def _start(self, system: str) -> None:
        instructions = _instructions(system)
        self._session = self._fm.LanguageModelSession(instructions, self._model)
        self._instructions = instructions  # the model may keep these ready
        self._turn = threading.Lock()
        self._chars = len(instructions)

    def _stream(
        self, session: Any, text: str, max_tokens: int, turn: threading.Lock
    ) -> Iterator[str]:
        pieces: queue.Queue[Any] = queue.Queue()
        options = self._fm.GenerationOptions(
            temperature=0.6, maximum_response_tokens=max_tokens
        )

        async def read() -> None:
            seen = ""
            async for snapshot in session.stream_response(text, options=options):
                # Each one holds the whole reply so far.
                if snapshot.startswith(seen) and len(snapshot) > len(seen):
                    pieces.put(snapshot[len(seen) :])
                    seen = snapshot

        def run() -> None:
            try:
                with turn:
                    asyncio.run(read())
                pieces.put(None)
            except BaseException as e:
                pieces.put(e)
            finally:
                self._used = time.monotonic()

        threading.Thread(target=run, name="pet-apple", daemon=True).start()
        while True:
            try:
                piece = pieces.get(timeout=PATIENCE)
            except queue.Empty:
                raise TimeoutError("Apple's model stopped answering") from None
            if piece is None:
                return
            if isinstance(piece, BaseException):
                raise piece
            yield piece

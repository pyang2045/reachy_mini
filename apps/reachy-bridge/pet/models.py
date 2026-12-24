"""The pet's ears, brain and voice: models running on this Mac.

Nothing here sends anything off the machine; the only network use is
downloading the models once. (`lookup` is what goes online, when asked to.) MLX work must stay on one thread, so every method
is called from the voice service's model thread.
"""

import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import apple, sight
from .emotions import DEFAULT_EMOTION, EMOTIONS
from .script import language_of
from .turns import SAMPLE_RATE, Audio

logger = logging.getLogger(__name__)

ASR_MODEL = os.environ.get("REACHY_PET_ASR", "mlx-community/Qwen3-ASR-0.6B-8bit")
# Which language model the pet chats with: "qwen", or "apple" for the one in macOS.
BRAIN = os.environ.get("REACHY_PET_BRAIN", "qwen").strip().lower() or "qwen"
LLM_MODEL = os.environ.get("REACHY_PET_LLM", "mlx-community/Qwen3.5-4B-MLX-4bit")
TTS_MODEL = os.environ.get(
    "REACHY_PET_TTS", "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit"
)
TURN_MODEL = "mlx-community/smart-turn-v3"
# Vivian is a bright young woman; Serena is softer.
VOICE = os.environ.get("REACHY_PET_VOICE", "Vivian")

VOICE_RATE = 24000
# Seconds of speech per chunk: shorter starts sooner but costs more overhead.
CHUNK_SECONDS = 0.24
MAX_REPLY_TOKENS = 160
MAX_CONVERSATION_TOKENS = 6000
VOICE_STYLE = "年輕活潑的少女聲線，自然的日常聊天語氣"


# Words the listening model otherwise takes for others that sound alike.
HOTWORDS = ("寫程式", "程式", "bug", "Claude Code", "Reachy")


def fetch(repo: str) -> Path:
    """Return the model's local folder, downloading what is missing.

    The models are public, so no login is sent: an expired one on this machine
    would make even public downloads fail.
    """
    from huggingface_hub import snapshot_download

    if (local := Path(repo).expanduser()).is_dir():
        return local
    logger.info("Pet: loading %s", repo)
    return Path(snapshot_download(repo, token=False))


def check_brain() -> None:
    """Raise apple.Unavailable unless the chosen language model can be used."""
    if BRAIN not in ("qwen", "apple"):
        raise apple.Unavailable(f"REACHY_PET_BRAIN is {BRAIN!r}: use qwen or apple.")
    if BRAIN == "apple":
        apple.check()


class LocalModels:
    """Loads the models and holds the running conversation."""

    def __init__(self) -> None:
        """Load everything, downloading what is missing."""
        from mlx_audio.stt import load as load_stt
        from mlx_audio.tts.utils import load_model as load_tts
        from mlx_audio.vad import load as load_vad
        from mlx_lm import load as load_llm

        check_brain()
        self._apple = apple.Brain() if BRAIN == "apple" else None
        self._turn = load_vad(fetch(TURN_MODEL))
        self._asr = load_stt(fetch(ASR_MODEL))
        if self._apple is None or sight.ENABLED:
            # Apple's model misjudges pictures, so Qwen keeps doing the looking.
            self._llm, self._tokenizer = load_llm(str(fetch(LLM_MODEL)))[:2]
        self._eyes: Optional[sight.Eyes] = None
        if sight.ENABLED:
            try:
                self._eyes = sight.Eyes(fetch(LLM_MODEL), self._llm)
            except Exception as e:
                # Another language model may have no eyes. The pet can still chat.
                logger.warning("The pet cannot see: %s: %s", type(e).__name__, e)
        self._tts = load_tts(fetch(TTS_MODEL))

        self._cache: Optional[list[Any]] = None
        self._cached_tokens = 0
        self._ended = True  # whether the last reply closed its own turn
        self.warm_up()

    def warm_up(self) -> None:
        """Run each model once, so the first real reply is not the slow one."""
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        self.finished(silence)
        self.transcribe(silence)
        self.complete("Reply briefly.", "Hi", max_tokens=4)
        if self._apple and self._eyes:
            # Otherwise chatting has already warmed up the half they share.
            blank = np.zeros((432, 768, 3), dtype=np.uint8)
            for _ in self._eyes.look("Reply briefly.", "Hi", blank, 4):
                pass
        for _ in self.speak("你好！", DEFAULT_EMOTION):
            pass

    def finished(self, audio: Audio) -> bool:
        """Judge whether the speaker has finished their sentence."""
        # The model looks at the last eight seconds.
        recent = audio[-8 * SAMPLE_RATE :]
        return bool(self._turn.predict_endpoint(recent, SAMPLE_RATE).prediction)

    def transcribe(self, audio: Audio) -> str:
        """Return what was said, in Chinese, English or a mix."""
        return str(
            self._asr.generate(audio, max_tokens=256, hotwords=list(HOTWORDS)).text
        ).strip()

    def _tokens(self, messages: list[dict[str, str]]) -> list[int]:
        rendered = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        return list(self._tokenizer.encode(rendered, add_special_tokens=False))

    def _stream(
        self, tokens: list[int], max_tokens: int, cache: Optional[list[Any]] = None
    ) -> Iterator[Any]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        return iter(
            stream_generate(
                self._llm,
                self._tokenizer,
                tokens,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=0.6, top_p=0.8),
                prompt_cache=cache,
            )
        )

    def complete(self, system: str, prompt: str, max_tokens: int = 200) -> str:
        """Answer a single prompt, outside the conversation."""
        return "".join(self.stream(system, prompt, max_tokens)).strip()

    def stream(
        self, system: str, prompt: str, max_tokens: int = MAX_REPLY_TOKENS
    ) -> Iterator[str]:
        """Stream the answer to a single prompt, outside the conversation."""
        if self._apple:
            yield from self._apple.stream(system, prompt, max_tokens)
            return
        tokens = self._tokens(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ]
        )
        for response in self._stream(tokens, max_tokens):
            yield response.text

    @property
    def can_see(self) -> bool:
        """Whether it can answer about pictures."""
        return self._eyes is not None

    def look(self, system: str, prompt: str, picture: sight.Picture) -> Iterator[str]:
        """Stream the answer to a prompt about a picture, outside the conversation."""
        if self._eyes is None:
            raise RuntimeError("the language model cannot see")
        yield from self._eyes.look(system, prompt, picture, MAX_REPLY_TOKENS)

    def wake(self) -> None:
        """Get ready to reply, as someone started talking. Safe on any thread."""
        if self._apple:
            self._apple.wake()

    def forget(self) -> None:
        """Start the next reply as a new conversation."""
        self._cache = None
        if self._apple:
            self._apple.forget()

    def reply(self, system: str, text: str) -> Iterator[str]:
        """Stream the next reply in the conversation.

        The conversation stays in the model's cache, so each turn only
        processes its new words. `system` is used when a conversation starts.
        Closing the iterator early is safe: the cache then holds what had been
        generated so far.
        """
        if self._apple:
            yield from self._apple.reply(system, text, MAX_REPLY_TOKENS)
            return

        from mlx_lm.models.cache import make_prompt_cache

        user = {"role": "user", "content": text}
        if self._cache is None or self._cached_tokens > MAX_CONVERSATION_TOKENS:
            self._cache = make_prompt_cache(self._llm)
            self._cached_tokens = 0
            tokens = self._tokens([{"role": "system", "content": system}, user])
        else:
            # Continue after the previous reply, closing its turn if it was cut.
            closing = "\n" if self._ended else f"{self._tokenizer.eos_token}\n"
            tokens = list(self._tokenizer.encode(closing, add_special_tokens=False))
            tokens += self._tokens([user])

        self._cached_tokens += len(tokens)
        self._ended = False
        for response in self._stream(tokens, MAX_REPLY_TOKENS, self._cache):
            self._cached_tokens += 1
            self._ended = response.finish_reason == "stop"
            yield response.text

    def speak(self, text: str, emotion: str) -> Iterator[Audio]:
        """Stream speech for one line, as 24 kHz mono audio."""
        style = EMOTIONS.get(emotion, EMOTIONS[DEFAULT_EMOTION]).style
        for result in self._tts.generate_custom_voice(
            text=text,
            speaker=VOICE,
            language=language_of(text),
            instruct=f"{VOICE_STYLE}，{style}",
            stream=True,
            streaming_interval=CHUNK_SECONDS,
        ):
            chunk = np.asarray(result.audio, dtype=np.float32).reshape(-1)
            if chunk.size:
                yield chunk

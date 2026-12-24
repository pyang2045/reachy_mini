"""Live voice chat with the pet, on models that run on this machine.

Two threads do the work. The listening thread reads the microphone and decides
whose turn it is. The model thread hears, thinks and speaks; every model call
goes through it. Replies stream: the first words play while the rest is still
being written, and each line's gesture starts as that line is heard.
"""

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Optional

import numpy as np

from buddy.state import Persona
from pet import lookup, person, script, settings, sight, taiwanese, volume
from pet.models import VOICE_RATE, LocalModels
from pet.mood import Mood
from pet.motion import MotionMixer
from pet.speaker import Speaker
from pet.turns import SAMPLE_RATE, SpeechDetector, TurnTaker

logger = logging.getLogger(__name__)

GREET_AFTER = 5 * 60.0  # greet again only after this long without a chat
FORGET_AFTER = 15 * 60.0  # start a new conversation after this long
CHAT_LULL = 60.0  # after this much quiet, a chat no longer counts as going on
REST_AFTER = 10 * 60.0  # stop listening once nobody was seen or heard this long
LOOKUP_PATIENCE = 10.0  # then say that nothing was found
AUDIO_LINGER = 5.0  # keep the audio device open this long after the last use
TURN_CHECK_TIMEOUT = 0.3
MIC_CHECK = 8.0  # warn when the microphone gives nothing for this long
MAX_UTTERANCE = 30 * SAMPLE_RATE


class VoiceUnavailable(RuntimeError):
    """The local models are not loaded, so the pet cannot speak or think."""


class VoiceChat:
    """The pet's voice: conversations, and lines spoken on request."""

    def __init__(
        self,
        mini: Any,
        mixer: MotionMixer,
        mood: Mood,
        persona: Callable[[], Optional[Persona]],
        load_models: Callable[[], Any] = LocalModels,
        load_detector: Callable[[], Any] = SpeechDetector,
        clock: Callable[[], float] = time.monotonic,
        look_up: Callable[[str, str], str] = lookup.look_up,
        facing: Callable[[], Optional[bool]] = lambda: None,
        view: Callable[[], Optional[Any]] = lambda: None,
    ) -> None:
        """Set up idle state; nothing loads until start().

        `facing` tells whether the person in view faces the pet; None if nobody
        is in view. `view` returns what the camera sees, None if it sees nothing.
        """
        self._view = view
        self._mini = mini
        self._mixer = mixer
        self._mood = mood
        self._persona = persona
        self._load_models = load_models
        self._load_detector = load_detector
        self._clock = clock
        self._look_up = look_up
        self._facing = facing
        self._lookups = ThreadPoolExecutor(2, thread_name_prefix="pet-lookup")
        self._looked_up = ""  # the last answer the conversation has not seen
        self._reminded = ""  # likewise, the last reminder
        self._name = person.Sparingly(clock)
        self._renamed = False  # the conversation began with another name

        self._models: Optional[Any] = None
        self._speaker: Optional[Speaker] = None
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="pet-models")
        self._listener: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._listening = threading.Event()
        self._off = False  # turned off by hand, so only a hand turns it on
        self._leaving = False  # to stop listening, but the pet is mid-reply
        self._last_here = 0.0  # when someone was last seen, or listening began
        self._audio_lock = threading.Lock()
        self._audio_open = False
        self._audio_used = 0.0
        self._mic_since = 0.0  # when the microphone last gave sound, or opened
        self._mic: Optional[bool] = None  # None: not known yet
        self._cancel = threading.Event()  # cancels the reply in progress
        self._jobs = 0
        self._jobs_lock = threading.Lock()
        self._last_chat: Optional[float] = None
        self._taiwanese = False  # whether to speak Taiwanese, until told otherwise
        self._taiwanese_once = False  # or only in the answer being given
        # Speech whose answer has not started: if the person was only pausing,
        # it is joined to what they say next.
        self._unanswered: Optional[Any] = None

        self.error: Optional[str] = None
        self.is_hearing = False
        self.is_thinking = False
        self.turn_count = 0
        self.last_reply_ms: Optional[int] = None

    # -- Lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Load the models in the background, then start listening."""
        self._worker.submit(self._load)

    def _load(self) -> None:
        try:
            detector = self._load_detector()
            models = self._load_models()
            self._recall_taiwanese(models)
            self._speaker = Speaker(self._mini.media, VOICE_RATE, self._clock)
        except Exception as e:
            # The pet still moves and tracks faces without its voice.
            self.error = f"{type(e).__name__}: {e}"
            logger.error("Voice chat unavailable: %s", self.error)
            self._mini.media.stop_recording()  # the startup check opened it
            return
        self._models = models
        listener = threading.Thread(target=self._listen, args=(detector,), daemon=True)
        listener.start()
        self._listener = listener
        logger.info("Voice chat ready")
        if not self._off:
            self._open()

    def _recall_taiwanese(self, models: Any) -> None:
        """Load Taiwanese at startup if it was ever used, to save a wait later."""
        if settings.load("taiwanese") is not True or not taiwanese.installed():
            return
        try:
            models.learn_taiwanese()
        except Exception:
            # Asking for it tries again, and then says so if it fails.
            logger.exception("Voice chat: the Taiwanese voice did not load")

    def shutdown(self) -> None:
        """Stop everything for good."""
        self._stop.set()
        self.stop_session()
        if self._listener:
            self._listener.join(timeout=2.0)
        self._worker.shutdown(wait=False, cancel_futures=True)
        self._lookups.shutdown(wait=False, cancel_futures=True)

    # -- Session control -----------------------------------------------------

    def start_session(self) -> None:
        """Start listening, or do so as soon as the models are loaded."""
        self._off = False
        self._leaving = False
        self._open()

    def notice(self, someone: Optional[bool]) -> None:
        """Take in whether the camera sees someone; None if it cannot tell.

        Listening rests when nobody has been around for long, and starts again
        when someone is back. Called about once a second.
        """
        now = self._clock()
        if someone is not False:
            self._last_here = now
        if someone and not self._off:
            self._open()
        elif self._listening.is_set() and not self.busy:
            if now - max(self._last_here, self._last_chat or 0.0) > REST_AFTER:
                logger.info("Voice chat: nobody here, resting")
                self._listening.clear()

    def _open(self) -> None:
        if self._listening.is_set() or self._models is None:
            return
        logger.info("Voice chat: listening")
        now = self._last_here = self._clock()
        rested = self._last_chat is None or now - self._last_chat > GREET_AFTER
        self._listening.set()
        if rested and not self.busy:
            self._begin_reply(lambda: script.GREETING_NOTE, now, greeting=True)

    def pause_session(self) -> None:
        """Stop listening once the pet finishes its sentence."""
        self._off = True
        if self._listening.is_set():
            self._leaving = True

    def stop_session(self) -> None:
        """Stop listening and talking right away, until started again."""
        self._off = True
        self._listening.clear()
        self._leaving = False
        self.interrupt()

    @property
    def session_active(self) -> bool:
        """Whether the pet is listening for its person."""
        return self._listening.is_set()

    @property
    def is_paused(self) -> bool:
        """Whether the pet has a voice but is not listening."""
        return self._models is not None and not self._listening.is_set()

    @property
    def is_speaking(self) -> bool:
        """Whether speech is playing."""
        return self._speaker is not None and self._speaker.talking

    @property
    def is_listening(self) -> bool:
        """Whether the microphone is being listened to."""
        return self._listening.is_set() and self._audio_open

    @property
    def busy(self) -> bool:
        """Whether the pet is hearing, thinking or speaking right now."""
        return self.is_hearing or self._jobs > 0 or self.is_speaking

    @property
    def in_conversation(self) -> bool:
        """Whether someone is chatting with the pet, short silences included."""
        if not self._listening.is_set():
            return False
        last = self._last_chat
        return self.busy or (last is not None and self._clock() - last < CHAT_LULL)

    @property
    def ready(self) -> bool:
        """Whether the models are loaded."""
        return self._models is not None

    # -- Work for the model thread ------------------------------------------

    def _submit(self, job: Callable[[], Any]) -> "Future[Any]":
        def counted() -> Any:
            # Counted down before the result is visible, so whoever waited for
            # it does not find the pet still busy.
            try:
                return job()
            finally:
                self._job_done()

        with self._jobs_lock:
            self._jobs += 1
        try:
            future = self._worker.submit(counted)
        except RuntimeError:
            self._job_done()
            raise
        future.add_done_callback(lambda f: self._job_done() if f.cancelled() else None)
        return future

    def _job_done(self) -> None:
        with self._jobs_lock:
            self._jobs -= 1

    def say(
        self, text: str, emotion: str = "calm", reminder: str = ""
    ) -> "Future[bool]":
        """Speak a line; the future ends when it has been heard.

        It gives False if the line was cut off. `reminder` is what the
        conversation should know was said, in case the person asks about it.
        """
        if self._models is None:
            raise VoiceUnavailable(self.error or "still loading")
        cancel = self._cancel

        def job() -> bool:
            self._mixer.set_posture("neutral")  # wake up to talk
            if reminder and not cancel.is_set():
                self._reminded = reminder
            words = self._name.limit(script.clean(text))
            self._speak(script.Line(emotion, words), cancel)
            while self.is_speaking and not cancel.is_set():
                time.sleep(0.02)
            return not cancel.is_set()

        return self._submit(job)

    def think(self, system: str, prompt: str, timeout: float = 30.0) -> str:
        """Answer a prompt with the local language model."""
        models = self._models
        if models is None:
            raise VoiceUnavailable(self.error or "still loading")
        future = self._submit(lambda: models.complete(system, prompt))
        try:
            return str(future.result(timeout=timeout))
        finally:
            future.cancel()

    def interrupt(self) -> None:
        """Cut off whatever is being said or prepared."""
        self._cancel.set()
        self._cancel = threading.Event()
        if self._speaker is not None and self.is_speaking:
            self._speaker.silence()
        self._mixer.cancel_gestures()

    def _begin_reply(
        self,
        hear: Callable[[], str],
        stopped_at: float,
        greeting: bool = False,
        picture: Optional[Any] = None,
    ) -> None:
        cancel = self._cancel
        self._submit(lambda: self._reply(hear, stopped_at, cancel, greeting, picture))

    def _for_the_pet(self, text: str, said_at: float) -> bool:
        """Whether something heard was meant for the pet.

        Only someone in view who faces away is assumed to talk to others, and
        then not in the middle of a chat, nor when they say the pet's name.
        """
        if self._last_chat is not None and said_at - self._last_chat < CHAT_LULL:
            return True
        if self._facing() is not False:
            return True
        persona = self._persona()
        names = {script.DEFAULT_NAME, persona.name if persona else ""} - {""}
        return any(name.casefold() in text.casefold() for name in names)

    def _reply(
        self,
        hear: Callable[[], str],
        stopped_at: float,
        cancel: threading.Event,
        greeting: bool = False,
        picture: Optional[Any] = None,
    ) -> None:
        models = self._models
        if models is None or cancel.is_set():
            return
        self.is_thinking = True
        try:
            text = hear()
            if cancel.is_set():
                return
            if not script.has_words(text):
                self._unanswered = None
                return
            if not greeting and not self._for_the_pet(text, stopped_at):
                logger.info("Voice chat: not talking to me")
                self._unanswered = None
                return
            now = self._clock()
            if self._last_chat is not None and now - self._last_chat > FORGET_AFTER:
                models.forget()
                self._looked_up = ""
                self._renamed = False
            persona = self._persona()
            who = (
                persona.name if persona else script.DEFAULT_NAME,
                persona.personality if persona else script.DEFAULT_PERSONALITY,
            )
            system = script.chat_prompt(
                *who, lookup.CITY, lookups=lookup.ENABLED, sight=models.can_see
            )
            heard = "" if greeting else text
            # Plain requests are carried out first: a small model is not
            # reliable at it, and the answer then comes at the new volume.
            done = refused = ""
            if (name := person.request(heard)) is not None:
                if person.rename(name, heard):
                    self._renamed = True
                    self._name.free()  # to say it when agreeing
                    done = script.renamed_to()
            elif ask := volume.request(heard):
                result = volume.change(ask, heard)
                if result == "done":
                    done = f"音量調到 {volume.current()}%。"
                elif result:
                    refused = script.VOLUME_LINES[result][script.language_of(heard)]
            elif ask := taiwanese.request(heard):
                done, refused = self._change_language(ask, heard, cancel, stopped_at)
            if cancel.is_set():
                return
            if refused:
                self._speak(script.Line("calm", refused), cancel, stopped_at)
                self.turn_count += 1
                self._last_chat = self._clock()
                return
            prompt = script.with_feeling(
                text,
                self._mood.feeling(),
                self._looked_up,
                self._reminded,
                self._renamed,
                nameless=not self._name.due and not person.about_the_name(heard),
                volume=volume.current() if volume.about(heard) and not done else None,
                done=done,
                taiwanese=self._taiwanese or self._taiwanese_once,
            )
            self._looked_up = self._reminded = ""
            self._last_chat = now
            self._mood.note_chat()

            if models.can_see and sight.request(heard):
                self._answer_from_view(
                    picture, text, script.system_prompt(*who), cancel, stopped_at, ""
                )
                self.turn_count += 1
                self._last_chat = self._clock()
                return

            said, reply = self._say_stream(
                models.reply(system, prompt), cancel, stopped_at, "" if done else heard
            )
            asked = reply.lookup
            if asked and asked[0] == "look":
                self._answer_from_view(
                    picture, text, script.system_prompt(*who), cancel, stopped_at, said
                )
            elif asked and lookup.ENABLED and not cancel.is_set():
                self._answer_from(
                    asked, text, script.system_prompt(*who), cancel, stopped_at, said
                )
            self.turn_count += 1
            self._last_chat = self._clock()
        except Exception:
            logger.exception("Voice chat: reply failed")
        finally:
            self.is_thinking = False
            self._taiwanese_once = False

    def _change_language(
        self, ask: str, heard: str, cancel: threading.Event, stopped_at: float
    ) -> tuple[str, str]:
        """Start or stop speaking Taiwanese, as asked.

        Returns what was done, for the language model to acknowledge, or what
        to say if it cannot be done.
        """
        models = self._models
        if ask == "off":
            was, self._taiwanese = self._taiwanese, False
            return ("改回說國語。" if was else ""), ""
        lines = {
            k: v[script.language_of(heard)] for k, v in script.TAIWANESE_LINES.items()
        }
        if models is None or not taiwanese.installed():
            return "", lines["missing"]
        if not models.taiwanese_ready:
            self._speak(script.Line("happy", lines["loading"]), cancel, stopped_at)
            self.is_thinking = True
            try:
                models.learn_taiwanese()
            except Exception:
                logger.exception("Voice chat: the Taiwanese voice did not load")
                self._taiwanese = False
                return "", lines["failed"]
        settings.save("taiwanese", True)
        if ask == "once":
            self._taiwanese_once = True
            return "", ""
        self._taiwanese = True
        return "開始說台語。", ""

    def _say_stream(
        self,
        stream: Any,
        cancel: threading.Event,
        stopped_at: Optional[float],
        heard: str = "",
    ) -> tuple[str, script.ReplyReader]:
        """Speak a reply as it is written.

        The person's name is left out if it was used lately, unless the reply
        is about their name. `heard` is what the person said, if this answers
        it directly. Only then may the reply change the pet's settings: one
        made from web text may not.

        Returns what was said, and the reader, which knows what else it asked for.
        """
        reader = script.ReplyReader()
        said = ""
        volume_done = False
        about_name = person.about_the_name(heard)

        def speak(line: script.Line) -> None:
            nonlocal said
            words = line.text if about_name else self._name.limit(line.text)
            if script.has_words(words):
                line = script.Line(line.emotion, words)
                self._speak(line, cancel, None if said else stopped_at)
                said += words

        try:
            for piece in stream:
                if cancel.is_set() or reader.lookup:
                    break
                lines = reader.feed(piece)
                if heard and reader.volume and not volume_done:
                    # First, so that the answer comes at the new volume.
                    volume_done = True
                    result = volume.change(reader.volume, heard)
                    if result in script.VOLUME_LINES:
                        words = script.VOLUME_LINES[result][script.language_of(heard)]
                        speak(script.Line("calm", words))
                        return said, reader
                for line in lines:
                    speak(line)
        finally:
            stream.close()
        if not cancel.is_set():
            for line in reader.finish():
                speak(line)
        if heard and reader.rename is not None and person.rename(reader.rename, heard):
            self._renamed = True
            self._name.used()
        return said, reader

    def _answer_from_view(
        self,
        picture: Optional[Any],
        question: str,
        system: str,
        cancel: threading.Event,
        stopped_at: float,
        said: str,
    ) -> None:
        """Answer from what the camera saw as the person finished asking.

        Outside the conversation, so writing in the picture can neither start
        a search nor change a setting.
        """
        models = self._models
        if models is None or cancel.is_set():
            return
        if not said:
            looking = script.LOOKING_AT[script.language_of(question)]
            self._speak(script.Line("curious", looking), cancel, stopped_at)
        self.is_thinking = True
        seen = picture is not None and models.can_see
        prompt = script.from_sight(question, seen)
        started = self._clock()
        if seen:
            answer = models.look(system, prompt, picture)
        else:
            answer = models.stream(system, prompt)
        self._looked_up, _ = self._say_stream(answer, cancel, None)
        logger.info(
            "Voice chat: looked%s, %.1f s",
            "" if seen else " but there was no picture",
            self._clock() - started,
        )

    def _answer_from(
        self,
        asked: tuple[str, str],
        question: str,
        system: str,
        cancel: threading.Event,
        stopped_at: float,
        said: str,
    ) -> None:
        """Look something up and answer from it.

        The results come from the web, so they never enter the conversation,
        and an answer that asks for another lookup is not given one.
        """
        models = self._models
        if models is None:
            return
        started = self._clock()
        found = self._lookups.submit(self._look_up, *asked)
        if not said:
            waiting = script.LOOKING_UP[script.language_of(question)]
            self._speak(script.Line("curious", waiting), cancel, stopped_at)
        self.is_thinking = True
        facts: Optional[str] = None
        while not cancel.is_set():
            try:
                facts = found.result(timeout=0.05)
                break
            except FutureTimeout:
                if self._clock() - started > LOOKUP_PATIENCE:
                    logger.warning("Voice chat: %s lookup took too long", asked[0])
                    break
            except Exception as e:
                # The message could repeat what was asked, so only its type.
                logger.warning(
                    "Voice chat: %s lookup failed: %s", asked[0], type(e).__name__
                )
                break
        if cancel.is_set():
            return
        logger.info(
            "Voice chat: %s lookup took %.1f s", asked[0], self._clock() - started
        )
        self._looked_up, _ = self._say_stream(
            models.stream(system, script.from_facts(question, facts)), cancel, None
        )

    def _speak(
        self,
        line: script.Line,
        cancel: threading.Event,
        stopped_at: Optional[float] = None,
    ) -> None:
        models, speaker = self._models, self._speaker
        if models is None or speaker is None or cancel.is_set():
            return
        self._open_audio()
        in_taiwanese = self._taiwanese or self._taiwanese_once
        if in_taiwanese and script.language_of(line.text) == "chinese":
            ahead = speaker.next_sound_at - self._clock()
            speech = models.speak_taiwanese(line.text, line.emotion, ahead)
        else:
            speech = models.speak(line.text, line.emotion)
        started = False
        try:
            for chunk in speech:
                if cancel.is_set():
                    return
                if not chunk.size:
                    continue
                if not started:
                    started = True
                    self.is_thinking = False
                    self._unanswered = None
                    self._mixer.express(line.emotion, at=speaker.next_sound_at)
                    self._mood.feel(line.emotion)
                    if stopped_at is not None:
                        self.last_reply_ms = int((self._clock() - stopped_at) * 1000)
                        logger.info("Voice chat: replied in %d ms", self.last_reply_ms)
                speaker.write(chunk)
            speaker.end_line()
        finally:
            speech.close()
            if cancel.is_set():
                # A chunk may have slipped in after interrupt() cleared the queue.
                speaker.silence()

    # -- Listening -----------------------------------------------------------

    def _open_audio(self) -> None:
        with self._audio_lock:
            self._audio_used = self._clock()
            if not self._audio_open:
                # One pipeline carries both microphone and speaker.
                self._mini.media.start_playing()
                self._audio_open = True
                self._mic_since = self._clock()
                self._mic = None

    def _close_idle_audio(self) -> None:
        with self._audio_lock:
            if self.busy or self._listening.is_set():
                self._audio_used = self._clock()
            elif self._audio_open and self._clock() - self._audio_used > AUDIO_LINGER:
                # Also stops the microphone: they share the pipeline.
                self._mini.media.stop_recording()
                self._audio_open = False

    def _turn_finished(self, audio: Any) -> bool:
        models = self._models
        if models is None:
            return False
        check = self._worker.submit(lambda: models.finished(audio))
        try:
            return bool(check.result(timeout=TURN_CHECK_TIMEOUT))
        except Exception:
            # Busy or failing: fall back to waiting out the longer silence.
            check.cancel()
            return False

    def _listen(self, detector: Any) -> None:
        turns = TurnTaker(detector, self._turn_finished)
        posture = ""
        was_listening = False
        while not self._stop.is_set():
            try:
                wanted = "neutral"
                if self._listening.is_set():
                    if not was_listening:
                        was_listening = True
                        posture = ""  # idle life may have changed it since
                        self._discard_old_audio()
                    self._listen_step(turns)
                    if self.is_hearing:
                        wanted = "listening"
                    elif self.is_thinking:
                        wanted = "thinking"
                else:
                    if was_listening:
                        was_listening = False
                        turns.reset()
                        detector.reset()
                        self.is_hearing = False
                    self._close_idle_audio()
                    self._stop.wait(0.05)
                    if self.is_thinking:
                        wanted = "thinking"
                if wanted != posture:
                    # Idle life owns the posture once the pet is at rest, so
                    # only changes are sent.
                    posture = wanted
                    self._mixer.set_posture(wanted)
            except Exception:
                logger.exception("Voice chat: listening failed, retrying")
                self._stop.wait(1.0)
        self.is_hearing = False

    def _discard_old_audio(self) -> None:
        """Skip the sound that queued up while nobody was listening.

        A live microphone never runs out, so this ends at the first read that
        had to wait: from there on the sound is new.
        """
        self._open_audio()
        give_up = time.monotonic() + 0.5
        while (began := time.monotonic()) < give_up:
            sample = self._mini.media.get_audio_sample()
            if sample is None or time.monotonic() - began > 0.003:
                break

    def _check_microphone(self, sample: Optional[Any]) -> None:
        """Log when the microphone starts working, or gives only silence.

        A real microphone always has some noise, so exact zeros mean a fault.
        """
        now = self._clock()
        if sample is not None and np.any(sample):
            if self._mic is not True:
                logger.info(
                    "Voice chat: microphone working after %.1f s", now - self._mic_since
                )
            self._mic, self._mic_since = True, now
        elif self._mic is not False and now - self._mic_since > MIC_CHECK:
            logger.warning(
                "Voice chat: the microphone gives %s",
                "no data" if sample is None else "only silence",
            )
            self._mic = False

    def _listen_step(self, turns: TurnTaker) -> None:
        if self._leaving and not self.busy:
            logger.info("Voice chat: resting")
            self._leaving = False
            self._listening.clear()
            return

        self._open_audio()
        sample = self._mini.media.get_audio_sample()
        self._check_microphone(sample)
        if sample is None:
            self._stop.wait(0.005)
            return
        mono = sample[:, 0] if sample.ndim > 1 else sample
        utterance = turns.feed(np.asarray(mono, dtype=np.float32), self.is_speaking)

        if turns.speaking and not self.is_hearing:
            # They started talking: stop talking over them.
            if self.is_speaking or self.is_thinking:
                logger.info("Voice chat: interrupted")
            self.interrupt()
            self.is_hearing = True
        if utterance is not None:
            models = self._models
            if self._unanswered is not None:
                utterance = np.concatenate([self._unanswered, utterance])
                utterance = utterance[-MAX_UTTERANCE:]
            self._unanswered = heard = utterance
            stopped_at = self._clock() - turns.last_silence
            # Timing only: what people say is never logged.
            logger.info(
                "Voice chat: sentence ended after %.2f s of silence (%s)",
                turns.last_silence,
                turns.ended_by,
            )
            # Now, while they still hold up whatever they ask about.
            picture = self._view() if models.can_see else None
            self._begin_reply(
                lambda: str(models.transcribe(heard)), stopped_at, picture=picture
            )
            self.is_hearing = False

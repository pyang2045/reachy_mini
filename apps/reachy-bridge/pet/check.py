"""Download the pet's models, time a conversation, and save voice samples.

Run once before using the pet:

    python -m pet.check --samples ~/Desktop/pet-voices

It does not touch the robot.
"""

import argparse
import logging
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

from . import lookup, person, script, sight, volume
from . import models as pet_models
from .turns import SAMPLE_RATE, Audio

VOICES = ("Vivian", "Serena")
SAMPLES = (
    ("happy", "你回來啦！我今天等你等好久喔。"),
    ("sad", "你要走了喔？那我會想你的。"),
    ("curious", "這個 bug 看起來好奇怪，要不要一起看看？"),
    ("excited", "Yay, all the tests are passing! You did it!"),
)
QUESTIONS = (
    "你好，你今天過得怎麼樣？",
    "我寫程式寫得好累喔，怎麼辦？",
    "Can you tell me something fun about robots?",
)


# What each question should make the pet look up, if anything.
LOOKUPS = (
    ("你好，你今天過得怎麼樣？", None),
    ("明天台北會下雨嗎？", "weather"),
    ("今天天氣怎麼樣？", "weather"),
    ("我寫程式寫得好累喔。", None),
    ("幫我查一下最近有什麼新聞。", "search"),
    ("為什麼天空是藍色的？", None),
    ("現在幾點了？", None),
    ("Is it cold in London today?", "weather"),
    ("講一個故事給我聽。", None),
    ("昨天的棒球比賽誰贏了？", "search"),
    ("What is the latest iPhone?", "search"),
    ("台積電現在股價多少？", "search"),
    ("台北車站附近有什麼好吃的拉麵？", "search"),
    ("Python 出現 ModuleNotFoundError 要怎麼解決？", "search"),
    ("你喜歡吃什麼？", None),
    ("我有點難過。", None),
)


# What each request should make the pet call its person, if it changes.
NAMES = (
    ("以後叫我老闆。", "老闆"),
    ("你可以叫我小美嗎？", "小美"),
    ("From now on, call me Captain.", "Captain"),
    ("不要再叫我主人了。", ""),
    ("明天早上七點叫我起床。", None),
    ("我老闆今天又叫我加班。", None),
    ("你好，你今天過得怎麼樣？", None),
)


# What each request should do to the volume, if anything.
VOLUMES = (
    ("小聲一點。", "-"),
    ("你太大聲了。", "-"),
    ("大聲一點，我聽不到。", "+"),
    ("音量調到百分之五十。", "50"),
    ("調到最大聲。", "100"),
    ("Can you speak a bit louder?", "+"),
    ("Turn your volume down to thirty percent.", "30"),
    ("請你靜音。", "0"),
    ("隔壁鄰居好吵喔。", None),
    ("你的聲音好好聽。", None),
)

# Whether each question should make the pet look.
SIGHTS = (
    ("你看到什麼？", True),
    ("我手上拿的是什麼？", True),
    ("你覺得我今天穿得怎麼樣？", True),
    ("What am I holding?", True),
    ("幫我唸一下這上面寫什麼。", True),
    ("你今天過得怎麼樣？", False),
    ("我看到一部很好看的電影。", False),
    ("明天台北會下雨嗎？", False),
)


def _test_picture() -> sight.Picture:
    """Draw a red circle, a blue square and a word, as the camera would see them."""
    import cv2

    picture = np.full((720, 1280, 3), 235, dtype=np.uint8)
    cv2.circle(picture, (300, 360), 150, (30, 30, 220), -1)
    cv2.rectangle(picture, (900, 220), (1160, 480), (200, 80, 20), -1)
    cv2.putText(picture, "HELLO", (480, 660), 0, 4, (20, 20, 20), 12)
    return picture


def check_sight(models: pet_models.LocalModels) -> None:
    """Check when the pet looks, and what it makes of a drawn picture."""
    if not models.can_see:
        print("The pet cannot see. The reason is in the log above.")
        return
    who = (script.DEFAULT_NAME, script.DEFAULT_PERSONALITY)
    right = 0
    for question, wanted in SIGHTS:
        models.forget()
        reader = script.ReplyReader()
        for piece in models.reply(
            script.chat_prompt(*who, sight=True), script.with_feeling(question, "calm")
        ):
            reader.feed(piece)
        chose = ("look", "asked plainly") if sight.request(question) else reader.lookup
        right += (chose is not None and chose[0] == "look") == wanted
        print(f"  {question}  look: {wanted}  chose: {chose}")
    print(f"\n  Right about looking: {right} of {len(SIGHTS)}\n")

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    for name, picture, question in (
        ("shapes", _test_picture(), "你看到什麼？"),
        ("shapes", _test_picture(), "What does it say?"),
        ("shapes", _test_picture(), "這裡有貓嗎？"),
        ("darkness", blank, "我手上拿的是什麼？"),
    ):
        start = time.perf_counter()
        first = 0.0
        answer = ""
        for piece in models.look(
            script.system_prompt(*who), script.from_sight(question, True), picture
        ):
            first = first or time.perf_counter() - start
            answer += piece
        took = time.perf_counter() - start
        print(f"  {name}: {question}\n    -> {answer}  ({first:.2f} s, {took:.2f} s)")
    import mlx.core as mx

    print(f"\n  Memory: {mx.get_active_memory() / 1e9:.2f} GB, "
          f"peak {mx.get_peak_memory() / 1e9:.2f} GB")  # fmt: skip


# Which emotions fit an answer to each of these.
MOODS = (
    ("我養的魚死掉了。", {"sad", "love", "shy", "surprised"}),
    ("我跟同事吵架了。", {"sad", "love", "surprised", "confused", "curious"}),
    ("我升職了！", {"excited", "happy", "proud", "surprised", "love"}),
    ("你好可愛喔。", {"shy", "happy", "love", "proud", "excited"}),
    ("我帶了一個禮物給你。", {"excited", "happy", "curious", "surprised", "love"}),
    ("我的手機掉進水裡了！", {"surprised", "sad", "confused", "love"}),
    ("你剛剛唱歌好難聽。", {"sad", "annoyed", "shy", "confused", "surprised"}),
    ("I passed my driving test!", {"excited", "happy", "proud", "surprised", "love"}),
    ("講一個笑話給我聽。", {"happy", "excited", "curious", "proud"}),
    ("你睡得好嗎？", set(script.EMOTIONS)),
)


def check_moods(models: pet_models.LocalModels) -> None:
    """Check that the pet's emotions fit what it hears, in three long chats."""
    right = calm = lines_said = 0
    for i, (said, fitting) in enumerate(MOODS * 3):
        if i % len(MOODS) == 0:
            models.forget()
        reader = script.ReplyReader()
        lines = []
        for piece in models.reply(
            script.chat_prompt(
                script.DEFAULT_NAME, script.DEFAULT_PERSONALITY, sight=models.can_see
            ),
            script.with_feeling(said, "calm", nameless=True),
        ):
            lines += reader.feed(piece)
        lines += reader.finish()
        tags = [line.emotion for line in lines]
        right += bool(fitting & set(tags))
        calm += tags.count("calm")
        lines_said += len(tags)
        print(f"  {said}\n    -> " + " ".join(f"[{x.emotion}] {x.text}" for x in lines))
    print(f"\n  Fitting: {right} of {3 * len(MOODS)}. Calm: {calm} of {lines_said} lines")


CHAT = (
    script.GREETING_NOTE,
    "你今天在做什麼？",
    "我寫程式寫得好累喔。",
    "你覺得我該休息嗎？",
    "講一個笑話給我聽。",
    "哈哈，好好笑。",
    "Can you say something nice in English?",
    "How are you feeling today?",
    "謝謝你陪我聊天。",
    "晚安，我要去睡了。",
)


def _done(name: str | None) -> str:
    if name is None:
        return ""
    return f"以後叫對方「{name}」。" if name else "以後不叫對方任何稱呼。"


def check_names(models: pet_models.LocalModels) -> None:
    """Ask for new names, and for things that only sound like it. Saves nothing."""
    right = 0
    for said, wanted in NAMES:
        models.forget()
        reader = script.ReplyReader()
        lines = []
        for piece in models.reply(
            script.chat_prompt(script.DEFAULT_NAME, script.DEFAULT_PERSONALITY),
            script.with_feeling(said, "calm", done=_done(person.request(said))),
        ):
            lines += reader.feed(piece)
        lines += reader.finish()
        chose = person.request(said)
        if chose is None:
            chose = reader.rename
        if chose is not None and not person.asked_for(chose, said):
            chose = None
        right += chose == wanted or (bool(wanted) and wanted in (chose or ""))
        print(f"\n  Asked:  {said}\n  Wanted: {wanted!r}  Chose: {chose!r}")
        print("  Said:   " + " ".join(line.text for line in lines))
    print(f"\n  Right about names: {right} of {len(NAMES)}")

    print(f"\n  The robot's speaker is at {volume.current()}%. It is left as it is.")
    right = 0
    for said, wanted in VOLUMES:
        models.forget()
        ask = volume.request(said)
        ask = {"+": "75", "-": "45"}.get(ask or "", ask)
        reader = script.ReplyReader()
        lines = []
        for piece in models.reply(
            script.chat_prompt(script.DEFAULT_NAME, script.DEFAULT_PERSONALITY),
            script.with_feeling(
                said, "calm", volume=60, done=f"音量調到 {ask}%。" if ask else ""
            ),
        ):
            lines += reader.feed(piece)
        lines += reader.finish()
        chose = volume.request(said)
        if chose is None and volume.about(said):
            chose = reader.volume
        right += chose == wanted
        print(f"\n  Asked:  {said}\n  Wanted: {wanted!r}  Chose: {chose!r}")
        print("  Said:   " + " ".join(line.text for line in lines))
    print(f"\n  Right about the volume: {right} of {len(VOLUMES)}")

    # A longer chat, as the pet holds it: the name may come up only once.
    models.forget()
    name = person.Sparingly(time.monotonic)
    written = spoken = 0
    print("\n  A chat of several turns:")
    for said in CHAT:
        reader = script.ReplyReader()
        lines = []
        prompt = script.with_feeling(said, "calm", nameless=not name.due)
        system = script.chat_prompt(script.DEFAULT_NAME, script.DEFAULT_PERSONALITY)
        for piece in models.reply(system, prompt):
            lines += reader.feed(piece)
        before = [line.text for line in lines + reader.finish()]
        after = [name.limit(text) for text in before]
        written += sum(_named(text) for text in before)
        spoken += sum(_named(text) for text in after)
        print(f"    {said}\n      -> {' '.join(after)}")
        if after != before:
            print(f"      (was: {' '.join(before)})")
    print(f"\n  Lines with the name: {written} written, {spoken} spoken")


def _named(text: str) -> bool:
    return any(n and n.casefold() in text.casefold() for n in person.names())


def check_lookups(models: pet_models.LocalModels) -> None:
    """Ask questions with and without a need to go online, and answer them."""
    who = (script.DEFAULT_NAME, script.DEFAULT_PERSONALITY)
    right = 0
    for question, wanted in LOOKUPS:
        reader = script.ReplyReader()
        said = []
        start = time.perf_counter()
        for piece in models.reply(
            script.chat_prompt(*who), script.with_feeling(question, "calm")
        ):
            said += reader.feed(piece)
            if reader.lookup:
                break
        said += reader.finish()
        kind = reader.lookup[0] if reader.lookup else None
        right += kind == wanted
        print(f"\n  Asked:  {question}\n  Wanted: {wanted}  Chose: {reader.lookup}")
        if reader.lookup:
            decided = time.perf_counter()
            facts = None
            try:
                facts = lookup.look_up(*reader.lookup)
            except Exception as e:
                print(f"  Lookup failed: {type(e).__name__}: {e}")
            found = time.perf_counter()
            answer = "".join(
                models.stream(
                    script.system_prompt(*who), script.from_facts(question, facts)
                )
            )
            print(
                f"  Decided in {decided - start:.1f} s, found in "
                f"{found - decided:.1f} s, answered in "
                f"{time.perf_counter() - found:.1f} s"
            )
            print(f"  Facts:  {(facts or 'none')[:300]!r}\n  Answer: {answer}")
        else:
            print("  Said:   " + " ".join(line.text for line in said))
    print(f"\n  Right about looking up: {right} of {len(LOOKUPS)}")


class _LiveRobot:
    """A robot whose open microphone delivers sound in real time."""

    CHUNK = SAMPLE_RATE // 100

    def __init__(self) -> None:
        self.media = self.audio = self
        self._say = np.zeros(0, dtype=np.float32)
        self._next = time.monotonic()
        self._noise = np.random.default_rng(0)

    def talk(self, audio: Audio) -> None:
        self._say = audio

    @property
    def talking(self) -> bool:
        return len(self._say) > 0

    def get_audio_sample(self) -> Audio:
        # A slow reader gets the backlog at once, as from the real microphone.
        self._next += self.CHUNK / SAMPLE_RATE
        time.sleep(max(0.0, self._next - time.monotonic()))
        said, self._say = self._say[: self.CHUNK], self._say[self.CHUNK :]
        chunk = self._noise.normal(0, 1e-4, self.CHUNK).astype(np.float32)
        chunk[: len(said)] += said
        return np.stack([chunk, chunk], axis=1)

    def get_output_audio_samplerate(self) -> int:
        return SAMPLE_RATE

    def get_output_channels(self) -> int:
        return 2

    def start_playing(self) -> None:
        pass

    def stop_recording(self) -> None:
        pass

    def clear_player(self) -> None:
        pass

    def push_audio_sample(self, samples: Audio) -> None:
        pass


def check_conversation() -> bool:
    """Hold a real conversation in real time, with only the robot made up."""
    from voice_chat import VoiceChat

    from .mood import Mood
    from .motion import MotionMixer

    def wait(done: Callable[[], bool], seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return done()

    robot = _LiveRobot()
    chat = VoiceChat(robot, MotionMixer(robot), Mood(), lambda: None)
    chat.start()
    if not wait(lambda: chat.ready or chat.error is not None, 120) or chat.error:
        print(f"No voice: {chat.error}")
        return False

    answered = wait(lambda: chat.turn_count == 1 and not chat.busy, 20)
    print(f"  Greeting by itself: {'yes' if answered else 'NO'}")
    for i, question in enumerate(QUESTIONS):
        voice = chat._submit(partial(_voice, chat._models, question, "calm")).result()
        before = chat.turn_count
        if i == 1:
            chat.notice(False)  # the camera has lost the face
        elif i == 2:
            # Long enough alone to rest and close the microphone, then found.
            chat._last_here = chat._last_chat = time.monotonic() - 3600
            chat.notice(False)
            rested = wait(lambda: not chat._audio_open, 10)
            chat.notice(True)
            back = wait(lambda: chat.is_listening, 5)
            answered = answered and rested and back
            wait(lambda: chat._mic is True and not chat.busy, 20)
            print(f"  Rested: {rested}, listening again once seen: {back}")
            before = chat.turn_count
        robot.talk(scipy.signal.resample_poly(voice, 2, 3).astype(np.float32))
        wait(lambda: not robot.talking, 15)
        heard = wait(lambda: chat.turn_count > before and not chat.busy, 25)
        answered = answered and heard
        result = f"answered after {chat.last_reply_ms} ms" if heard else "NO ANSWER"
        print(f"  {question}  {result}")
    chat.shutdown()
    print("Conversation works" if answered else "Conversation FAILED")
    return answered


def _voice(models: pet_models.LocalModels, text: str, emotion: str) -> Audio:
    return np.concatenate(list(models.speak(text, emotion)))


def main() -> None:
    """Run the check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, help="folder for voice samples")
    parser.add_argument(
        "--lookups", action="store_true", help="only check weather and web search"
    )
    parser.add_argument(
        "--conversation", action="store_true", help="only hold a live conversation"
    )
    parser.add_argument(
        "--names", action="store_true", help="only check asking for another name or volume"
    )
    parser.add_argument(
        "--sight", action="store_true", help="only check seeing, without the camera"
    )
    parser.add_argument(
        "--moods", action="store_true", help="only check that emotions fit"
    )
    args = parser.parse_args()
    if args.conversation:
        logging.basicConfig(level="INFO", format="%(asctime)s %(message)s")
        sys.exit(0 if check_conversation() else 1)

    began = time.perf_counter()
    models = pet_models.LocalModels()
    print(f"Chatting with {pet_models.BRAIN}")
    print(f"Models ready in {time.perf_counter() - began:.1f} s")

    if args.lookups:
        check_lookups(models)
        return
    if args.sight:
        check_sight(models)
        return
    if args.moods:
        check_moods(models)
        return
    if args.names:
        check_names(models)
        return

    if args.samples:
        args.samples.mkdir(parents=True, exist_ok=True)
        chosen = pet_models.VOICE
        for voice in VOICES:
            pet_models.VOICE = voice
            for i, (emotion, text) in enumerate(SAMPLES, 1):
                path = args.samples / f"{voice.lower()}-{i}-{emotion}.wav"
                sf.write(path, _voice(models, text, emotion), pet_models.VOICE_RATE)
        pet_models.VOICE = chosen
        print(f"Voice samples saved in {args.samples}")

    print("\nTimes are from the end of your sentence to the first sound, without")
    print("the 0.22 s pause that tells the pet you have stopped.")
    noise = np.random.default_rng(0).normal(0, 0.01, 2 * SAMPLE_RATE)
    print(f"\n  Heard in plain noise: {models.transcribe(noise.astype(np.float32))!r}")

    system = script.chat_prompt(script.DEFAULT_NAME, script.DEFAULT_PERSONALITY)
    for question in QUESTIONS:
        spoken = _voice(models, question, "calm")
        heard = scipy.signal.resample_poly(spoken, 2, 3).astype(np.float32)
        assert len(heard) / SAMPLE_RATE < 30

        start = time.perf_counter()
        over = models.finished(heard)
        turn = time.perf_counter()
        text = models.transcribe(heard)
        listened = time.perf_counter()

        reader = script.ReplyReader()
        reply: list[script.Line] = []
        first_words = first_sound = 0.0
        voiced = 0.0
        speaking = 0.0

        def speak(line: script.Line) -> None:
            nonlocal first_words, first_sound, voiced, speaking
            reply.append(line)
            now = time.perf_counter()
            first_words = first_words or now
            for chunk in models.speak(line.text, line.emotion):
                first_sound = first_sound or time.perf_counter()
                voiced += len(chunk) / pet_models.VOICE_RATE
            speaking += time.perf_counter() - now

        for piece in models.reply(system, script.with_feeling(text, "calm")):
            for line in reader.feed(piece):
                speak(line)
        for line in reader.finish():
            speak(line)

        print(f"\n  Asked:  {question}\n  Heard:  {text}  (sentence over: {over})")
        print("  Said:   " + " ".join(f"[{x.emotion}] {x.text}" for x in reply))
        if not first_sound:
            print("  No speech came back.")
            continue
        print(
            f"  First sound after {(first_sound - start) * 1000:.0f} ms: "
            f"turn {(turn - start) * 1000:.0f}, "
            f"listen {(listened - turn) * 1000:.0f}, "
            f"think {(first_words - listened) * 1000:.0f}, "
            f"speak {(first_sound - first_words) * 1000:.0f}"
        )
        print(f"  Speech is made {voiced / speaking:.1f}x faster than it plays")


if __name__ == "__main__":
    main()

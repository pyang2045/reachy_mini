"""Download the pet's models, time a conversation, and save voice samples.

Run once before using the pet:

    python -m pet.check --samples ~/Desktop/pet-voices

It does not touch the robot.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

from . import lookup, script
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


def _voice(models: pet_models.LocalModels, text: str, emotion: str) -> Audio:
    return np.concatenate(list(models.speak(text, emotion)))


def main() -> None:
    """Run the check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, help="folder for voice samples")
    parser.add_argument(
        "--lookups", action="store_true", help="only check weather and web search"
    )
    args = parser.parse_args()

    began = time.perf_counter()
    models = pet_models.LocalModels()
    print(f"Models ready in {time.perf_counter() - began:.1f} s")

    if args.lookups:
        check_lookups(models)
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

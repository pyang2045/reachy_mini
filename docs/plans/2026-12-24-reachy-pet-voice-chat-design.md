# Reachy Pet Mode: Voice Chat, Emotions and Idle Life

Pet mode is buddy mode with a voice you can talk to. This page covers what changed
from the [buddy mode design](2026-08-11-reachy-buddy-mode-design.md), which still
describes the hooks, the reaction gates and the `/buddy` commands.

## What it does

- **Chat.** Talk to it in Chinese, English or a mix. It answers in a sentence or two. You can
  interrupt it. It listens as soon as it is ready, without being told to. If it sees you facing
  away, and you have not chatted for a minute, it takes your words as meant for someone else
  unless you say its name. After 10 minutes with nobody seen or heard it stops listening, until
  it sees someone. `POST /voice-chat/stop` turns the microphone off until `/voice-chat/start`
  or a restart.
- **Seeing.** It follows your face. When it loses you, or hears someone it cannot see, it
  glances around, mostly upwards, before turning back to the front.
- **Emotion.** Each sentence carries one of twelve emotions, which sets both the tone of
  voice and a gesture that starts as that sentence is heard.
- **Idle life.** Left alone it breathes, glances about and slowly changes mood: bored after
  20 minutes without a chat, lonely after an hour, sleepy at night, happier or sadder with
  what it hears. About every 20 to 30 minutes, if someone is in view, it says how it feels. After 15
  minutes with nobody around it dozes off.

## Decisions

| Question | Choice | Why |
|---|---|---|
| Going online | Weather and web search only, when asked | The user asked for it on 2026-12-24 |
| Where the voice runs | On the Mac, not a cloud service | The user's choice. Audio and transcripts stay on the machine |
| Pipeline | Separate listening, thinking and speaking models, streamed | Emotion tags can steer both voice and motion, and each part can be swapped |
| Voice | Qwen3-TTS, voice "Vivian" | Natural, youthful female voice that speaks both languages and takes a style per line |
| Emotion signal | A `[tag]` before each sentence | Arrives with the words, so there is no second model call |
| Idle feelings | A small mood model in plain code | Free, predictable and testable. The language model only words the spoken lines |
| Claude Code reactions | Moved from Gemini to the same local model | Otherwise transcripts would still go to Google |

## How a reply gets out quickly

1. A small speech detector on the CPU notices a 0.22 s pause.
2. A turn model judges from the sound whether the sentence is over. If not, the pet waits
   for 0.7 s of silence, so thinking pauses are not cut off.
3. The whole utterance is transcribed.
4. The language model streams. Its cache keeps the conversation, so only new words are
   processed.
5. The first clause goes to the voice as soon as it is complete, and plays as it is made.

On an M4 Pro Mac mini, `pet.check` measured 0.50 to 1.02 s from the pause to the first
sound (2026-12-24, commit 055de09, two runs). Your own voice on the robot may differ.

`GET /voice-chat/status` reports `last_reply_ms`, from the end of your sentence to the
first sound. While it thinks, the robot tilts its head, which hides some of the wait.

If you carry on talking before the answer starts, both parts are heard as one sentence.

## Motion

`MotionMixer` is the only code that drives the motors. It adds gaze, posture, breathing and
gestures at 50 Hz, limits range and speed, and blends recorded moves in and out. It also adds
the sway that follows the voice, and then draws the sum back within the robot's reach. (On the
first real run the daemon added the sway, and rejected positions the head could not take.) Before this, face tracking stopped whenever the robot
spoke, and moves waited for speech to end.

## Code

| File | Job |
|---|---|
| `pet/emotions.py` | The emotions: gesture, vocal style, effect on mood |
| `pet/motion.py` | `MotionMixer` |
| `pet/mood.py` | `Mood`, and `IdleLife`, which decides when to stir or speak |
| `pet/turns.py` | Speech detection and turn taking |
| `pet/script.py` | The pet's instructions, and splitting replies into lines |
| `pet/models.py` | The MLX models. All calls stay on one thread |
| `pet/apple.py` | Apple's on-device language model, if chosen instead of Qwen |
| `pet/speaker.py` | Streams audio to the robot and tracks what has been heard |
| `voice_chat.py` | Ties them into a conversation |

## Setup

Needs an Apple Silicon Mac with macOS 15 or later. From `apps/reachy-bridge`:

```bash
pip install -r requirements.txt
python -m pet.check --samples ~/Desktop/pet-voices   # downloads models, times them
```

| Variable | Default | Use |
|---|---|---|
| `REACHY_PET_VOICE` | `Vivian` | `Serena` is softer |
| `REACHY_PET_CALLS_ME` | `主人/Master` | What it calls you, in Chinese and English; empty for nothing. A name you ask for in a chat wins, and is kept in `~/.reachy-pet.json` |
| `REACHY_PET_SPEAK_MINUTES` | `20` | Shortest gap between spoken feelings; `0` for never |
| `REACHY_PET_BRAIN` | `qwen` | `apple` chats with the language model in macOS. See below |
| `REACHY_PET_LLM` / `_TTS` / `_ASR` | see `pet/models.py` | Use other MLX models |

Claude Code reactions are held back while someone is chatting.

Ask the pet to speak up or down, or for a level such as 50%, and it sets the volume of the robot's
own speaker, never the computer's. That is kept in `~/.reachy-pet.json` too. It goes no lower than
20% unless you ask for silence, which lasts until you ask for more or restart the pet.

`/buddy off` stops all unprompted speech. Chat still works.

## Chatting with Apple's model

`REACHY_PET_BRAIN=apple` replaces the thinking part with the language model that comes with macOS.
Hearing, voice, weather, search, names, volume and emotions work the same way, and it still runs only
on the Mac. It needs macOS 26 or later, Apple Intelligence turned on, Xcode, and
`pip install apple-fm-sdk==0.2.3`. If the model is not ready the pet stops at startup and says why,
rather than going back to Qwen unasked.

Questions about what the camera sees still go to Qwen, which stays loaded for them: on sample
pictures (2026-12-24) Apple's model called a full cup empty and saw a person in a photo of a cat.
`REACHY_PET_SIGHT=0` turns looking off, and then Qwen is not loaded at all.

In that comparison, on an M4 Pro Mac mini, Qwen began its answer in 0.25 s in a running chat and
Apple's model in 0.75 s. When Apple's model declines a request, the pet says it cannot answer that.

## When Claude Code needs you

The pet perks up and says so when Claude Code waits for a permission, an answer, a plan review or
the next instruction (`pet/notices.py`). During a chat it waits for a pause of 1.5 s, and says it
once more if it was talked over. If you deal with it first, it says nothing. While muted, or at
night with nobody around, it only moves. The words are fixed: what Claude Code wrote is never read
aloud, only the kind of request and the project's folder name.

The older `reachy-emotion-hook.sh` already works, with less precise words and without questions and
plans. For those, merge `apps/reachy-bridge/hooks/claude-waiting.json` into the `hooks` part of
`~/.claude/settings.json`, next to what is there. It does nothing while the pet is off.

## Seeing

Asked what it sees or what you are holding, the model starts its reply with `[look: ...]`, and the
answer comes from the camera's picture at the moment you finished asking (`pet/sight.py`). The
language model already on disk reads pictures too: mlx-vlm adds that half, about 0.7 GB, and shares
the rest. Pictures stay in memory and are never saved or sent. Writing in a picture is content: it
cannot start a search or change a setting. The pet does not say who someone is or judge their
looks. `REACHY_PET_SIGHT=0` turns this off.

## Weather and web search

The model starts its reply with `[weather: place]` or `[search: words]` when a question needs
current information, so ordinary replies are not slowed down. The pet says "我查一下喔" while
`pet/lookup.py` asks Open-Meteo (free for non-commercial use, data under CC BY 4.0) or Tavily.

Web search needs a free Tavily key: without one, Tavily refused every search in the first test.
Save it in the macOS keychain, which asks for it without showing it:

```bash
security add-generic-password -U -a "$USER" -s reachy-pet-tavily -w
```

- Only the words looked up leave the Mac. Claude Code transcripts are never part of a
  conversation, so they cannot end up in a search.
- Web text is untrusted. It is trimmed and used for one answer outside the conversation. That
  answer can only be spoken: it cannot start another lookup.

| Variable | Default | Use |
|---|---|---|
| `REACHY_PET_CITY` | none | City for weather questions that do not name one |
| `TAVILY_API_KEY` | from the keychain | Your Tavily key |
| `REACHY_PET_LOOKUP` | `1` | `0` keeps the pet offline |

## Failure behaviour

- The robot's own microphone, speaker or camera is missing, blocked by macOS, or gives no sound
  or pictures: the pet stops at startup and says which. It never uses the computer's own
  devices. `REACHY_PET_CHECK_DEVICES=0` skips the check, for simulation.
- Models missing or not a Mac: the pet still moves, tracks faces and idles.
  `/voice-chat/status` gives the reason.
- Notices from the older emotion hook, such as "I need your approval", fall back to macOS
  `say` in that case. The pet's own lines never do.

## Known limits

- The voices are mainland Mandarin. The wording is asked to be Taiwanese.
- If nobody is in view, it answers any speech it hears, such as a TV.
- Interrupting relies on the robot's echo cancellation. If it interrupts itself, raise
  `barge_in` or `barge_in_threshold` in `TurnTuning`.

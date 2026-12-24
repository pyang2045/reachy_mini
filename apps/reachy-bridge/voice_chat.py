"""Gaze-triggered voice chat with Gemini Live API — bidirectional audio streaming."""

import asyncio
import logging
import os
import threading
from math import gcd

import numpy as np
import scipy.signal
from reachy_mini import ReachyMini

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
SYSTEM_PROMPT = (
    "You are Reachy Mini, a small expressive robot. "
    "Keep responses to 1-2 sentences. Be friendly and curious."
)
GEMINI_OUTPUT_SAMPLE_RATE = 24000


def _resample_factors(from_sr: int, to_sr: int) -> tuple[int, int]:
    """Compute up/down factors for polyphase resampling."""
    g = gcd(from_sr, to_sr)
    return to_sr // g, from_sr // g  # (up, down)


class VoiceChat:
    """Manages voice conversation sessions using Gemini Live API for streaming audio.

    Supports pause/resume: gaze unlock pauses the mic but keeps the WebSocket
    connection alive so Gemini retains conversation context. Gaze lock resumes.
    """

    def __init__(self, mini: ReachyMini, emotion_playing: threading.Event) -> None:
        """Set up idle state; nothing connects until started."""
        self.mini = mini
        self.emotion_playing = emotion_playing

        # Session state (read by status endpoint)
        self.session_active = False
        self.is_paused = False
        self.is_listening = False
        self.is_thinking = False
        self.is_speaking = False
        self.turn_count = 0

        self._stop_session = threading.Event()
        self._paused = threading.Event()  # set = paused, clear = active
        self._session_thread: threading.Thread | None = None
        self._client = None

    def _ensure_client(self):
        """Lazy-init the Gemini client from GEMINI_API_KEY env var."""
        if self._client is not None:
            return
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable not set")
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def start_session(self) -> None:
        """Start or resume a voice chat session (called on gaze lock)."""
        if self.session_active and self._paused.is_set():
            # Resume existing session
            logger.info("Voice chat: resuming session")
            self._paused.clear()
            self.is_paused = False
            self.is_listening = True
            try:
                self.mini.media.start_recording()
            except Exception as e:
                logger.error("Voice chat: failed to resume recording: %s", e)
            return

        if self.session_active:
            return

        logger.info("Voice chat: starting new session")
        self._stop_session.clear()
        self._paused.clear()
        self.session_active = True
        self.is_paused = False
        self.turn_count = 0
        self._session_thread = threading.Thread(target=self._run_session, daemon=True)
        self._session_thread.start()

    def pause_session(self) -> None:
        """Pause the session (called on gaze unlock). Keeps Gemini connection alive."""
        if not self.session_active or self._paused.is_set():
            return
        logger.info("Voice chat: pausing session (keeping connection)")
        self._paused.set()
        self.is_paused = True
        self.is_listening = False
        self.is_speaking = False
        self.emotion_playing.clear()
        # Clear any buffered speaker audio
        self.mini.media.audio.clear_output_buffer()
        try:
            self.mini.media.stop_recording()
        except Exception:
            pass

    def stop_session(self) -> None:
        """Fully stop and tear down the session."""
        if not self.session_active:
            return
        logger.info("Voice chat: stopping session")
        self._stop_session.set()
        self._paused.clear()
        self.session_active = False
        self.is_paused = False
        self.is_listening = False
        self.is_thinking = False
        self.is_speaking = False

    def _run_session(self) -> None:
        """Run the async session in a new event loop on this thread."""
        try:
            self._ensure_client()
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._session_loop())
        except Exception as e:
            logger.error("Voice chat: session error: %s", e)
        finally:
            self.session_active = False
            self.is_paused = False
            self.is_listening = False
            self.is_speaking = False
            logger.info("Voice chat: session ended (turns=%d)", self.turn_count)

    async def _session_loop(self) -> None:
        """Connect to Gemini Live API and stream audio bidirectionally.

        Auto-reconnects when the 15-minute session limit is reached,
        as long as the session hasn't been fully stopped.
        """
        from google.genai import types

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=SYSTEM_PROMPT,
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                )
            ),
        )

        # Ensure speaker output stream is open
        if not hasattr(self.mini.media.audio, '_output_stream') or self.mini.media.audio._output_stream is None:
            self.mini.media.audio.start_playing()

        first_connect = True

        while not self._stop_session.is_set():
            try:
                async with self._client.aio.live.connect(
                    model=GEMINI_MODEL, config=config
                ) as session:
                    if first_connect:
                        logger.info("Voice chat: connected to Gemini Live API")
                    else:
                        logger.info("Voice chat: reconnected to Gemini Live API (new session)")

                    # Start mic recording (or restart after reconnect)
                    if not self._paused.is_set():
                        self.mini.media.start_recording()
                        self.is_listening = True

                    # Greet on first connect, acknowledge reconnect after
                    if first_connect:
                        await session.send_client_content(
                            turns=types.Content(
                                role="user",
                                parts=[types.Part(text="Someone just looked at you. Say a brief, friendly greeting.")],
                            ),
                            turn_complete=True,
                        )
                        first_connect = False
                    else:
                        await session.send_client_content(
                            turns=types.Content(
                                role="user",
                                parts=[types.Part(text="We got disconnected briefly. Continue our conversation naturally.")],
                            ),
                            turn_complete=True,
                        )

                    # Run send and receive concurrently
                    send_task = asyncio.create_task(self._send_audio(session))
                    receive_task = asyncio.create_task(self._receive_audio(session))

                    # Wait until stop or connection drops
                    done, pending = await asyncio.wait(
                        [send_task, receive_task],
                        return_when=asyncio.FIRST_EXCEPTION,
                    )

                    # If stop was requested, cancel and exit
                    if self._stop_session.is_set():
                        for task in pending:
                            task.cancel()
                        for task in done | pending:
                            try:
                                await task
                            except (asyncio.CancelledError, Exception):
                                pass
                        break

                    # Connection dropped — cancel remaining tasks before reconnect
                    for task in pending:
                        task.cancel()
                    for task in done | pending:
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):
                            pass

                    # Clean up before reconnect
                    self.is_speaking = False
                    self.emotion_playing.clear()
                    try:
                        self.mini.media.stop_recording()
                    except Exception:
                        pass

            except Exception as e:
                if self._stop_session.is_set():
                    break
                logger.warning("Voice chat: connection error, reconnecting in 1s: %s", e)
                await asyncio.sleep(1.0)

        # Final cleanup
        try:
            self.mini.media.stop_recording()
        except Exception:
            pass
        self.is_listening = False
        self.emotion_playing.clear()
        logger.info("Voice chat: disconnected from Gemini Live API")

    async def _send_audio(self, session) -> None:
        """Continuously read mic samples and send PCM to Gemini.

        Pauses when session is paused (gaze lost). Resumes when gaze returns.
        """
        from google.genai import types

        while not self._stop_session.is_set():
            # While paused, just sleep — no mic reading or sending
            if self._paused.is_set():
                await asyncio.sleep(0.1)
                continue

            sample = self.mini.media.get_audio_sample()
            if sample is None:
                await asyncio.sleep(0.01)
                continue

            # Take first channel, ensure float32
            if sample.ndim > 1:
                mono = sample[:, 0]
            else:
                mono = sample
            if mono.dtype != np.float32:
                mono = mono.astype(np.float32) / 32768.0

            # Convert float32 → 16-bit PCM bytes (Gemini Live API format)
            pcm_int16 = np.clip(mono * 32767, -32768, 32767).astype(np.int16)
            pcm_bytes = pcm_int16.tobytes()

            await session.send_realtime_input(
                audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
            )

    async def _receive_audio(self, session) -> None:
        """Receive audio chunks from Gemini and push to speaker."""
        output_sr = self.mini.media.get_output_audio_samplerate()
        output_channels = self.mini.media.get_output_channels()

        # Pre-compute polyphase resampling factors (24kHz→16kHz = 2:3)
        need_resample = GEMINI_OUTPUT_SAMPLE_RATE != output_sr
        if need_resample:
            up, down = _resample_factors(GEMINI_OUTPUT_SAMPLE_RATE, output_sr)
            logger.info("Voice chat: resampling %dHz→%dHz (up=%d, down=%d)",
                        GEMINI_OUTPUT_SAMPLE_RATE, output_sr, up, down)

        while not self._stop_session.is_set():
            try:
                async for response in session.receive():
                    if self._stop_session.is_set():
                        break

                    if not response.server_content:
                        continue

                    # Skip playing audio while paused
                    if self._paused.is_set():
                        continue

                    # Audio chunks from model
                    if response.server_content.model_turn:
                        for part in response.server_content.model_turn.parts:
                            if part.inline_data and isinstance(part.inline_data.data, bytes):
                                if not self.is_speaking:
                                    self.is_speaking = True
                                    self.emotion_playing.set()

                                self._play_pcm_chunk(
                                    part.inline_data.data,
                                    output_sr, output_channels,
                                    need_resample, up if need_resample else 0, down if need_resample else 0,
                                )

                    # Model finished its turn
                    if response.server_content.turn_complete:
                        self.turn_count += 1
                        logger.info("Voice chat: turn %d complete", self.turn_count)
                        self.is_speaking = False
                        self.emotion_playing.clear()

                    # Gemini cancelled its output (user interrupted)
                    if response.server_content.interrupted:
                        logger.info("Voice chat: interrupted by user")
                        self.mini.media.audio.clear_output_buffer()
                        self.is_speaking = False
                        self.emotion_playing.clear()

            except Exception as e:
                if not self._stop_session.is_set():
                    logger.error("Voice chat: receive error: %s", e)
                break

    def _play_pcm_chunk(
        self, pcm_data: bytes,
        output_sr: int, output_channels: int,
        need_resample: bool, up: int, down: int,
    ) -> None:
        """Convert a Gemini PCM chunk and push to speaker buffer."""
        audio_int16 = np.frombuffer(pcm_data, dtype=np.int16)
        audio_f32 = audio_int16.astype(np.float32) / 32768.0

        # Polyphase resample (much faster than FFT-based resample)
        if need_resample:
            audio_f32 = scipy.signal.resample_poly(audio_f32, up, down)

        # Expand mono to output channels
        if output_channels > 1:
            audio_f32 = np.tile(audio_f32[:, None], (1, output_channels))

        self.mini.media.push_audio_sample(audio_f32)

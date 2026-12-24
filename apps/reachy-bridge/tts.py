"""Configurable TTS: Google WaveNet (high quality) → macOS say (local fallback)."""

import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

WAVENET_VOICES: dict[str, str] = {
    "en": "en-US-Wavenet-F",
    "cmn": "cmn-TW-Wavenet-A",
    "ja": "ja-JP-Wavenet-A",
    "ko": "ko-KR-Wavenet-A",
    "fr": "fr-FR-Wavenet-C",
    "de": "de-DE-Wavenet-C",
    "es": "es-ES-Wavenet-C",
}

DEFAULT_VOICE = "en-US-Wavenet-F"


def _detect_lang(text: str) -> str:
    """Detect language from text using Unicode ranges."""
    for ch in text:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            return "cmn"
        if 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF:
            return "ja"
        if 0xAC00 <= cp <= 0xD7AF:
            return "ko"
    for ch in text:
        if ch.isalpha():
            return "en"
    return "en"


def tts_google(text: str) -> Path:
    """Generate speech via Google Cloud WaveNet. Returns path to temp WAV file."""
    from google.cloud import texttospeech

    lang = _detect_lang(text)
    voice_name = WAVENET_VOICES.get(lang, DEFAULT_VOICE)
    lang_code = "-".join(voice_name.split("-")[:2])
    logger.info(f"TTS language detected: {lang} → {voice_name}")

    client = texttospeech.TextToSpeechClient()
    synthesis_input = texttospeech.SynthesisInput(text=text)
    voice = texttospeech.VoiceSelectionParams(
        language_code=lang_code,
        name=voice_name,
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=24000,
    )
    response = client.synthesize_speech(
        input=synthesis_input, voice=voice, audio_config=audio_config
    )
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(response.audio_content)
    tmp.close()
    return Path(tmp.name)


def tts_local(text: str) -> Path:
    """Generate speech via macOS say command. Returns path to temp AIFF file."""
    tmp = tempfile.NamedTemporaryFile(suffix=".aiff", delete=False)
    tmp.close()
    # Read the text from stdin so a leading "-" is never parsed as an option.
    subprocess.run(
        ["say", "-v", "Trinoids", "-o", tmp.name, "-f", "-"],
        input=text,
        text=True,
        check=True,
    )
    return Path(tmp.name)


def generate_speech(text: str) -> Path:
    """Generate speech using the best available TTS engine.

    Tries Google WaveNet first, falls back to macOS say.
    """
    try:
        return tts_google(text)
    except Exception as e:
        logger.warning(f"Google WaveNet TTS failed, falling back to local: {e}")
        return tts_local(text)

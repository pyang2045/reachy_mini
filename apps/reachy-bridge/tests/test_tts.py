import tts


def test_local_speech_never_puts_the_text_in_the_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(tts.subprocess, "run", lambda *a, **k: calls.append((a, k)))

    path = tts.tts_local("-o /tmp/elsewhere")
    path.unlink()

    (args,), kwargs = calls[0]
    assert "-o /tmp/elsewhere" not in args
    assert kwargs["input"] == "-o /tmp/elsewhere"

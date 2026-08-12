from server import _make_gemini_client


def test_make_gemini_client_sets_a_hard_timeout(monkeypatch):
    """A None timeout means httpx waits forever on a hung request.

    google-genai's ``get_timeout_in_seconds`` treats ``None``/``0`` as "no
    timeout" and that reaches httpx.Client.request(timeout=None) verbatim,
    so this must never regress to the SDK default. We build a real client
    (no network call happens during construction) and inspect the
    HttpOptions it actually carries, rather than mocking the constructor,
    so a change to the wrong unit (10 instead of 10_000) is not stubbed
    away.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-for-test")

    client = _make_gemini_client()

    timeout_ms = client._api_client._http_options.timeout
    assert timeout_ms == 10_000, (
        "HttpOptions.timeout is in milliseconds; 10_000 == the design's "
        "hard 10s timeout. This does not prove the timeout is honored "
        "end-to-end (that needs a real hung socket), only that the client "
        "is constructed carrying a non-None, correctly-scaled value."
    )

"""macOS `say`, the last resort when the pet's own voice is not available."""

import subprocess
import tempfile
from pathlib import Path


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

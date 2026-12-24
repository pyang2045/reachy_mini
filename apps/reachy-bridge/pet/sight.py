"""Lets the pet's language model answer questions about a camera picture.

The model the pet talks with can also read pictures, but mlx-lm loads only its
language half. This adds the other half, about 0.7 GB, and shares the rest.
Pictures stay in memory: nothing here saves or sends them.
"""

import logging
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("REACHY_PET_SIGHT", "1") != "0"
WIDEST = 768  # enough to read a book title held up; more takes longer

Picture = NDArray[np.uint8]  # as the camera gives it: rows, columns, BGR

# Plain questions about what is in view, which need no language model to spot.
_LOOK = re.compile(
    r"你(現在|现在)?(有|能|可以)?看(得)?(到|見|见)(了)?(什麼|什么|啥|我|誰|谁|幾|几)"
    r"|我(的)?(手上|手裡|手里|拿)(的|著|了|有)?.{0,6}(什麼|什么|啥|幾|几)"
    r"|我(今天|現在|现在)?(穿|戴)(的|得|著|了|什麼|什么).{0,8}(什麼|什么|怎麼|怎么|好看|顏色|颜色|嗎|吗|$)"
    r"|(看(一下|一看|看)?|唸|念|讀|读)(一下)?(這|这)(個|个|上面|本|張|张|裡|里)"
    r"|what (do|can) you see|can you see (me|this|what)|what('s| is) (this|in my hand)"
    r"|what am i (holding|wearing|doing)|how do i look|look at (this|me)|read this",
    re.I,
)


def request(said: str) -> bool:
    """Whether the person's words plainly ask the pet to look."""
    return len(said) <= 40 and bool(_LOOK.search(said))


class Eyes:
    """The picture half of the language model."""

    def __init__(self, path: Path, llm: Any) -> None:
        """Load it from `path`, sharing the language half that `llm` holds."""
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        from mlx_vlm.utils import load_model, load_processor

        # Lazy: weights that are replaced below are never read from disk.
        model = load_model(path, lazy=True)
        wanted = {
            name: value.shape
            for name, value in tree_flatten(model.parameters())
            if name.startswith("language_model.")
        }
        loaded = dict(tree_flatten(llm.parameters()))
        if {name: value.shape for name, value in loaded.items()} != wanted:
            raise RuntimeError("the two halves of the language model do not match")
        model.update(tree_unflatten(list(loaded.items())))
        mx.eval(model.vision_tower.parameters())
        self._model = model
        self._processor = load_processor(
            path, eos_token_ids=getattr(model.config, "eos_token_id", None)
        )

    def look(
        self, system: str, prompt: str, picture: Picture, max_tokens: int
    ) -> Iterator[str]:
        """Stream the answer to a prompt about a picture."""
        import cv2
        from mlx_vlm import stream_generate
        from PIL import Image

        height, width = picture.shape[:2]
        if width > WIDEST:
            size = (WIDEST, round(height * WIDEST / width))
            picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            },
        ]
        rendered = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        for response in stream_generate(
            self._model,
            self._processor,
            rendered,
            image=[Image.fromarray(np.ascontiguousarray(picture[:, :, ::-1]))],
            max_tokens=max_tokens,
            temperature=0.6,
            top_p=0.8,
        ):
            yield response.text

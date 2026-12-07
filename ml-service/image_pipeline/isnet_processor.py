from __future__ import annotations

import gc
import io
import os
from pathlib import Path

from PIL import Image


CACHE_ROOT = Path(
    os.getenv("REMBG_HOME", r"D:\LostLink\LostLink_AI_Cache")
)


def remove_background(image_bytes: bytes) -> bytes:
    """Return a transparent PNG while preserving the original RGB pixels."""

    if not image_bytes:
        raise ValueError("Image data is empty.")

    if len(image_bytes) > 8 * 1024 * 1024:
        raise ValueError("Image exceeds the 8 MB processing limit.")

    source = Image.open(io.BytesIO(image_bytes))
    source.load()

    if source.format not in {"JPEG", "PNG", "WEBP"}:
        raise ValueError("Only JPEG, PNG and WebP images are supported.")

    if source.width * source.height > 20_000_000:
        raise ValueError("Image dimensions exceed the 20 megapixel limit.")

    original = source.convert("RGB")
    mask = None
    session = None

    try:
        os.environ["REMBG_HOME"] = str(CACHE_ROOT)
        os.environ.pop("U2NET_HOME", None)

        from rembg import new_session, remove

        session = new_session(
            "isnet-general-use",
            providers=["CPUExecutionProvider"],
        )

        mask_bytes = remove(
            image_bytes,
            session=session,
            only_mask=True,
        )

        mask_image = Image.open(io.BytesIO(mask_bytes)).convert("L")

        if mask_image.size != original.size:
            mask_image = mask_image.resize(
                original.size,
                Image.Resampling.BILINEAR,
            )

        result = original.copy()
        result.putalpha(mask_image)

        output = io.BytesIO()
        result.save(output, format="PNG", optimize=True)

        return output.getvalue()

    finally:
        if mask is not None:
            mask.close()
        if session is not None:
            del session
        gc.collect()



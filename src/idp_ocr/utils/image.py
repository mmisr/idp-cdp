"""
Image utility functions for IDP-OCR.
"""

import base64
from pathlib import Path
from typing import Union

import cv2
import numpy as np


def load_image(path: Union[str, Path]) -> np.ndarray:
    """
    Load an image from file path.

    Args:
        path: Path to image file.

    Returns:
        Image as numpy array in BGR format.

    Raises:
        FileNotFoundError: If file doesn't exist.
        ValueError: If file can't be read as image.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")

    return image


def encode_image_base64(image: np.ndarray, format: str = "png") -> str:
    """
    Encode image to base64 string.

    Args:
        image: Image as numpy array.
        format: Image format (png, jpg).

    Returns:
        Base64-encoded string.
    """
    ext = f".{format.lower()}"
    _, buffer = cv2.imencode(ext, image)
    return base64.b64encode(buffer).decode("utf-8")

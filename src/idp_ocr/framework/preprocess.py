"""
Image preprocessing utilities for IDP-OCR.

Provides a registry of preprocessing functions that can be
applied to images before OCR extraction.
"""

from typing import Callable, Dict, List

import cv2
import numpy as np


# Global registry of preprocessors
PREPROCESSORS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}


def register_preprocessor(name: str) -> Callable:
    """
    Decorator to register a preprocessing function.

    Args:
        name: Name to register under.

    Returns:
        Decorator function.

    Example:
        @register_preprocessor("my_filter")
        def my_filter(image):
            return cv2.GaussianBlur(image, (5, 5), 0)
    """
    def decorator(func: Callable[[np.ndarray], np.ndarray]) -> Callable:
        PREPROCESSORS[name] = func
        return func
    return decorator


def get_preprocessor(name: str) -> Callable[[np.ndarray], np.ndarray]:
    """Get a preprocessor by name."""
    if name not in PREPROCESSORS:
        available = ", ".join(PREPROCESSORS.keys())
        raise ValueError(f"Unknown preprocessor: '{name}'. Available: {available}")
    return PREPROCESSORS[name]


def preprocess_image(
    image: np.ndarray,
    steps: List[str],
) -> np.ndarray:
    """
    Apply a sequence of preprocessing steps.

    Args:
        image: Input image (BGR format).
        steps: List of preprocessor names to apply.

    Returns:
        Processed image.
    """
    result = image.copy()
    for step in steps:
        preprocessor = get_preprocessor(step)
        result = preprocessor(result)
    return result


# =============================================================================
# Built-in Preprocessors
# =============================================================================


@register_preprocessor("deskew")
def deskew(image: np.ndarray) -> np.ndarray:
    """Simple skew correction using minimum area rectangle."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 5:
        return image

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


@register_preprocessor("grayscale")
def grayscale(image: np.ndarray) -> np.ndarray:
    """Convert to grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


@register_preprocessor("binarize")
def binarize(image: np.ndarray) -> np.ndarray:
    """Adaptive thresholding to black/white."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)


@register_preprocessor("denoise")
def denoise(image: np.ndarray) -> np.ndarray:
    """Non-local means denoising."""
    if len(image.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)


@register_preprocessor("enhance_contrast")
def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """CLAHE contrast enhancement."""
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)


@register_preprocessor("resize")
def resize(image: np.ndarray, target_width: int = 2000) -> np.ndarray:
    """Resize to target width maintaining aspect ratio."""
    h, w = image.shape[:2]
    if w == target_width:
        return image

    scale = target_width / w
    new_h = int(h * scale)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, (target_width, new_h), interpolation=interp)


@register_preprocessor("normalize")
def normalize(image: np.ndarray) -> np.ndarray:
    """Combined resize + contrast + blur for OCR."""
    image = resize(image)
    image = enhance_contrast(image)
    return cv2.GaussianBlur(image, (3, 3), 0)


@register_preprocessor("sharpen")
def sharpen(image: np.ndarray) -> np.ndarray:
    """Sharpen image."""
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    return cv2.filter2D(image, -1, kernel)


@register_preprocessor("erode")
def erode(image: np.ndarray) -> np.ndarray:
    """Erode to thicken text."""
    kernel = np.ones((2, 2), np.uint8)
    return cv2.erode(image, kernel, iterations=1)


@register_preprocessor("dilate")
def dilate(image: np.ndarray) -> np.ndarray:
    """Dilate to thin text."""
    kernel = np.ones((2, 2), np.uint8)
    return cv2.dilate(image, kernel, iterations=1)

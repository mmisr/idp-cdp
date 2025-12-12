"""
Result classes for IDP-OCR.

Provides structured result objects for OCR extraction,
LLM responses, and combined extraction results.
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        try:
            return str(obj)
        except Exception:
            return None


@dataclass
class OCRSpan:
    """
    A single text span detected by OCR.

    Attributes:
        text: Recognized text content.
        confidence: Confidence score (0.0 to 1.0).
        bbox: Bounding box as [x1, y1, x2, y2].
        page: Page index (0-based).
    """

    text: str
    confidence: float
    bbox: List[float]
    page: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OCRResult:
    """
    Result from OCR extraction.

    Attributes:
        spans: List of detected text spans.
        pages: Number of pages processed.
        images: Processed images (with preprocessing applied).
        annotated_images: Images with numbered bounding boxes drawn.
        raw: Raw provider-specific response data.
    """

    spans: List[OCRSpan] = field(default_factory=list)
    pages: int = 1
    images: Optional[List[np.ndarray]] = None
    annotated_images: Optional[List[np.ndarray]] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Get all text as a single string."""
        return "\n".join(span.text for span in self.spans)

    @property
    def indexed_text(self) -> str:
        """Get text with box index numbers for LLM reference."""
        lines = []
        for idx, span in enumerate(self.spans):
            lines.append(f"[{idx}] {span.text}")
        return "\n".join(lines)

    @property
    def indexed_text_with_confidence(self) -> str:
        """Get text with box index and confidence scores."""
        lines = []
        for idx, span in enumerate(self.spans):
            conf_pct = int(span.confidence * 100)
            lines.append(f"[{idx}] ({conf_pct}%) {span.text}")
        return "\n".join(lines)

    @property
    def average_confidence(self) -> float:
        """Get average confidence across all spans."""
        if not self.spans:
            return 0.0
        return sum(s.confidence for s in self.spans) / len(self.spans)

    @property
    def min_confidence(self) -> float:
        """Get minimum confidence across all spans."""
        if not self.spans:
            return 0.0
        return min(s.confidence for s in self.spans)

    def get_confidence_summary(self) -> Dict[str, Any]:
        """Get confidence statistics for OCR results."""
        if not self.spans:
            return {"count": 0, "average": 0.0, "min": 0.0, "max": 0.0}

        confidences = [s.confidence for s in self.spans]
        return {
            "count": len(confidences),
            "average": round(sum(confidences) / len(confidences), 3),
            "min": round(min(confidences), 3),
            "max": round(max(confidences), 3),
        }

    @property
    def first_image(self) -> Optional[np.ndarray]:
        """Get the first processed image."""
        if self.images and len(self.images) > 0:
            return self.images[0]
        return None

    @property
    def first_annotated_image(self) -> Optional[np.ndarray]:
        """Get the first annotated image with numbered boxes."""
        if self.annotated_images and len(self.annotated_images) > 0:
            return self.annotated_images[0]
        # Fallback: generate from first image
        if self.images and len(self.images) > 0:
            return self.get_annotated_image(page=0)
        return None

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        data = {
            "pages": self.pages,
            "text": self.text,
            "spans": [span.to_dict() for span in self.spans],
        }
        return json.dumps(data, indent=indent, ensure_ascii=False, cls=_NumpyEncoder)

    def to_df(self) -> pd.DataFrame:
        """Convert spans to DataFrame."""
        if not self.spans:
            return pd.DataFrame()

        rows = []
        for span in self.spans:
            rows.append({
                "text": span.text,
                "confidence": span.confidence,
                "x1": span.bbox[0] if span.bbox else None,
                "y1": span.bbox[1] if span.bbox else None,
                "x2": span.bbox[2] if span.bbox else None,
                "y2": span.bbox[3] if span.bbox else None,
                "page": span.page,
            })
        return pd.DataFrame(rows)

    def get_annotated_image(
        self,
        page: int = 0,
        color: tuple = (0, 255, 0),
        thickness: int = 2,
        font_scale: float = 0.6,
    ) -> np.ndarray:
        """
        Get image with numbered bounding boxes drawn.

        Args:
            page: Page index to annotate.
            color: BGR color for boxes.
            thickness: Line thickness.
            font_scale: Font scale for numbers.

        Returns:
            Annotated image as numpy array.
        """
        if not self.images or page >= len(self.images):
            raise ValueError(f"No image available for page {page}")

        image = self.images[page].copy()
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        # Get spans for this page
        page_spans = [(idx, span) for idx, span in enumerate(self.spans) if span.page == page]

        for idx, span in page_spans:
            if span.bbox and len(span.bbox) >= 4:
                x1, y1, x2, y2 = [int(c) for c in span.bbox[:4]]

                # Draw rectangle
                cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

                # Draw number label with background
                label = f"{idx}"
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )

                # Label position (above box or inside if no space)
                label_y = y1 - 5 if y1 > text_h + 10 else y1 + text_h + 5
                label_x = x1

                # Draw background rectangle for label
                cv2.rectangle(
                    image,
                    (label_x, label_y - text_h - 2),
                    (label_x + text_w + 4, label_y + 2),
                    color,
                    -1,  # Filled
                )

                # Draw label text in white
                cv2.putText(
                    image,
                    label,
                    (label_x + 2, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),  # White text
                    thickness,
                )

        return image

    def visualize(
        self,
        output_path: str,
        page: int = 0,
        color: tuple = (0, 255, 0),
        thickness: int = 2,
    ) -> None:
        """
        Draw bounding boxes on image and save.

        Args:
            output_path: Path to save annotated image.
            page: Page index to visualize.
            color: BGR color for boxes.
            thickness: Line thickness.
        """
        image = self.get_annotated_image(page, color, thickness)
        cv2.imwrite(output_path, image)


@dataclass
class LLMResponse:
    """
    Response from LLM completion.

    Attributes:
        content: Generated text content.
        parsed: Parsed JSON/structured data (if applicable).
        model: Model that generated the response.
        provider: Provider name.
        usage: Token usage statistics.
        confidence: Overall confidence score (0.0 to 1.0).
        field_confidence: Per-field confidence scores.
        raw: Raw provider response.
    """

    content: str = ""
    parsed: Dict[str, Any] = field(default_factory=dict)
    model: str = ""
    provider: str = ""
    usage: Dict[str, int] = field(default_factory=dict)
    confidence: float = 1.0  # Default to 1.0 (full confidence)
    field_confidence: Dict[str, float] = field(default_factory=dict)
    raw: Any = None

    def to_json(self, indent: int = 2) -> str:
        """Convert parsed content to JSON."""
        if self.parsed:
            return json.dumps(self.parsed, indent=indent, ensure_ascii=False, cls=_NumpyEncoder)
        return json.dumps({"content": self.content}, indent=indent)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return self.parsed if self.parsed else {"content": self.content}

    def get_field_confidence(self, field_name: str) -> float:
        """Get confidence for a specific field."""
        return self.field_confidence.get(field_name, self.confidence)


@dataclass
class ExtractionResult:
    """
    Combined result from OCR + LLM extraction pipeline.

    Attributes:
        ocr: OCR extraction result.
        llm: LLM response with extracted data.
        data: Extracted structured data.
    """

    ocr: Optional[OCRResult] = None
    llm: Optional[LLMResponse] = None
    data: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Get OCR text."""
        return self.ocr.text if self.ocr else ""

    @property
    def images(self) -> Optional[List[np.ndarray]]:
        """Get processed images."""
        return self.ocr.images if self.ocr else None

    @property
    def ocr_confidence(self) -> float:
        """Get average OCR confidence."""
        return self.ocr.average_confidence if self.ocr else 0.0

    @property
    def llm_confidence(self) -> float:
        """Get LLM extraction confidence."""
        return self.llm.confidence if self.llm else 0.0

    @property
    def confidence(self) -> float:
        """Get combined confidence (OCR * LLM)."""
        return self.ocr_confidence * self.llm_confidence

    def get_confidence_report(self) -> Dict[str, Any]:
        """Get detailed confidence report."""
        report = {
            "overall": round(self.confidence, 3),
            "ocr": {
                "average": round(self.ocr_confidence, 3),
                **(self.ocr.get_confidence_summary() if self.ocr else {}),
            },
            "llm": {
                "confidence": round(self.llm_confidence, 3),
                "model": self.llm.model if self.llm else "",
                "provider": self.llm.provider if self.llm else "",
            },
        }

        # Add per-field confidence if available
        if self.llm and self.llm.field_confidence:
            report["fields"] = {
                k: round(v, 3) for k, v in self.llm.field_confidence.items()
            }

        return report

    def to_json(self, indent: int = 2, include_ocr: bool = False, include_confidence: bool = False) -> str:
        """
        Convert to JSON string.

        Args:
            indent: JSON indentation.
            include_ocr: Whether to include OCR spans.
            include_confidence: Whether to include confidence scores.
        """
        output: Dict[str, Any] = {}

        # Add extracted data
        if self.data:
            output["data"] = self.data
        elif self.llm and self.llm.parsed:
            output["data"] = self.llm.parsed

        # Add confidence if requested
        if include_confidence:
            output["confidence"] = self.get_confidence_report()

        # Add OCR if requested
        if include_ocr and self.ocr:
            output["ocr"] = {
                "text": self.ocr.text,
                "spans": [s.to_dict() for s in self.ocr.spans],
            }

        return json.dumps(output, indent=indent, ensure_ascii=False, cls=_NumpyEncoder)

    def to_df(self, format: str = "data") -> pd.DataFrame:
        """
        Convert to DataFrame.

        Args:
            format: Output format:
                - "data": Extracted fields as single row
                - "line_items": Line items as rows
                - "ocr": OCR spans as rows
        """
        if format == "data":
            data = self.data or (self.llm.parsed if self.llm else {})
            if not data:
                return pd.DataFrame()
            # Flatten nested data for single row
            flat = {}
            for k, v in data.items():
                if not isinstance(v, (list, dict)):
                    flat[k] = v
            return pd.DataFrame([flat]) if flat else pd.DataFrame()

        elif format == "line_items":
            data = self.data or (self.llm.parsed if self.llm else {})
            items = data.get("line_items", [])
            return pd.DataFrame(items) if items else pd.DataFrame()

        elif format == "ocr":
            return self.ocr.to_df() if self.ocr else pd.DataFrame()

        else:
            raise ValueError(f"Unknown format: {format}")

    def visualize(self, output_path: str, page: int = 0) -> None:
        """Draw OCR bounding boxes and save."""
        if self.ocr:
            self.ocr.visualize(output_path, page)
        else:
            raise ValueError("No OCR result available")

    def __getitem__(self, key: str) -> Any:
        """Access extracted data by key."""
        data = self.data or (self.llm.parsed if self.llm else {})
        return data.get(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Get extracted data with default."""
        data = self.data or (self.llm.parsed if self.llm else {})
        return data.get(key, default)

"""
PaddleOCR provider for IDP-OCR.

Uses PaddleOCR for text detection and recognition.
Supports PP-OCRv3, PP-OCRv4, PP-OCRv5 and future versions.
"""

from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from idp_ocr.provider import OCRProvider
from idp_ocr.framework.result import OCRResult, OCRSpan


class PaddleProvider(OCRProvider):
    """
    OCR provider using PaddleOCR.

    Config options (PaddleOCR 3.x):
        lang: Language code (default: "en")
        ocr_version: OCR version (default: "PP-OCRv4", options: "PP-OCRv3", "PP-OCRv4", "PP-OCRv5")
        det_model: Detection model name (optional, uses default for version)
        rec_model: Recognition model name (optional, uses default for version)
        det_db_thresh: Detection threshold (default: 0.3)
        det_db_box_thresh: Detection box threshold (default: 0.6)
        det_db_unclip_ratio: Detection unclip ratio (default: 1.5)
        det_limit_side_len: Detection max side length (default: 960)
        use_doc_orientation: Use document orientation classification (default: False)
        use_doc_unwarping: Use document unwarping (default: False)
        use_textline_orientation: Use textline orientation (default: False)

    Example:
        # Default (PP-OCRv4)
        provider = PaddleProvider()

        # With specific version
        provider = PaddleProvider(ocr_version="PP-OCRv5")

        # Lower detection threshold for more detections
        provider = PaddleProvider(det_db_thresh=0.2, det_db_box_thresh=0.4)
    """

    def __init__(self, **config):
        super().__init__(**config)
        self._ocr = None

    def _get_ocr(self):
        """Lazy initialization of PaddleOCR."""
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError:
                raise ImportError(
                    "PaddleOCR is not installed. Install with: pip install paddleocr"
                )

            lang = self.config.get("lang", "en")
            ocr_version = self.config.get("ocr_version", "PP-OCRv4")

            # PaddleOCR 3.x uses a unified API
            ocr_kwargs = {
                "lang": lang,
                "ocr_version": ocr_version,
                "text_det_limit_side_len": self.config.get("det_limit_side_len", 960),
                "text_det_limit_type": self.config.get("det_limit_type", "max"),
                "text_det_thresh": self.config.get("det_db_thresh", 0.3),
                "text_det_box_thresh": self.config.get("det_db_box_thresh", 0.6),
                "text_det_unclip_ratio": self.config.get("det_db_unclip_ratio", 1.5),
                "use_doc_orientation_classify": self.config.get("use_doc_orientation", False),
                "use_doc_unwarping": self.config.get("use_doc_unwarping", False),
                "use_textline_orientation": self.config.get("use_textline_orientation", False),
            }

            # Add model names/dirs if specified
            if self.config.get("det_model"):
                ocr_kwargs["text_detection_model_name"] = self.config["det_model"]
            if self.config.get("rec_model"):
                ocr_kwargs["text_recognition_model_name"] = self.config["rec_model"]

            # Remove None values
            ocr_kwargs = {k: v for k, v in ocr_kwargs.items() if v is not None}

            self._ocr = PaddleOCR(**ocr_kwargs)
        return self._ocr

    @staticmethod
    def _poly_to_bbox(poly: Any) -> List[float]:
        """
        Convert polygon to bounding box [x1, y1, x2, y2].

        Handles formats:
        - [[x,y], [x,y], ...] - list of points
        - [x1, y1, x2, y2, ...] - flat list
        - np.ndarray
        """
        if poly is None:
            return [0.0, 0.0, 0.0, 0.0]

        if isinstance(poly, np.ndarray):
            poly = poly.tolist()

        # [[x,y], [x,y], ...] format
        if isinstance(poly, (list, tuple)) and poly and isinstance(poly[0], (list, tuple)):
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            return [min(xs), min(ys), max(xs), max(ys)]

        # [x1, y1, x2, y2, ...] flat format
        if isinstance(poly, (list, tuple)) and len(poly) >= 4:
            xs = [float(x) for x in poly[0::2]]
            ys = [float(y) for y in poly[1::2]]
            return [min(xs), min(ys), max(xs), max(ys)]

        return [0.0, 0.0, 0.0, 0.0]

    def _parse_classic_result(
        self,
        result: Any,
        page_idx: int = 0,
    ) -> List[OCRSpan]:
        """
        Parse classic PaddleOCR list-style result.

        Format: [ [ [poly, (text, score)], ... ] ]
        """
        spans: List[OCRSpan] = []
        if not result:
            return spans

        # result[0] = lines for first image
        lines = result[0] if result else []
        if not lines:
            return spans

        for entry in lines:
            text: Optional[str] = None
            score: float = 0.0
            bbox: List[float] = [0.0, 0.0, 0.0, 0.0]

            # list/tuple: [poly, (text, score)]
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                box_part = entry[0]
                info_part = entry[1]

                bbox = self._poly_to_bbox(box_part)

                if isinstance(info_part, (list, tuple)) and len(info_part) >= 2:
                    text = str(info_part[0])
                    try:
                        score = float(info_part[1])
                    except Exception:
                        score = 0.0
                elif isinstance(info_part, dict):
                    text = str(info_part.get("text") or info_part.get("label") or "")
                    score = float(info_part.get("score") or info_part.get("prob", 0.0))

            # dict-like entry fallback
            elif isinstance(entry, dict):
                text = str(entry.get("text") or entry.get("label") or "")
                score = float(entry.get("score") or entry.get("prob", 0.0))
                poly = entry.get("poly") or entry.get("polygon") or entry.get("bbox")
                bbox = self._poly_to_bbox(poly)

            if text:
                spans.append(
                    OCRSpan(
                        text=text,
                        confidence=score,
                        bbox=bbox,
                        page=page_idx,
                    )
                )

        return spans

    def _parse_v5_result(
        self,
        result: List[dict],
        fallback_image: np.ndarray,
        page_idx: int = 0,
    ) -> Tuple[List[OCRSpan], np.ndarray]:
        """
        Parse PP-OCRv5 dict-style result.

        Format: [{"rec_texts": [...], "rec_scores": [...], "rec_polys": [...], ...}]
        """
        spans: List[OCRSpan] = []
        page_image = fallback_image

        if not result:
            return spans, page_image

        page_data = result[0] if result else {}

        # Extract preprocessed image if available
        if "doc_preprocessor_res" in page_data:
            doc_res = page_data["doc_preprocessor_res"]
            if isinstance(doc_res, dict) and "output_img" in doc_res:
                output_img = doc_res["output_img"]
                if output_img is not None:
                    page_image = output_img

        # Extract text spans from rec_* fields
        rec_texts = page_data.get("rec_texts", [])
        rec_scores = page_data.get("rec_scores", [])
        rec_polys = page_data.get("rec_polys", [])

        for i, text in enumerate(rec_texts):
            score = rec_scores[i] if i < len(rec_scores) else 0.0
            poly = rec_polys[i] if i < len(rec_polys) else None
            bbox = self._poly_to_bbox(poly)

            if text:
                spans.append(
                    OCRSpan(
                        text=str(text),
                        confidence=float(score),
                        bbox=bbox,
                        page=page_idx,
                    )
                )

        return spans, page_image

    def _is_v5_result(self, result: Any) -> bool:
        """Check if result is PP-OCRv5 dict-style format."""
        return (
            isinstance(result, list)
            and result
            and isinstance(result[0], dict)
            and ("rec_texts" in result[0] or "doc_preprocessor_res" in result[0])
        )

    def _create_annotated_image(
        self,
        image: np.ndarray,
        spans: List[OCRSpan],
        page_idx: int = 0,
        color: tuple = (0, 255, 0),
        thickness: int = 2,
        font_scale: float = 0.6,
    ) -> np.ndarray:
        """
        Create annotated image with numbered bounding boxes.

        Args:
            image: Source image.
            spans: OCR spans with bounding boxes.
            page_idx: Page index to filter spans.
            color: BGR color for boxes (default: green).
            thickness: Line thickness.
            font_scale: Font scale for numbers.

        Returns:
            Annotated image with numbered boxes.
        """
        annotated = image.copy()
        if len(annotated.shape) == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

        # Filter spans for this page
        page_spans = [(idx, span) for idx, span in enumerate(spans) if span.page == page_idx]

        for idx, span in page_spans:
            if span.bbox and len(span.bbox) >= 4:
                x1, y1, x2, y2 = [int(c) for c in span.bbox[:4]]

                # Draw rectangle
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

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
                    annotated,
                    (label_x, label_y - text_h - 2),
                    (label_x + text_w + 4, label_y + 2),
                    color,
                    -1,  # Filled
                )

                # Draw label text in white
                cv2.putText(
                    annotated,
                    label,
                    (label_x + 2, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),  # White text
                    thickness,
                )

        return annotated

    def extract(
        self,
        images: List[np.ndarray],
        **kwargs,
    ) -> OCRResult:
        """
        Extract text from images using PaddleOCR.

        Args:
            images: List of images as numpy arrays (BGR format).
            **kwargs: Additional options (passed to PaddleOCR predict).

        Returns:
            OCRResult with extracted text spans and annotated images.
        """
        ocr = self._get_ocr()

        all_spans: List[OCRSpan] = []
        page_images: List[np.ndarray] = []

        for page_idx, image in enumerate(images):
            # Call PaddleOCR predict
            result = ocr.predict(image)

            # Parse based on result format
            if self._is_v5_result(result):
                spans, page_image = self._parse_v5_result(result, image, page_idx)
                page_images.append(page_image)
            else:
                spans = self._parse_classic_result(result, page_idx)
                page_images.append(image)

            all_spans.extend(spans)

        # Create annotated images with numbered bounding boxes
        annotated_images: List[np.ndarray] = []
        for page_idx, page_image in enumerate(page_images):
            annotated = self._create_annotated_image(page_image, all_spans, page_idx)
            annotated_images.append(annotated)

        return OCRResult(
            spans=all_spans,
            pages=len(images),
            images=page_images,
            annotated_images=annotated_images,
            raw={"provider": "paddle", "version": self.config.get("ocr_version", "PP-OCRv4")},
        )

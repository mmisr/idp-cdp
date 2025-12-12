"""
Client interface for IDP-OCR.

Provides a simple, unified API for document processing with
any OCR engine and any LLM provider.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from idp_ocr.provider import ProviderFactory, OCRError, LLMError
from idp_ocr.framework.result import OCRResult, LLMResponse, ExtractionResult
from idp_ocr.framework.preprocess import preprocess_image, get_preprocessor
from idp_ocr.framework.schema import Schema, Field, get_schema, list_schemas, BASE_SCHEMA

# Type alias for image inputs
ImageInput = Union[str, Path, np.ndarray]


def _build_extraction_prompt(ocr_text: str, schema: Schema) -> str:
    """Build extraction prompt with schema for LLM."""
    return f"""Analyze this document. The image shows numbered boxes around detected text.

OCR detected text (box index -> text):
{ocr_text}

{schema.to_prompt()}

Output JSON matching this structure:
{schema.to_json_template()}

Return ONLY valid JSON, no other text."""


class Client:
    """
    Main client for Intelligent Document Processing.

    Provides methods for:
    - Full extraction pipeline (OCR + LLM)
    - OCR-only extraction
    - LLM-only completion

    All methods accept images as file paths (str/Path) or numpy arrays.

    Example:
        import idp_ocr as idp

        client = idp.Client()

        # Full extraction with default schema
        result = client.extract(
            images="invoice.png",
            ocr="paddle",
            llm="moondream",
        )

        # With specific schema
        result = client.extract(
            images="invoice.png",
            schema="invoice",  # Use built-in invoice schema
        )

        # With custom schema
        from idp_ocr import Schema, Field
        my_schema = Schema(
            name="purchase_order",
            fields=[
                Field("po_number", "Purchase order number", required=True),
                Field("vendor", "Vendor name"),
                Field("total", "Total amount", field_type="number"),
            ]
        )
        result = client.extract(images="po.png", schema=my_schema)

        # OCR only - returns annotated images and indexed text
        ocr_result = client.ocr("document.png")
        print(ocr_result.indexed_text)
        cv2.imwrite("annotated.png", ocr_result.first_annotated_image)
    """

    def __init__(
        self,
        ocr_config: Optional[Dict[str, Any]] = None,
        llm_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the IDP client.

        Args:
            ocr_config: Default configuration for OCR providers.
            llm_config: Default configuration for LLM providers.
        """
        self._ocr_config = ocr_config or {}
        self._llm_config = llm_config or {}
        self._ocr_cache: Dict[str, Any] = {}
        self._llm_cache: Dict[str, Any] = {}

    @staticmethod
    def _load_image(image: ImageInput) -> np.ndarray:
        """Load a single image from path or return as-is if numpy array."""
        if isinstance(image, np.ndarray):
            return image

        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")

        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not read image: {path}")

        return img

    def _load_images(
        self,
        images: Union[ImageInput, List[ImageInput]],
    ) -> List[np.ndarray]:
        """Load images from paths or numpy arrays."""
        if isinstance(images, (str, Path, np.ndarray)):
            images = [images]
        return [self._load_image(img) for img in images]

    def _parse_provider_string(self, provider: str) -> tuple[str, Optional[str]]:
        """Parse provider string into (provider_name, model)."""
        if ":" in provider:
            parts = provider.split(":", 1)
            return parts[0], parts[1]
        return provider, None

    def _get_ocr_provider(self, provider: str):
        """Get or create OCR provider."""
        if provider not in self._ocr_cache:
            config = self._ocr_config.copy()
            self._ocr_cache[provider] = ProviderFactory.get_ocr_provider(
                provider, **config
            )
        return self._ocr_cache[provider]

    def _get_llm_provider(self, provider: str):
        """Get or create LLM provider."""
        if provider not in self._llm_cache:
            config = self._llm_config.copy()
            self._llm_cache[provider] = ProviderFactory.get_llm_provider(
                provider, **config
            )
        return self._llm_cache[provider]

    def _apply_preprocessing(
        self,
        images: List[np.ndarray],
        steps: List[str],
    ) -> List[np.ndarray]:
        """Apply preprocessing steps to images."""
        if not steps:
            return images
        return [preprocess_image(img, steps) for img in images]

    def _resolve_schema(
        self,
        schema: Optional[Union[str, Schema, Dict[str, Any]]],
    ) -> Schema:
        """Resolve schema from string name, Schema object, or dict."""
        if schema is None:
            return BASE_SCHEMA
        if isinstance(schema, Schema):
            return schema
        if isinstance(schema, str):
            return get_schema(schema)
        if isinstance(schema, dict):
            return Schema.from_dict(schema)
        raise ValueError(f"Invalid schema type: {type(schema)}")

    def ocr(
        self,
        images: Union[ImageInput, List[ImageInput]],
        provider: str = "paddle",
        preprocess: Optional[List[str]] = None,
        **kwargs,
    ) -> OCRResult:
        """
        Extract text from images using OCR.

        The OCR provider returns:
        - spans: List of detected text with bounding boxes
        - images: Original/preprocessed images
        - annotated_images: Images with numbered bounding boxes
        - indexed_text: Text formatted as "[0] text\\n[1] text..."

        Args:
            images: Single image or list of images.
            provider: OCR provider name (default: "paddle").
            preprocess: List of preprocessing steps to apply.
            **kwargs: Additional provider-specific options.

        Returns:
            OCRResult with text spans, images, and annotated images.

        Example:
            result = client.ocr("invoice.png")
            print(result.indexed_text)  # Indexed text for LLM
            cv2.imwrite("annotated.png", result.first_annotated_image)
        """
        # Load images from paths or arrays
        images = self._load_images(images)

        # Apply preprocessing
        if preprocess:
            images = self._apply_preprocessing(images, preprocess)

        # Get provider and extract
        ocr_provider = self._get_ocr_provider(provider)
        result = ocr_provider.extract(images, **kwargs)

        # Ensure images are stored
        if result.images is None:
            result.images = images

        return result

    def llm(
        self,
        prompt: str,
        provider: str = "dummy",
        images: Optional[Union[ImageInput, List[ImageInput]]] = None,
        system: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate LLM completion with optional images.

        Args:
            prompt: User prompt/message.
            provider: LLM provider in "provider:model" format.
            images: Optional images for vision models.
            system: Optional system message.
            **kwargs: Additional provider-specific options.

        Returns:
            LLMResponse with generated content.
        """
        provider_name, model = self._parse_provider_string(provider)

        # Load images from paths or arrays
        if images is not None:
            images = self._load_images(images)

        # Build messages
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        # Get provider and complete
        llm_provider = self._get_llm_provider(provider_name)

        model_kwargs = {}
        if model:
            model_kwargs["model"] = model

        return llm_provider.complete(
            messages=messages,
            images=images,
            **model_kwargs,
            **kwargs,
        )

    def extract(
        self,
        images: Union[ImageInput, List[ImageInput]],
        ocr: str = "paddle",
        llm: str = "dummy",
        schema: Optional[Union[str, Schema, Dict[str, Any]]] = None,
        preprocess: Optional[List[str]] = None,
        prompt: Optional[str] = None,
        system: Optional[str] = None,
        **kwargs,
    ) -> ExtractionResult:
        """
        Full extraction pipeline: preprocess -> OCR -> LLM.

        The pipeline:
        1. Runs OCR to detect text with bounding boxes
        2. Creates annotated images with numbered boxes
        3. Sends annotated image + indexed text + schema to LLM
        4. LLM returns structured JSON matching schema

        Args:
            images: Single image or list of images.
            ocr: OCR provider name (default: "paddle").
            llm: LLM provider in "provider:model" format.
            schema: Extraction schema - can be:
                - None: Uses base schema
                - str: Built-in schema name ("invoice", "receipt", "form", "id", "base")
                - Schema: Custom Schema object
                - dict: Schema as dictionary
            preprocess: List of preprocessing steps.
            prompt: Custom extraction prompt (overrides schema prompt).
            system: Optional system message for LLM.
            **kwargs: Additional options passed to providers.

        Returns:
            ExtractionResult with OCR text, LLM response, and structured data.

        Example:
            # With built-in schema
            result = client.extract(
                images="invoice.png",
                schema="invoice",
                llm="moondream",
            )

            # With custom schema
            result = client.extract(
                images="document.png",
                schema=Schema(
                    name="contract",
                    fields=[
                        Field("party_a", "First party name"),
                        Field("party_b", "Second party name"),
                        Field("effective_date", "Contract start date"),
                    ]
                ),
            )
        """
        # Load images from paths or arrays
        images = self._load_images(images)

        # Apply preprocessing
        if preprocess:
            images = self._apply_preprocessing(images, preprocess)

        # Step 1: OCR extraction (produces annotated images + indexed text)
        ocr_result = self.ocr(images, provider=ocr, **kwargs.get("ocr_kwargs", {}))

        # Step 2: Resolve schema and build prompt
        resolved_schema = self._resolve_schema(schema)
        ocr_text = ocr_result.indexed_text

        if prompt is None:
            prompt = _build_extraction_prompt(ocr_text, resolved_schema)
        elif "{ocr_text}" in prompt:
            prompt = prompt.format(ocr_text=ocr_text)

        # Step 3: LLM extraction with annotated images
        llm_images = ocr_result.annotated_images or ocr_result.images
        llm_result = self.llm(
            prompt=prompt,
            provider=llm,
            images=llm_images,
            system=system,
            **kwargs.get("llm_kwargs", {}),
        )

        # Build combined result
        return ExtractionResult(
            ocr=ocr_result,
            llm=llm_result,
            data=llm_result.parsed,
        )

    @staticmethod
    def available_ocr_providers() -> List[str]:
        """Get list of available OCR providers."""
        return ProviderFactory.get_supported_ocr_providers()

    @staticmethod
    def available_llm_providers() -> List[str]:
        """Get list of available LLM providers."""
        return ProviderFactory.get_supported_llm_providers()

    @staticmethod
    def available_preprocessors() -> List[str]:
        """Get list of available preprocessing steps."""
        from idp_ocr.framework.preprocess import PREPROCESSORS
        return list(PREPROCESSORS.keys())

    @staticmethod
    def available_schemas() -> List[str]:
        """Get list of available built-in schemas."""
        return list_schemas()

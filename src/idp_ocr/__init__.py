"""
IDP-OCR: Intelligent Document Processing with OCR and LLM.

A modular pipeline for document extraction using any OCR engine
and any LLM provider.

Quick Start:
    import idp_ocr as idp

    client = idp.Client()

    # Full extraction with schema
    result = client.extract(
        images="invoice.png",
        ocr="paddle",
        llm="moondream",
        schema="invoice",  # Built-in schema
    )

    # Access results
    print(result.text)           # OCR text
    print(result["total"])       # Extracted field
    print(result.to_json())      # JSON output

    # Custom schema
    from idp_ocr import Schema, Field
    my_schema = Schema(
        name="receipt",
        fields=[
            Field("store_name", "Store name", required=True),
            Field("total", "Total amount", field_type="number"),
        ]
    )
    result = client.extract("receipt.png", schema=my_schema)

    # Just OCR (returns indexed text + annotated images)
    ocr_result = client.ocr("document.png")
    print(ocr_result.indexed_text)  # [0] text\\n[1] text...
"""

__version__ = "0.3.0"

# Main client
from idp_ocr.client import Client

# Result classes
from idp_ocr.framework.result import (
    OCRSpan,
    OCRResult,
    LLMResponse,
    ExtractionResult,
)

# Preprocessing
from idp_ocr.framework.preprocess import (
    PREPROCESSORS,
    register_preprocessor,
    get_preprocessor,
    preprocess_image,
)

# Base classes for custom providers
from idp_ocr.provider import (
    OCRProvider,
    LLMProvider,
    ProviderFactory,
    IDPError,
    OCRError,
    LLMError,
)

# Schema for structured extraction
from idp_ocr.framework.schema import (
    Schema,
    Field,
    get_schema,
    list_schemas,
    INVOICE_SCHEMA,
    RECEIPT_SCHEMA,
    BASE_SCHEMA,
)

__all__ = [
    # Version
    "__version__",
    # Main client
    "Client",
    # Result classes
    "OCRSpan",
    "OCRResult",
    "LLMResponse",
    "ExtractionResult",
    # Schema
    "Schema",
    "Field",
    "get_schema",
    "list_schemas",
    "INVOICE_SCHEMA",
    "RECEIPT_SCHEMA",
    "BASE_SCHEMA",
    # Preprocessing
    "PREPROCESSORS",
    "register_preprocessor",
    "get_preprocessor",
    "preprocess_image",
    # Base classes
    "OCRProvider",
    "LLMProvider",
    "ProviderFactory",
    # Exceptions
    "IDPError",
    "OCRError",
    "LLMError",
]

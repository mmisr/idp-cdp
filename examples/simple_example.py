#!/usr/bin/env python
"""
Simple example: Extract data from an invoice image.

Usage:
    pip install -e .
    python examples/simple_example.py
"""

import idp_ocr as idp

# Initialize client
client = idp.Client()

# Path to sample image
IMAGE = "samples/invoice_sample.jpg"

# =============================================================================
# Option 1: Full extraction with schema
# =============================================================================
print("Extracting invoice data...")

result = client.extract(
    images=IMAGE,
    ocr="paddle",           # OCR provider
    llm="dummy",            # LLM provider (use "openai:gpt-4o" for real extraction)
    schema="invoice",       # Built-in invoice schema
)

# Access extracted data
print(f"\nInvoice Number: {result['invoice_number']}")
print(f"Total: {result['total']}")
print(f"Confidence: {result.confidence:.1%}")

# Full JSON output
print("\nFull extraction:")
print(result.to_json())

# =============================================================================
# Option 2: OCR only
# =============================================================================
print("\n" + "=" * 50)
print("OCR only:")

ocr_result = client.ocr(IMAGE)
print(f"Detected {len(ocr_result.spans)} text regions")
print(f"OCR confidence: {ocr_result.average_confidence:.1%}")
print(f"\nFirst 3 detections:")
for line in ocr_result.indexed_text.split("\n")[:3]:
    print(f"  {line}")

# =============================================================================
# Option 3: Custom schema
# =============================================================================
print("\n" + "=" * 50)
print("Custom schema:")

my_schema = idp.Schema(
    name="simple",
    fields=[
        idp.Field("document_id", "Document ID number"),
        idp.Field("date", "Document date"),
        idp.Field("amount", "Total amount", field_type="number"),
    ]
)

result = client.extract(IMAGE, schema=my_schema, llm="dummy")
print(result.to_json())

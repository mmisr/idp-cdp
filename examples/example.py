"""
Example: IDP-OCR with schema-based extraction.

Demonstrates:
1. OCR with indexed bounding boxes
2. Schema-based structured extraction
3. Custom schema definition
"""

import idp_ocr as idp
import cv2

client = idp.Client()

# ============================================================================
# 1. OCR only - get indexed text and annotated image
# ============================================================================
print("=" * 60)
print("1. OCR with indexed bounding boxes")
print("=" * 60)

ocr_result = client.ocr("/workspaces/idp-ocr/src/invoice_sample.jpg")

print("\nIndexed text (first 5 lines):")
for line in ocr_result.indexed_text.split("\n")[:5]:
    print(f"  {line}")
print("  ...")

# Save annotated image
cv2.imwrite("annotated.png", ocr_result.first_annotated_image)
print("\nSaved: annotated.png")

# ============================================================================
# 2. Extract with built-in schema
# ============================================================================
print("\n" + "=" * 60)
print("2. Extract with 'invoice' schema")
print("=" * 60)

result = client.extract(
    images="/workspaces/idp-ocr/src/invoice_sample.jpg",
    schema="invoice",  # Built-in invoice schema
    llm="dummy",       # Use "moondream" for real CPU LLM
)

print("\nExtracted data:")
print(result.to_json())

# ============================================================================
# 3. Extract with custom schema
# ============================================================================
print("\n" + "=" * 60)
print("3. Extract with custom schema")
print("=" * 60)

# Define custom schema for specific fields
my_schema = idp.Schema(
    name="simple_invoice",
    fields=[
        idp.Field("invoice_number", "Invoice ID number", required=True),
        idp.Field("date", "Invoice date"),
        idp.Field("total", "Total amount", field_type="number"),
        idp.Field("vendor", "Company/vendor name"),
    ]
)

print(f"\nCustom schema fields: {[f.name for f in my_schema.fields]}")
print(f"JSON template:\n{my_schema.to_json_template()}")

result = client.extract(
    images="/workspaces/idp-ocr/src/invoice_sample.jpg",
    schema=my_schema,
    llm="dummy",
)

print("\nExtracted with custom schema:")
print(result.to_json())

# ============================================================================
# 4. Confidence scores
# ============================================================================
print("\n" + "=" * 60)
print("4. Confidence scores")
print("=" * 60)

# OCR confidence
print(f"\nOCR confidence: {ocr_result.average_confidence:.1%}")
print(f"OCR min confidence: {ocr_result.min_confidence:.1%}")

# Indexed text with confidence
print("\nIndexed text with confidence (first 3):")
for line in ocr_result.indexed_text_with_confidence.split("\n")[:3]:
    print(f"  {line}")

# Extraction confidence report
result = client.extract(
    images="/workspaces/idp-ocr/src/invoice_sample.jpg",
    schema="invoice",
    llm="dummy",
)
print(f"\nExtraction confidence: {result.confidence:.1%}")
print(f"  - OCR: {result.ocr_confidence:.1%}")
print(f"  - LLM: {result.llm_confidence:.1%}")

# JSON output with confidence
print("\nJSON with confidence:")
print(result.to_json(include_confidence=True)[:400] + "...")

# ============================================================================
# 5. Available schemas
# ============================================================================
print("\n" + "=" * 60)
print("5. Available built-in schemas")
print("=" * 60)
print(f"Schemas: {client.available_schemas()}")

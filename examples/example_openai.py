"""
Example: IDP-OCR with OpenAI GPT-4o as VLM.

Demonstrates using OpenAI's vision model for structured extraction.

Requirements:
    pip install openai
    export OPENAI_API_KEY="your-api-key"

Usage:
    PYTHONPATH=src python src/example_openai.py
"""

import os
import idp_ocr as idp

# Check for API key
if not os.environ.get("OPENAI_API_KEY"):
    print("Warning: OPENAI_API_KEY not set")
    print("Set it with: export OPENAI_API_KEY='your-key'")
    print()

client = idp.Client()

IMAGE_PATH = "/workspaces/idp-ocr/src/invoice_sample.jpg"

# ============================================================================
# 1. Basic extraction with OpenAI GPT-4o
# ============================================================================
print("=" * 60)
print("1. Extract with OpenAI GPT-4o")
print("=" * 60)

result = client.extract(
    images=IMAGE_PATH,
    ocr="paddle",
    llm="openai:gpt-4o",  # OpenAI with GPT-4o model
    schema="invoice",
)

print(f"\nOCR confidence: {result.ocr_confidence:.1%}")
print(f"\nExtracted data:")
print(result.to_json())

# ============================================================================
# 2. With custom schema
# ============================================================================
print("\n" + "=" * 60)
print("2. Custom schema with OpenAI")
print("=" * 60)

custom_schema = idp.Schema(
    name="invoice_simple",
    fields=[
        idp.Field("invoice_number", "Invoice ID/number", required=True),
        idp.Field("date", "Invoice date"),
        idp.Field("vendor", "Vendor/seller name"),
        idp.Field("total", "Total amount", field_type="number"),
        idp.Field("currency", "Currency code", examples=["USD", "EUR"]),
    ],
    line_items=[
        idp.Field("description", "Item description"),
        idp.Field("quantity", "Quantity", field_type="number"),
        idp.Field("amount", "Line amount", field_type="number"),
    ],
)

result = client.extract(
    images=IMAGE_PATH,
    ocr="paddle",
    llm="openai:gpt-4o",
    schema=custom_schema,
)

print(f"\nExtracted with custom schema:")
print(result.to_json(include_confidence=True))

# ============================================================================
# 3. Using GPT-4o-mini (faster, cheaper)
# ============================================================================
print("\n" + "=" * 60)
print("3. Extract with GPT-4o-mini (faster)")
print("=" * 60)

result = client.extract(
    images=IMAGE_PATH,
    ocr="paddle",
    llm="openai:gpt-4o-mini",  # Faster, cheaper model
    schema="invoice",
)

print(f"\nExtracted data:")
print(result.to_json())

# ============================================================================
# 4. Direct LLM call with custom prompt
# ============================================================================
print("\n" + "=" * 60)
print("4. Direct LLM call with custom prompt")
print("=" * 60)

# First get OCR results
ocr_result = client.ocr(IMAGE_PATH)

# Custom prompt
custom_prompt = f"""Analyze this invoice image. I've detected the following text regions:

{ocr_result.indexed_text_with_confidence}

Please extract:
1. Invoice number
2. Date
3. Total amount
4. List of items

Return as JSON."""

llm_result = client.llm(
    prompt=custom_prompt,
    provider="openai:gpt-4o",
    images=ocr_result.annotated_images,  # Send annotated image
)

print(f"\nLLM Response:")
print(llm_result.content[:500] if len(llm_result.content) > 500 else llm_result.content)

print("\n" + "=" * 60)
print("Done!")
print("=" * 60)

# IDP-OCR

Intelligent Document Processing with pluggable OCR and LLM providers.

## Installation

```bash
# Install PaddlePaddle (CPU version)
pip install -U paddlepaddle==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/

# Install PaddleOCR
pip install -U "paddleocr[all]==3.3.2"

# Install idp-ocr
pip install -e .
```

### Optional LLM Providers

```bash
pip install -e ".[openai]"      # OpenAI GPT-4o
pip install -e ".[anthropic]"   # Anthropic Claude
pip install -e ".[bedrock]"     # AWS Bedrock
pip install -e ".[all]"         # All providers
```

> **Warning**: PaddleOCR 3.3.2 requires `langchain<1.0.0`. If you have langchain>=1.0.0 installed, it will be downgraded automatically.

## Quick Start

```python
import idp_ocr as idp

client = idp.Client()

# Full extraction with schema
result = client.extract(
    images="invoice.png",
    ocr="paddle",
    llm="openai:gpt-4o",  # or "dummy" for testing
    schema="invoice",
)

print(result["invoice_number"])
print(result["total"])
print(result.to_json())
```

## Usage Examples

### OCR Only

```python
ocr_result = client.ocr("document.png")
print(ocr_result.text)
print(f"Confidence: {ocr_result.average_confidence:.1%}")
```

### Custom Schema

```python
my_schema = idp.Schema(
    name="receipt",
    fields=[
        idp.Field("store_name", "Store name"),
        idp.Field("date", "Purchase date"),
        idp.Field("total", "Total amount", field_type="number"),
    ]
)

result = client.extract("receipt.png", schema=my_schema, llm="openai:gpt-4o")
```

### Built-in Schemas

- `invoice` - Invoice extraction
- `receipt` - Receipt extraction
- `form` - Form field extraction
- `id` - ID document extraction

## LLM Providers

| Provider | Format |
|----------|--------|
| Dummy (testing) | `dummy` |
| OpenAI | `openai:gpt-4o` |
| Anthropic | `anthropic:claude-sonnet-4-20250514` |
| AWS Bedrock | `bedrock:anthropic.claude-sonnet-4-20250514-v1:0` |

## Run Example

```bash
PYTHONPATH=src python examples/simple_example.py
```

## License

MIT

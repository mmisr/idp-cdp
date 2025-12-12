#!/usr/bin/env python
"""
Test IDP-OCR with small CPU-based LLMs using indexed bounding boxes.

The OCR provider now automatically:
1. Creates annotated images with numbered bounding boxes
2. Provides indexed_text formatted as "[0] text\\n[1] text..."

Usage:
    PYTHONPATH=src DISABLE_MODEL_SOURCE_CHECK=True python examples/test_cpu_llm.py

    # Test with moondream (downloads model, CPU)
    PYTHONPATH=src DISABLE_MODEL_SOURCE_CHECK=True python examples/test_cpu_llm.py --llm moondream
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import cv2
import idp_ocr as idp


def test_ocr_with_annotations(image_path: str):
    """Test OCR output with annotated images."""
    print("=" * 60)
    print("Testing OCR with Indexed Bounding Boxes")
    print("=" * 60)

    client = idp.Client()

    # OCR now returns annotated images automatically
    result = client.ocr(image_path, preprocess=["enhance_contrast"])

    print(f"\nDetected {len(result.spans)} text regions")
    print(f"\nIndexed text (first 5 lines):")
    for line in result.indexed_text.split("\n")[:5]:
        print(f"  {line}")
    print("  ...")

    # Save annotated image
    if result.first_annotated_image is not None:
        cv2.imwrite("annotated_output.png", result.first_annotated_image)
        print(f"\nAnnotated image saved to: annotated_output.png")

    return result


def test_extract_with_llm(image_path: str, llm_provider: str):
    """Test full extraction pipeline."""
    print("\n" + "=" * 60)
    print(f"Testing Extract with {llm_provider.upper()}")
    print("=" * 60)

    client = idp.Client()

    result = client.extract(
        images=image_path,
        ocr="paddle",
        llm=llm_provider,
        preprocess=["enhance_contrast"],
    )

    print(f"\nOCR indexed text (first 200 chars):")
    print(result.ocr.indexed_text[:200] + "...")

    print(f"\nLLM Response:")
    print("-" * 40)
    if result.llm:
        print(result.llm.content[:300] if len(result.llm.content) > 300 else result.llm.content)
    print("-" * 40)

    print(f"\nExtracted Data:")
    print(result.to_json())

    return result


def main():
    parser = argparse.ArgumentParser(description="Test IDP-OCR with CPU LLMs")
    parser.add_argument("--image", default="samples/invoice_sample.jpg")
    parser.add_argument("--llm", choices=["dummy", "moondream", "smolvlm"], default="dummy")
    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"Error: Image not found at {args.image}")
        sys.exit(1)

    print(f"Image: {args.image}")
    print(f"LLM: {args.llm}")

    # Test OCR with automatic annotations
    test_ocr_with_annotations(args.image)

    # Test extraction
    try:
        test_extract_with_llm(args.image, args.llm)
    except ImportError as e:
        print(f"\nCould not load {args.llm}: {e}")
        print("Install: pip install transformers torch pillow")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""
Moondream LLM provider for IDP-OCR.

Uses moondream2 - a small vision-language model that runs on CPU.
Great for testing without API keys.
"""

import json
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from idp_ocr.provider import LLMProvider, LLMError
from idp_ocr.framework.result import LLMResponse


class MoondreamProvider(LLMProvider):
    """
    LLM provider using moondream2 - a small vision model.

    Runs locally on CPU, no API key required.
    Model size: ~1.6B parameters

    Config options:
        model_id: HuggingFace model ID (default: "vikhyatk/moondream2")
        revision: Model revision (default: "2025-01-09")
        device: Device to run on (default: "cpu")

    Requirements:
        pip install transformers torch pillow einops
    """

    def __init__(self, **config):
        super().__init__(**config)
        self._model = None
        self._tokenizer = None

    def _get_model(self):
        """Lazy initialization of moondream model."""
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError:
                raise ImportError(
                    "transformers and torch are required for moondream. "
                    "Install with: pip install transformers torch pillow einops"
                )

            model_id = self.config.get("model_id", "vikhyatk/moondream2")
            revision = self.config.get("revision", "2025-01-09")
            device = self.config.get("device", "cpu")

            print(f"Loading moondream model ({model_id})...")

            self._model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=True,
                torch_dtype=torch.float32,  # Use float32 for CPU
                device_map={"": device},
            )
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                revision=revision,
            )
            print("Moondream model loaded.")

        return self._model, self._tokenizer

    def _numpy_to_pil(self, image: np.ndarray):
        """Convert numpy array (BGR) to PIL Image (RGB)."""
        from PIL import Image

        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        return Image.fromarray(image_rgb)

    def _parse_json_from_text(self, text: str) -> Dict[str, Any]:
        """Try to extract JSON from model response."""
        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find JSON in markdown code blocks
        if "```json" in text:
            try:
                json_str = text.split("```json")[1].split("```")[0].strip()
                return json.loads(json_str)
            except (IndexError, json.JSONDecodeError):
                pass

        if "```" in text:
            try:
                json_str = text.split("```")[1].split("```")[0].strip()
                return json.loads(json_str)
            except (IndexError, json.JSONDecodeError):
                pass

        # Try to find JSON object in text
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

        return {}

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str = "moondream2",
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate completion using moondream.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Ignored (uses moondream2).
            images: Images for vision analysis.

        Returns:
            LLMResponse with generated content.
        """
        model_obj, tokenizer = self._get_model()

        # Extract prompt from messages
        prompt = ""
        for msg in messages:
            if msg["role"] == "user":
                prompt = msg["content"]
                break

        # Process first image if provided
        pil_image = None
        if images and len(images) > 0:
            pil_image = self._numpy_to_pil(images[0])

        try:
            if pil_image is not None:
                # Vision query
                enc_image = model_obj.encode_image(pil_image)
                content = model_obj.answer_question(
                    enc_image,
                    prompt,
                    tokenizer,
                )
            else:
                # Text-only (moondream is primarily vision, but can do text)
                content = "Moondream requires an image for analysis."

            # Try to parse JSON from response
            parsed = self._parse_json_from_text(content)

            return LLMResponse(
                content=content,
                parsed=parsed,
                model="moondream2",
                provider="moondream",
                usage={"input_tokens": 0, "output_tokens": 0},
                raw=None,
            )

        except Exception as e:
            raise LLMError(f"Moondream error: {e}")

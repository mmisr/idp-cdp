"""
SmolVLM LLM provider for IDP-OCR.

Uses SmolVLM - a compact vision-language model optimized for efficiency.
Excellent for testing on CPU without API keys.
"""

import json
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from idp_ocr.provider import LLMProvider, LLMError
from idp_ocr.framework.result import LLMResponse


class SmolvlmProvider(LLMProvider):
    """
    LLM provider using SmolVLM - a compact vision model.

    Runs locally on CPU, no API key required.
    Model sizes: ~500M to 2B parameters

    Config options:
        model_id: HuggingFace model ID (default: "HuggingFaceTB/SmolVLM-Instruct")
        device: Device to run on (default: "cpu")
        max_new_tokens: Max tokens to generate (default: 512)
        torch_dtype: Torch dtype (default: "float32" for CPU)

    Requirements:
        pip install transformers torch pillow accelerate
    """

    def __init__(self, **config):
        super().__init__(**config)
        self._model = None
        self._processor = None

    def _get_model(self):
        """Lazy initialization of SmolVLM model."""
        if self._model is None:
            try:
                import torch
                from transformers import AutoProcessor, AutoModelForVision2Seq
            except ImportError:
                raise ImportError(
                    "transformers and torch are required for SmolVLM. "
                    "Install with: pip install transformers torch pillow accelerate"
                )

            model_id = self.config.get("model_id", "HuggingFaceTB/SmolVLM-Instruct")
            device = self.config.get("device", "cpu")

            # Use float32 for CPU, bfloat16 for GPU
            if device == "cpu":
                torch_dtype = torch.float32
            else:
                dtype_str = self.config.get("torch_dtype", "bfloat16")
                torch_dtype = getattr(torch, dtype_str, torch.bfloat16)

            print(f"Loading SmolVLM model ({model_id})...")

            self._processor = AutoProcessor.from_pretrained(model_id)
            self._model = AutoModelForVision2Seq.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map=device if device != "cpu" else None,
            )

            if device == "cpu":
                self._model = self._model.to("cpu")

            print("SmolVLM model loaded.")

        return self._model, self._processor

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
        model: str = "smolvlm",
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate completion using SmolVLM.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Ignored (uses SmolVLM).
            images: Images for vision analysis.

        Returns:
            LLMResponse with generated content.
        """
        model_obj, processor = self._get_model()

        # Extract prompt from messages
        prompt = ""
        system_prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            elif msg["role"] == "user":
                prompt = msg["content"]

        # Combine system and user prompts
        if system_prompt:
            prompt = f"{system_prompt}\n\n{prompt}"

        # Process images
        pil_images = []
        if images and len(images) > 0:
            pil_images = [self._numpy_to_pil(img) for img in images]

        try:
            max_new_tokens = kwargs.get("max_new_tokens", self.config.get("max_new_tokens", 512))

            if pil_images:
                # Build conversation format for SmolVLM
                # SmolVLM uses a specific format with <image> tokens
                image_tokens = "<image>" * len(pil_images)
                formatted_prompt = f"User:{image_tokens}\n{prompt}\nAssistant:"

                inputs = processor(
                    text=formatted_prompt,
                    images=pil_images,
                    return_tensors="pt",
                )

                # Move inputs to same device as model
                device = next(model_obj.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}

                outputs = model_obj.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )

                content = processor.decode(outputs[0], skip_special_tokens=True)

                # Extract just the assistant's response
                if "Assistant:" in content:
                    content = content.split("Assistant:")[-1].strip()
            else:
                content = "SmolVLM requires an image for analysis."

            # Try to parse JSON from response
            parsed = self._parse_json_from_text(content)

            return LLMResponse(
                content=content,
                parsed=parsed,
                model="smolvlm",
                provider="smolvlm",
                usage={"input_tokens": 0, "output_tokens": 0},
                raw=None,
            )

        except Exception as e:
            raise LLMError(f"SmolVLM error: {e}")

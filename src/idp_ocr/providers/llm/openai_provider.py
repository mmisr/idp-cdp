"""
OpenAI LLM provider for IDP-OCR.

Supports GPT-4o and other OpenAI vision models.
"""

import base64
import json
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from idp_ocr.provider import LLMProvider, LLMError
from idp_ocr.framework.result import LLMResponse


class OpenaiProvider(LLMProvider):
    """
    LLM provider using OpenAI API.

    Config options:
        api_key: OpenAI API key (or set OPENAI_API_KEY env var)
        base_url: Optional custom base URL
    """

    def __init__(self, **config):
        super().__init__(**config)
        self._client = None

    def _get_client(self):
        """Lazy initialization of OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "OpenAI is not installed. Install with: pip install openai"
                )

            api_key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise LLMError("OpenAI API key not provided")

            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.get("base_url"),
            )
        return self._client

    @staticmethod
    def _encode_image(image: np.ndarray) -> str:
        """Encode image to base64 string."""
        _, buffer = cv2.imencode(".png", image)
        return base64.b64encode(buffer).decode("utf-8")

    def _build_content(
        self,
        text: str,
        images: Optional[List[np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        """Build message content with optional images."""
        content = []

        # Add images first
        if images:
            for img in images:
                b64 = self._encode_image(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": self.config.get("image_detail", "auto"),
                    },
                })

        # Add text
        content.append({"type": "text", "text": text})

        return content

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str = "gpt-4o",
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate completion using OpenAI.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model name (default: gpt-4o).
            images: Optional images for vision models.

        Returns:
            LLMResponse with generated content.
        """
        client = self._get_client()

        # Process messages to include images
        processed_messages = []
        for msg in messages:
            if msg["role"] == "user" and images:
                # Add images to user message
                content = self._build_content(msg["content"], images)
                processed_messages.append({"role": "user", "content": content})
                images = None  # Only add images once
            else:
                processed_messages.append(msg)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=processed_messages,
                temperature=kwargs.get("temperature", 0),
                max_tokens=kwargs.get("max_tokens", 4096),
            )

            content = response.choices[0].message.content or ""

            # Try to parse JSON from response
            parsed = {}
            try:
                # Look for JSON in response
                if "```json" in content:
                    json_str = content.split("```json")[1].split("```")[0].strip()
                elif "```" in content:
                    json_str = content.split("```")[1].split("```")[0].strip()
                else:
                    json_str = content
                parsed = json.loads(json_str)
            except (json.JSONDecodeError, IndexError):
                pass

            return LLMResponse(
                content=content,
                parsed=parsed,
                model=model,
                provider="openai",
                usage={
                    "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "output_tokens": response.usage.completion_tokens if response.usage else 0,
                },
                raw=response,
            )

        except Exception as e:
            raise LLMError(f"OpenAI API error: {e}")

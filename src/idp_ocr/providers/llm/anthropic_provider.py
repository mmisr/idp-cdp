"""
Anthropic LLM provider for IDP-OCR.

Supports Claude models with vision capabilities.
"""

import base64
import json
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from idp_ocr.provider import LLMProvider, LLMError
from idp_ocr.framework.result import LLMResponse


class AnthropicProvider(LLMProvider):
    """
    LLM provider using Anthropic API.

    Config options:
        api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var)
    """

    def __init__(self, **config):
        super().__init__(**config)
        self._client = None

    def _get_client(self):
        """Lazy initialization of Anthropic client."""
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise ImportError(
                    "Anthropic is not installed. Install with: pip install anthropic"
                )

            api_key = self.config.get("api_key") or os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise LLMError("Anthropic API key not provided")

            self._client = anthropic.Anthropic(api_key=api_key)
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

        # Add images first (Anthropic format)
        if images:
            for img in images:
                b64 = self._encode_image(img)
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": b64,
                    },
                })

        # Add text
        content.append({"type": "text", "text": text})

        return content

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str = "claude-sonnet-4-20250514",
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate completion using Anthropic Claude.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model name (default: claude-sonnet-4-20250514).
            images: Optional images for vision.

        Returns:
            LLMResponse with generated content.
        """
        client = self._get_client()

        # Extract system message if present
        system = None
        processed_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            elif msg["role"] == "user" and images:
                content = self._build_content(msg["content"], images)
                processed_messages.append({"role": "user", "content": content})
                images = None
            else:
                processed_messages.append(msg)

        try:
            response = client.messages.create(
                model=model,
                max_tokens=kwargs.get("max_tokens", 4096),
                system=system or "",
                messages=processed_messages,
            )

            content = ""
            for block in response.content:
                if hasattr(block, "text"):
                    content += block.text

            # Try to parse JSON from response
            parsed = {}
            try:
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
                provider="anthropic",
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                raw=response,
            )

        except Exception as e:
            raise LLMError(f"Anthropic API error: {e}")

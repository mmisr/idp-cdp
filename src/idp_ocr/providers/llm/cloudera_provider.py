"""
Cloudera AI Inference LLM provider for IDP-OCR.

Supports Cloudera AI's model inference endpoint.
"""

import base64
import json
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from idp_ocr.provider import LLMProvider, LLMError
from idp_ocr.framework.result import LLMResponse


class ClouderaProvider(LLMProvider):
    """
    LLM provider using Cloudera AI Inference.

    Config options:
        endpoint: Cloudera AI inference endpoint URL
        api_key: API key (or set CLOUDERA_API_KEY env var)
        project_id: Optional project ID
    """

    def __init__(self, **config):
        super().__init__(**config)
        self._endpoint = config.get("endpoint") or os.environ.get("CLOUDERA_ENDPOINT")
        if not self._endpoint:
            raise LLMError("Cloudera endpoint not provided")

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

        if images:
            for img in images:
                b64 = self._encode_image(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                    },
                })

        content.append({"type": "text", "text": text})

        return content

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str = "default",
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate completion using Cloudera AI.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model name (uses endpoint's default if not specified).
            images: Optional images for vision.

        Returns:
            LLMResponse with generated content.
        """
        try:
            import requests
        except ImportError:
            raise ImportError(
                "requests is not installed. Install with: pip install requests"
            )

        api_key = self.config.get("api_key") or os.environ.get("CLOUDERA_API_KEY")

        # Process messages to include images
        processed_messages = []
        for msg in messages:
            if msg["role"] == "user" and images:
                content = self._build_content(msg["content"], images)
                processed_messages.append({"role": "user", "content": content})
                images = None
            else:
                processed_messages.append(msg)

        headers = {
            "Content-Type": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model if model != "default" else None,
            "messages": processed_messages,
            "max_tokens": kwargs.get("max_tokens", 4096),
            "temperature": kwargs.get("temperature", 0),
        }
        # Remove None values
        payload = {k: v for k, v in payload.items() if v is not None}

        try:
            response = requests.post(
                self._endpoint,
                headers=headers,
                json=payload,
                timeout=kwargs.get("timeout", 120),
            )
            response.raise_for_status()
            data = response.json()

            content = ""
            if "choices" in data:
                content = data["choices"][0].get("message", {}).get("content", "")
            elif "content" in data:
                content = data["content"]
            elif "response" in data:
                content = data["response"]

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

            usage = data.get("usage", {})

            return LLMResponse(
                content=content,
                parsed=parsed,
                model=model,
                provider="cloudera",
                usage={
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                },
                raw=data,
            )

        except requests.RequestException as e:
            raise LLMError(f"Cloudera API error: {e}")

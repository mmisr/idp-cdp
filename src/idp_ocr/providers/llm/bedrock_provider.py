"""
AWS Bedrock LLM provider for IDP-OCR.

Supports Claude and other models via AWS Bedrock.
"""

import base64
import json
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from idp_ocr.provider import LLMProvider, LLMError
from idp_ocr.framework.result import LLMResponse


class BedrockProvider(LLMProvider):
    """
    LLM provider using AWS Bedrock.

    Config options:
        region: AWS region (default: us-east-1)
        profile: AWS profile name (optional)
        access_key_id: AWS access key (or use environment)
        secret_access_key: AWS secret key (or use environment)
    """

    def __init__(self, **config):
        super().__init__(**config)
        self._client = None

    def _get_client(self):
        """Lazy initialization of Bedrock client."""
        if self._client is None:
            try:
                import boto3
            except ImportError:
                raise ImportError(
                    "boto3 is not installed. Install with: pip install boto3"
                )

            region = self.config.get("region", "us-east-1")

            session_kwargs = {}
            if self.config.get("profile"):
                session_kwargs["profile_name"] = self.config["profile"]
            if self.config.get("access_key_id"):
                session_kwargs["aws_access_key_id"] = self.config["access_key_id"]
                session_kwargs["aws_secret_access_key"] = self.config.get(
                    "secret_access_key", ""
                )

            session = boto3.Session(**session_kwargs)
            self._client = session.client(
                "bedrock-runtime",
                region_name=region,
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
        """Build message content with optional images (Anthropic format for Bedrock)."""
        content = []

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

        content.append({"type": "text", "text": text})

        return content

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str = "anthropic.claude-sonnet-4-20250514-v1:0",
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate completion using AWS Bedrock.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model ID (default: anthropic.claude-sonnet-4-20250514-v1:0).
            images: Optional images for vision.

        Returns:
            LLMResponse with generated content.
        """
        client = self._get_client()

        # Extract system message
        system = []
        processed_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system.append({"text": msg["content"]})
            elif msg["role"] == "user" and images:
                content = self._build_content(msg["content"], images)
                processed_messages.append({"role": "user", "content": content})
                images = None
            else:
                if isinstance(msg.get("content"), str):
                    processed_messages.append({
                        "role": msg["role"],
                        "content": [{"text": msg["content"]}],
                    })
                else:
                    processed_messages.append(msg)

        try:
            # Determine if it's Anthropic model
            if "anthropic" in model.lower():
                response = client.converse(
                    modelId=model,
                    messages=processed_messages,
                    system=system if system else None,
                    inferenceConfig={
                        "maxTokens": kwargs.get("max_tokens", 4096),
                        "temperature": kwargs.get("temperature", 0),
                    },
                )

                content = ""
                for block in response.get("output", {}).get("message", {}).get("content", []):
                    if "text" in block:
                        content += block["text"]

                usage = response.get("usage", {})

            else:
                # Generic Bedrock invoke for other models
                body = {
                    "messages": processed_messages,
                    "max_tokens": kwargs.get("max_tokens", 4096),
                }
                if system:
                    body["system"] = system

                response = client.invoke_model(
                    modelId=model,
                    body=json.dumps(body),
                )
                response_body = json.loads(response["body"].read())
                content = response_body.get("content", [{}])[0].get("text", "")
                usage = response_body.get("usage", {})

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
                provider="bedrock",
                usage={
                    "input_tokens": usage.get("inputTokens", 0),
                    "output_tokens": usage.get("outputTokens", 0),
                },
                raw=response,
            )

        except Exception as e:
            raise LLMError(f"Bedrock API error: {e}")

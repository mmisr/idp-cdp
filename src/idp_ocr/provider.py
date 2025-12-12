"""
Base provider classes and factory for IDP-OCR.

This module provides the foundation for OCR and LLM providers,
following the aisuite pattern of auto-discovery and unified interfaces.
"""

import importlib
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type

import numpy as np


class IDPError(Exception):
    """Base exception for IDP-OCR errors."""

    pass


class OCRError(IDPError):
    """Exception for OCR-related errors."""

    pass


class LLMError(IDPError):
    """Exception for LLM-related errors."""

    pass


class OCRProvider(ABC):
    """
    Abstract base class for OCR providers.

    Subclasses must implement the `extract` method to perform
    text extraction from images.
    """

    def __init__(self, **config):
        """
        Initialize the OCR provider.

        Args:
            **config: Provider-specific configuration.
        """
        self.config = config

    @abstractmethod
    def extract(
        self,
        images: List[np.ndarray],
        **kwargs,
    ) -> "OCRResult":
        """
        Extract text from images.

        Args:
            images: List of images as numpy arrays (BGR format).
            **kwargs: Additional provider-specific options.

        Returns:
            OCRResult with extracted text spans.
        """
        raise NotImplementedError


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.

    Subclasses must implement the `complete` method for
    text/vision completions.
    """

    def __init__(self, **config):
        """
        Initialize the LLM provider.

        Args:
            **config: Provider-specific configuration.
        """
        self.config = config

    @abstractmethod
    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> "LLMResponse":
        """
        Generate a completion from the LLM.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model name/ID to use.
            images: Optional images for vision models.
            **kwargs: Additional provider-specific options.

        Returns:
            LLMResponse with generated content.
        """
        raise NotImplementedError


class ProviderFactory:
    """
    Factory for auto-discovering and creating providers.

    Follows aisuite's naming convention:
    - OCR: `<name>_provider.py` in `providers/ocr/`
    - LLM: `<name>_provider.py` in `providers/llm/`

    Provider classes must be named `<Name>Provider`.
    """

    _ocr_providers: Dict[str, Type[OCRProvider]] = {}
    _llm_providers: Dict[str, Type[LLMProvider]] = {}
    _discovered = False

    @classmethod
    def _discover_providers(cls) -> None:
        """Discover all available providers."""
        if cls._discovered:
            return

        providers_dir = os.path.join(os.path.dirname(__file__), "providers")

        # Discover OCR providers
        ocr_dir = os.path.join(providers_dir, "ocr")
        if os.path.exists(ocr_dir):
            cls._discover_in_directory(ocr_dir, "idp_ocr.providers.ocr", cls._ocr_providers, OCRProvider)

        # Discover LLM providers
        llm_dir = os.path.join(providers_dir, "llm")
        if os.path.exists(llm_dir):
            cls._discover_in_directory(llm_dir, "idp_ocr.providers.llm", cls._llm_providers, LLMProvider)

        cls._discovered = True

    @classmethod
    def _discover_in_directory(
        cls,
        directory: str,
        module_prefix: str,
        registry: Dict,
        base_class: Type,
    ) -> None:
        """Discover providers in a directory."""
        for filename in os.listdir(directory):
            if filename.endswith("_provider.py"):
                provider_name = filename[:-12]  # Remove '_provider.py'
                module_name = f"{module_prefix}.{filename[:-3]}"

                try:
                    module = importlib.import_module(module_name)
                    # Look for class named <Name>Provider
                    class_name = f"{provider_name.title().replace('_', '')}Provider"

                    if hasattr(module, class_name):
                        provider_class = getattr(module, class_name)
                        if isinstance(provider_class, type) and issubclass(provider_class, base_class):
                            registry[provider_name] = provider_class
                except ImportError as e:
                    # Provider couldn't be imported (missing dependencies)
                    pass

    @classmethod
    def get_ocr_provider(cls, name: str, **config) -> OCRProvider:
        """
        Get an OCR provider by name.

        Args:
            name: Provider name (e.g., 'paddle', 'tesseract').
            **config: Provider configuration.

        Returns:
            Initialized OCR provider instance.
        """
        cls._discover_providers()

        if name not in cls._ocr_providers:
            available = cls.get_supported_ocr_providers()
            raise ValueError(
                f"Unknown OCR provider: '{name}'. "
                f"Available providers: {available}"
            )

        return cls._ocr_providers[name](**config)

    @classmethod
    def get_llm_provider(cls, name: str, **config) -> LLMProvider:
        """
        Get an LLM provider by name.

        Args:
            name: Provider name (e.g., 'openai', 'anthropic').
            **config: Provider configuration.

        Returns:
            Initialized LLM provider instance.
        """
        cls._discover_providers()

        if name not in cls._llm_providers:
            available = cls.get_supported_llm_providers()
            raise ValueError(
                f"Unknown LLM provider: '{name}'. "
                f"Available providers: {available}"
            )

        return cls._llm_providers[name](**config)

    @classmethod
    def get_supported_ocr_providers(cls) -> List[str]:
        """Get list of available OCR provider names."""
        cls._discover_providers()
        return list(cls._ocr_providers.keys())

    @classmethod
    def get_supported_llm_providers(cls) -> List[str]:
        """Get list of available LLM provider names."""
        cls._discover_providers()
        return list(cls._llm_providers.keys())


# Import result classes here to avoid circular imports
from idp_ocr.framework.result import OCRResult, LLMResponse

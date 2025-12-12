"""
Dummy LLM provider for testing.

Returns mock responses without making actual API calls.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from idp_ocr.provider import LLMProvider
from idp_ocr.framework.result import LLMResponse


class DummyProvider(LLMProvider):
    """
    Dummy LLM provider for testing purposes.

    Returns mock invoice extraction data without API calls.
    """

    def __init__(self, **config):
        super().__init__(**config)

    def complete(
        self,
        messages: List[Dict[str, Any]],
        model: str = "dummy",
        images: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> LLMResponse:
        """Return mock extraction response."""
        # Generate mock invoice data
        mock_data = {
            "invoice_number": "INV-2024-001",
            "invoice_date": "2024-01-15",
            "due_date": "2024-02-15",
            "vendor": {
                "name": "Test Vendor Inc.",
                "address": "123 Test Street, Test City, TC 12345",
            },
            "customer": {
                "name": "Test Customer LLC",
                "address": "456 Customer Ave, Customer City, CC 67890",
            },
            "line_items": [
                {
                    "description": "Product A",
                    "quantity": 2,
                    "unit_price": 100.00,
                    "amount": 200.00,
                },
                {
                    "description": "Service B",
                    "quantity": 1,
                    "unit_price": 150.00,
                    "amount": 150.00,
                },
            ],
            "subtotal": 350.00,
            "tax": 35.00,
            "total": 385.00,
            "currency": "USD",
        }

        return LLMResponse(
            content="Mock extraction completed",
            parsed=mock_data,
            model="dummy",
            provider="dummy",
            usage={"input_tokens": 0, "output_tokens": 0},
            raw=None,
        )

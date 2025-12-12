"""
Schema definitions for structured document extraction.

Provides a flexible schema system that tells the LLM what fields
to extract and how to structure the output.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import json


@dataclass
class Field:
    """
    Definition of a field to extract.

    Attributes:
        name: Field name (key in output JSON).
        description: What this field contains (helps LLM understand).
        field_type: Expected type ("string", "number", "date", "array", "object").
        required: Whether field must be present in output.
        examples: Example values to help LLM.
    """
    name: str
    description: str = ""
    field_type: str = "string"
    required: bool = False
    examples: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "type": self.field_type,
            "required": self.required,
            "examples": self.examples,
        }


@dataclass
class Schema:
    """
    Schema for document extraction.

    Defines what fields to extract and their structure.

    Example:
        schema = Schema(
            name="invoice",
            fields=[
                Field("invoice_number", "Invoice ID", required=True),
                Field("total", "Total amount", field_type="number"),
            ]
        )
    """
    name: str = "document"
    description: str = ""
    fields: List[Field] = field(default_factory=list)
    line_items: Optional[List[Field]] = None  # For table/line item extraction

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "name": self.name,
            "description": self.description,
            "fields": [f.to_dict() for f in self.fields],
        }
        if self.line_items:
            result["line_items"] = [f.to_dict() for f in self.line_items]
        return result

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_prompt(self) -> str:
        """Generate prompt text describing the schema for LLM."""
        lines = [f"Extract the following fields from this {self.name}:"]
        lines.append("")

        for f in self.fields:
            req = " (required)" if f.required else ""
            desc = f": {f.description}" if f.description else ""
            lines.append(f"- {f.name}{req}{desc}")
            if f.examples:
                lines.append(f"  Examples: {', '.join(f.examples)}")

        if self.line_items:
            lines.append("")
            lines.append("Line items (array of objects with these fields):")
            for f in self.line_items:
                desc = f": {f.description}" if f.description else ""
                lines.append(f"- {f.name}{desc}")

        return "\n".join(lines)

    def to_json_template(self) -> str:
        """Generate JSON template showing expected output structure."""
        template: Dict[str, Any] = {}

        for f in self.fields:
            if f.field_type == "number":
                template[f.name] = 0.0
            elif f.field_type == "array":
                template[f.name] = []
            elif f.field_type == "object":
                template[f.name] = {}
            else:
                template[f.name] = ""

        if self.line_items:
            item = {}
            for f in self.line_items:
                if f.field_type == "number":
                    item[f.name] = 0.0
                else:
                    item[f.name] = ""
            template["line_items"] = [item]

        return json.dumps(template, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Schema":
        """Create Schema from dictionary."""
        fields = [
            Field(
                name=f.get("name", ""),
                description=f.get("description", ""),
                field_type=f.get("type", "string"),
                required=f.get("required", False),
                examples=f.get("examples", []),
            )
            for f in data.get("fields", [])
        ]

        line_items = None
        if "line_items" in data:
            line_items = [
                Field(
                    name=f.get("name", ""),
                    description=f.get("description", ""),
                    field_type=f.get("type", "string"),
                    required=f.get("required", False),
                )
                for f in data["line_items"]
            ]

        return cls(
            name=data.get("name", "document"),
            description=data.get("description", ""),
            fields=fields,
            line_items=line_items,
        )


# ============================================================================
# Default Schemas
# ============================================================================

INVOICE_SCHEMA = Schema(
    name="invoice",
    description="Invoice or bill document",
    fields=[
        Field("invoice_number", "Invoice/document number", required=True, examples=["INV-001", "12345"]),
        Field("invoice_date", "Date of invoice", field_type="date", examples=["2024-01-15", "Jan 15, 2024"]),
        Field("due_date", "Payment due date", field_type="date"),
        Field("vendor_name", "Seller/vendor company name", required=True),
        Field("vendor_address", "Vendor address"),
        Field("customer_name", "Buyer/customer name"),
        Field("customer_address", "Customer billing address"),
        Field("subtotal", "Subtotal before tax", field_type="number"),
        Field("tax", "Tax amount", field_type="number"),
        Field("total", "Total amount due", field_type="number", required=True),
        Field("currency", "Currency code", examples=["USD", "EUR", "GBP"]),
    ],
    line_items=[
        Field("description", "Item description"),
        Field("quantity", "Quantity", field_type="number"),
        Field("unit_price", "Price per unit", field_type="number"),
        Field("amount", "Line total", field_type="number"),
    ],
)

RECEIPT_SCHEMA = Schema(
    name="receipt",
    description="Receipt or sales slip",
    fields=[
        Field("store_name", "Store/merchant name", required=True),
        Field("store_address", "Store address"),
        Field("date", "Transaction date", field_type="date"),
        Field("time", "Transaction time"),
        Field("subtotal", "Subtotal before tax", field_type="number"),
        Field("tax", "Tax amount", field_type="number"),
        Field("total", "Total amount", field_type="number", required=True),
        Field("payment_method", "Payment method", examples=["cash", "credit", "debit"]),
        Field("card_last_four", "Last 4 digits of card"),
    ],
    line_items=[
        Field("item", "Item name"),
        Field("quantity", "Quantity", field_type="number"),
        Field("price", "Price", field_type="number"),
    ],
)

FORM_SCHEMA = Schema(
    name="form",
    description="General form document",
    fields=[
        Field("form_title", "Title or name of the form"),
        Field("form_date", "Date on form", field_type="date"),
        Field("form_id", "Form ID or reference number"),
    ],
)

ID_DOCUMENT_SCHEMA = Schema(
    name="id_document",
    description="Identity document (passport, license, ID card)",
    fields=[
        Field("document_type", "Type of ID", examples=["passport", "driver_license", "id_card"]),
        Field("full_name", "Full name", required=True),
        Field("date_of_birth", "Date of birth", field_type="date"),
        Field("document_number", "Document/ID number", required=True),
        Field("issue_date", "Issue date", field_type="date"),
        Field("expiry_date", "Expiry date", field_type="date"),
        Field("issuing_authority", "Issuing country/authority"),
        Field("address", "Address if present"),
    ],
)

BASE_SCHEMA = Schema(
    name="document",
    description="Generic document",
    fields=[
        Field("document_type", "Type of document", required=True),
        Field("title", "Document title or heading"),
        Field("date", "Primary date on document", field_type="date"),
        Field("reference_number", "Any reference/ID number"),
        Field("total_amount", "Total monetary amount if present", field_type="number"),
    ],
)

# Registry of default schemas
DEFAULT_SCHEMAS: Dict[str, Schema] = {
    "invoice": INVOICE_SCHEMA,
    "receipt": RECEIPT_SCHEMA,
    "form": FORM_SCHEMA,
    "id": ID_DOCUMENT_SCHEMA,
    "base": BASE_SCHEMA,
}


def get_schema(name: str) -> Schema:
    """Get a default schema by name."""
    if name not in DEFAULT_SCHEMAS:
        raise ValueError(f"Unknown schema: {name}. Available: {list(DEFAULT_SCHEMAS.keys())}")
    return DEFAULT_SCHEMAS[name]


def list_schemas() -> List[str]:
    """List available default schema names."""
    return list(DEFAULT_SCHEMAS.keys())

"""Pydantic v2 schemas for ExtractFlow order and invoice extraction."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


ValidationStatus = Literal["Verified", "Needs Review", "Math Mismatch"]

ALLOWED_PAYMENT_METHODS: tuple[str, ...] = (
    "COD",
    "Instapay",
    "Vodafone Cash",
    "Card",
    "Unknown",
)

_PAYMENT_SYNONYMS: dict[str, str] = {
    "cod": "COD",
    "cash": "COD",
    "cash on delivery": "COD",
    "الدفع عند الاستلام": "COD",
    "عند الاستلام": "COD",
    "كاش": "COD",
    "دفع عند الاستلام": "COD",
    "instapay": "Instapay",
    "insta pay": "Instapay",
    "انستاباي": "Instapay",
    "انستا باي": "Instapay",
    "vodafone cash": "Vodafone Cash",
    "vf cash": "Vodafone Cash",
    "vfcash": "Vodafone Cash",
    "فودافون كاش": "Vodafone Cash",
    "فودافون": "Vodafone Cash",
    "card": "Card",
    "credit card": "Card",
    "debit card": "Card",
    "visa": "Card",
    "mastercard": "Card",
    "mada": "Card",
    "فيزا": "Card",
    "بطاقة": "Card",
    "بطاقة ائتمان": "Card",
    "مدى": "Card",
    "تحويل بنكي": "Card",
    "unknown": "Unknown",
    "غير محدد": "Unknown",
}


class OrderRecord(BaseModel):
    """Structured representation of a customer chat/WhatsApp order."""

    order_id: str = "ORD-001"
    customer_name: str | None = None
    phone: str | None = None
    city_governorate: str | None = None
    address: str | None = None
    items_summary: str = ""
    total_quantity: int = Field(default=1, ge=0)
    total_amount: float | None = None
    currency: str = "EGP"
    payment_method: str = "Unknown"
    confidence_score: float = Field(default=0.85, ge=0.0, le=1.0)
    notes: str | None = None

    @field_validator("payment_method", mode="before")
    @classmethod
    def _normalize_payment_method(cls, value: object) -> str:
        if value is None:
            return "Unknown"
        raw = str(value).strip()
        if not raw:
            return "Unknown"
        lowered = raw.lower()
        if lowered in _PAYMENT_SYNONYMS:
            return _PAYMENT_SYNONYMS[lowered]
        for allowed in ALLOWED_PAYMENT_METHODS:
            if lowered == allowed.lower():
                return allowed
        for key, normalized in _PAYMENT_SYNONYMS.items():
            if key in lowered:
                return normalized
        return "Unknown"

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency(cls, value: object) -> str:
        if value is None:
            return "EGP"
        raw = str(value).strip().upper()
        if not raw:
            return "EGP"
        currency_map = {
            "جنيه": "EGP",
            "ج.م": "EGP",
            "جم": "EGP",
            "LE": "EGP",
            "L.E": "EGP",
            "ريال": "SAR",
            "ر.س": "SAR",
            "SR": "SAR",
            "درهم": "AED",
            "د.إ": "AED",
            "دولار": "USD",
            "$": "USD",
        }
        return currency_map.get(raw, raw[:10])


class OrderBatchResponse(BaseModel):
    """Batch response wrapper for Gemini Structured Outputs."""

    orders: list[OrderRecord] = Field(default_factory=list)


class LineItem(BaseModel):
    """Single line item on an invoice or receipt."""

    description: str = ""
    quantity: float = Field(default=1.0, ge=0.0)
    unit_price: float = Field(default=0.0, ge=0.0)
    line_total: float = Field(default=0.0, ge=0.0)


class InvoiceExtractionSchema(BaseModel):
    """Gemini-compatible structured schema for invoice extraction."""

    vendor_name: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    currency: str = "EGP"
    subtotal: float = 0.0
    tax_amount: float = 0.0
    grand_total: float = 0.0
    confidence_score: float = Field(default=0.9, ge=0.0, le=1.0)
    line_items: list[LineItem] = Field(default_factory=list)

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_invoice_currency(cls, value: object) -> str:
        if value is None:
            return "EGP"
        raw = str(value).strip().upper()
        if not raw:
            return "EGP"
        currency_map = {
            "جنيه": "EGP",
            "ج.م": "EGP",
            "LE": "EGP",
            "ريال": "SAR",
            "ر.س": "SAR",
            "SR": "SAR",
            "درهم": "AED",
            "$": "USD",
        }
        return currency_map.get(raw, raw[:10])


class InvoiceRecord(InvoiceExtractionSchema):
    """Extracted invoice record including source filename metadata."""

    source_file: str | None = None


class ValidatedOrder(BaseModel):
    """OrderRecord paired with validation status and flagged issues."""

    record: OrderRecord
    status: ValidationStatus
    issues: list[str] = Field(default_factory=list)


class ValidatedInvoice(BaseModel):
    """InvoiceRecord paired with math audit deltas, status, and flagged issues."""

    record: InvoiceRecord
    status: ValidationStatus
    issues: list[str] = Field(default_factory=list)
    line_items_sum: float = 0.0
    subtotal_delta: float = 0.0
    grand_total_delta: float = 0.0

"""Validation, phone normalization, and math reconciliation engine."""

from __future__ import annotations

import re
from collections import Counter

from src.schemas import (
    InvoiceRecord,
    OrderRecord,
    ValidatedInvoice,
    ValidatedOrder,
    ValidationStatus,
)

_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

_AMBIGUOUS_ADDRESS_MARKERS: tuple[str, ...] = (
    "?",
    "؟",
    "غير محدد",
    "غير واضح",
    "قريب من",
    "جنب المسجد",
    "عند المحطة",
    "tbd",
    "unknown",
    "n/a",
)


def to_ascii_digits(text: str) -> str:
    """Convert Arabic-Indic and Eastern Arabic numerals into ASCII digits."""
    return text.translate(_DIGIT_TRANSLATION)


def normalize_phone(phone: str | None) -> str | None:
    """Normalize MENA and international phone strings into clean canonical form."""
    if phone is None:
        return None
    cleaned = to_ascii_digits(str(phone)).strip()
    if not cleaned:
        return None

    has_plus = cleaned.startswith("+")
    cleaned = re.sub(r"[\s\-\(\)/\.\u200e\u200f]+", "", cleaned)
    if not cleaned:
        return None

    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    elif has_plus and not cleaned.startswith("+"):
        cleaned = "+" + cleaned

    digits_only = cleaned[1:] if cleaned.startswith("+") else cleaned
    if not digits_only or not digits_only.isdigit():
        return cleaned

    if cleaned.startswith("+"):
        return "+" + digits_only

    # Egyptian 11-digit mobile: 010/011/012/015 + 8 digits
    if re.fullmatch(r"01[0125]\d{8}", digits_only):
        return "+20" + digits_only[1:]
    # Egyptian 10-digit mobile without leading 0: 10/11/12/15 + 8 digits
    if re.fullmatch(r"1[0125]\d{8}", digits_only):
        return "+20" + digits_only
    # Saudi 10-digit mobile: 05 + 8 digits
    if re.fullmatch(r"05\d{8}", digits_only):
        return "+966" + digits_only[1:]
    # Egyptian 12-digit with country code 201...
    if re.fullmatch(r"201[0125]\d{8}", digits_only):
        return "+" + digits_only
    # Saudi 12-digit with country code 9665...
    if re.fullmatch(r"9665\d{8}", digits_only):
        return "+" + digits_only
    # UAE 12-digit with country code 9715...
    if re.fullmatch(r"9715\d{8}", digits_only):
        return "+" + digits_only

    return digits_only


def is_valid_phone(phone: str | None) -> bool:
    """Validate normalized phone number against MENA and E.164 patterns."""
    normalized = normalize_phone(phone)
    if not normalized:
        return False

    digits = normalized[1:] if normalized.startswith("+") else normalized
    if not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False

    if normalized.startswith("+20"):
        return bool(re.fullmatch(r"\+20(10|11|12|15)\d{8}", normalized))
    if normalized.startswith("+966"):
        return bool(re.fullmatch(r"\+9665\d{8}", normalized))
    if normalized.startswith("+971"):
        return bool(re.fullmatch(r"\+9715\d{8}", normalized))

    return bool(re.fullmatch(r"\+?\d{10,15}", normalized))


def is_ambiguous_address(address: str | None) -> bool:
    """Check whether a non-empty delivery address is too vague or incomplete."""
    if address is None:
        return False
    stripped = address.strip()
    if not stripped:
        return False
    if len(stripped) < 8:
        return True
    lowered = stripped.lower()
    for marker in _AMBIGUOUS_ADDRESS_MARKERS:
        if marker in lowered:
            return True
    return False


def validate_order(order: OrderRecord) -> ValidatedOrder:
    """Validate an extracted order record for missing or malformed fields."""
    normalized_phone = normalize_phone(order.phone)
    updated_order = order.model_copy(update={"phone": normalized_phone})

    issues: list[str] = []

    if not updated_order.customer_name or not updated_order.customer_name.strip():
        issues.append("Missing customer name")

    if not updated_order.phone:
        issues.append("Missing phone number")
    elif not is_valid_phone(updated_order.phone):
        issues.append("Invalid phone format")

    if not updated_order.address or not updated_order.address.strip():
        issues.append("Missing delivery address")
    elif is_ambiguous_address(updated_order.address):
        issues.append("Ambiguous or incomplete delivery address")

    if updated_order.total_amount is None or updated_order.total_amount <= 0:
        issues.append("Missing or invalid total amount")

    if updated_order.confidence_score < 0.70:
        issues.append("Low extraction confidence")

    status: ValidationStatus = "Needs Review" if issues else "Verified"
    return ValidatedOrder(record=updated_order, status=status, issues=issues)


def validate_orders(orders: list[OrderRecord]) -> list[ValidatedOrder]:
    """Validate a batch of extracted orders."""
    return [validate_order(order) for order in orders]


def validate_invoice(
    invoice: InvoiceRecord,
    tolerance: float = 0.01,
) -> ValidatedInvoice:
    """Reconcile invoice line items, subtotal, tax, and grand total."""
    line_items_sum = round(sum(item.line_total for item in invoice.line_items), 2)
    subtotal_delta = 0.0
    expected_grand = round(invoice.subtotal + invoice.tax_amount, 2)
    grand_total_delta = round(invoice.grand_total - expected_grand, 2)

    math_issues: list[str] = []
    review_issues: list[str] = []

    for idx, item in enumerate(invoice.line_items, start=1):
        expected_line = round(item.quantity * item.unit_price, 2)
        line_delta = round(item.line_total - expected_line, 2)
        if abs(line_delta) > tolerance:
            label = item.description.strip() or f"Line #{idx}"
            math_issues.append(
                f"Line item '{label}' qty*unit ({expected_line:.2f}) != "
                f"line_total ({item.line_total:.2f}); delta: {line_delta:+.2f}"
            )

    if invoice.line_items:
        subtotal_delta = round(invoice.subtotal - line_items_sum, 2)
        if abs(subtotal_delta) > tolerance:
            math_issues.append(
                f"Line items sum ({line_items_sum:.2f}) != subtotal "
                f"({invoice.subtotal:.2f}); delta: {subtotal_delta:+.2f}"
            )

    if abs(grand_total_delta) > tolerance:
        math_issues.append(
            f"Subtotal + tax ({expected_grand:.2f}) != grand total "
            f"({invoice.grand_total:.2f}); delta: {grand_total_delta:+.2f}"
        )

    if not invoice.vendor_name or not invoice.vendor_name.strip():
        review_issues.append("Missing vendor name")
    if not invoice.invoice_number or not invoice.invoice_number.strip():
        review_issues.append("Missing invoice number")
    if not invoice.invoice_date or not invoice.invoice_date.strip():
        review_issues.append("Missing invoice date")
    if not invoice.line_items:
        review_issues.append("No line items extracted")
    if invoice.confidence_score < 0.70:
        review_issues.append("Low extraction confidence")

    all_issues = math_issues + review_issues
    if math_issues:
        status: ValidationStatus = "Math Mismatch"
    elif review_issues:
        status = "Needs Review"
    else:
        status = "Verified"

    return ValidatedInvoice(
        record=invoice,
        status=status,
        issues=all_issues,
        line_items_sum=line_items_sum,
        subtotal_delta=subtotal_delta,
        grand_total_delta=grand_total_delta,
    )


def validate_invoices(
    invoices: list[InvoiceRecord],
    tolerance: float = 0.01,
) -> list[ValidatedInvoice]:
    """Validate a batch of extracted invoices."""
    return [validate_invoice(inv, tolerance=tolerance) for inv in invoices]


def summarize_kpis(
    items: list[ValidatedOrder] | list[ValidatedInvoice],
) -> dict[str, object]:
    """Compute top-level KPI metrics across validated orders or invoices."""
    total_records = len(items)
    verified_count = sum(1 for item in items if item.status == "Verified")
    math_mismatch_count = sum(1 for item in items if item.status == "Math Mismatch")
    needs_review_count = total_records - verified_count

    currency_totals: dict[str, float] = {}
    currency_counts: Counter[str] = Counter()

    for item in items:
        rec = item.record
        currency = (rec.currency or "EGP").upper()
        if isinstance(rec, OrderRecord):
            amount = rec.total_amount or 0.0
        else:
            amount = rec.grand_total or 0.0
        currency_totals[currency] = round(currency_totals.get(currency, 0.0) + amount, 2)
        currency_counts[currency] += 1

    if currency_counts:
        primary_currency = currency_counts.most_common(1)[0][0]
    else:
        primary_currency = "EGP"

    total_value = round(sum(currency_totals.values()), 2)

    return {
        "total_records": total_records,
        "verified_count": verified_count,
        "needs_review_count": needs_review_count,
        "math_mismatch_count": math_mismatch_count,
        "total_value": total_value,
        "primary_currency": primary_currency,
        "currency_totals": currency_totals,
    }

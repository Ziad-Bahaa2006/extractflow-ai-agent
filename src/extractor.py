"""Gemini 2.5 Flash structured extraction engine and deterministic Demo Mode fallback."""

from __future__ import annotations

import io
import re

from google import genai
from google.genai import types
import pdfplumber
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader

from src.samples import SAMPLE_INVOICE_GROUND_TRUTH, match_sample_order
from src.schemas import (
    InvoiceExtractionSchema,
    InvoiceRecord,
    LineItem,
    OrderBatchResponse,
    OrderRecord,
)
from src.validator import normalize_phone, to_ascii_digits

GEMINI_MODEL = "gemini-2.5-flash"


class ExtractionError(Exception):
    """Raised when document parsing or AI extraction fails gracefully."""


_CITY_KEYWORDS: list[tuple[str, str]] = [
    ("القاهرة", "Cairo"),
    ("مدينة نصر", "Cairo / مدينة نصر"),
    ("المعادي", "Cairo / المعادي"),
    ("التجمع", "Cairo / التجمع"),
    ("cairo", "Cairo"),
    ("nasr city", "Cairo / Nasr City"),
    ("maadi", "Cairo / Maadi"),
    ("الجيزة", "Giza"),
    ("الدقي", "Giza / الدقي"),
    ("المهندسين", "Giza / المهندسين"),
    ("giza", "Giza"),
    ("dokki", "Giza / Dokki"),
    ("الاسكندرية", "Alexandria"),
    ("الإسكندرية", "Alexandria"),
    ("سموحة", "Alexandria / سموحة"),
    ("alexandria", "Alexandria"),
    ("smouha", "Alexandria / Smouha"),
    ("المنصورة", "Mansoura"),
    ("mansoura", "Mansoura"),
    ("طنطا", "Tanta"),
    ("tanta", "Tanta"),
    ("الرياض", "Riyadh"),
    ("riyadh", "Riyadh"),
    ("جدة", "Jeddah"),
    ("jeddah", "Jeddah"),
    ("دبي", "Dubai"),
    ("dubai", "Dubai"),
]


def split_order_messages(raw_text: str) -> list[str]:
    """Split raw chat paste into individual order blocks by '---' or blank lines."""
    if not raw_text or not raw_text.strip():
        return []

    normalized = raw_text.replace("\r\n", "\n").strip()
    if re.search(r"(?m)^\s*-{3,}\s*$", normalized):
        raw_chunks = re.split(r"(?m)^\s*-{3,}\s*$", normalized)
    else:
        raw_chunks = re.split(r"\n\s*\n+", normalized)

    return [chunk.strip() for chunk in raw_chunks if chunk.strip()]


def _heuristic_parse_order(chunk: str, order_id: str) -> OrderRecord:
    """Parse a custom Arabic, Franco, or English order message without an API key."""
    ascii_chunk = to_ascii_digits(chunk)
    lines = [line.strip() for line in ascii_chunk.splitlines() if line.strip()]

    # Customer name extraction
    customer_name: str | None = None
    name_match = re.search(
        r"(?:الاسم|باسم|العميل|name|customer)\s*[:\-]?\s*([^\n\r,]+)",
        ascii_chunk,
        flags=re.IGNORECASE,
    )
    if name_match:
        customer_name = name_match.group(1).strip()

    # Phone extraction (Egyptian, Saudi, UAE, or generic 10-15 digit phone)
    phone: str | None = None
    phone_match = re.search(
        r"(\+?\d[\d\-\s\(\)]{8,16}\d)",
        ascii_chunk,
    )
    if phone_match:
        candidate = normalize_phone(phone_match.group(1))
        if candidate and sum(ch.isdigit() for ch in candidate) >= 10:
            phone = candidate

    # City / Governorate detection
    city_governorate: str | None = None
    lowered = ascii_chunk.lower()
    for keyword, label in _CITY_KEYWORDS:
        if keyword in lowered:
            city_governorate = label
            break

    # Address extraction
    address: str | None = None
    addr_match = re.search(
        r"(?:العنوان|address|location|توصيل)\s*[:\-]?\s*([^\n\r]+)",
        ascii_chunk,
        flags=re.IGNORECASE,
    )
    if addr_match:
        address = addr_match.group(1).strip()
    else:
        for line in lines:
            if any(kw in line.lower() for kw, _ in _CITY_KEYWORDS):
                address = line
                break

    # Currency detection
    currency = "EGP"
    if any(tok in lowered for tok in ("sar", "sr", "ريال", "ر.س")):
        currency = "SAR"
    elif any(tok in lowered for tok in ("aed", "درهم", "د.إ")):
        currency = "AED"
    elif any(tok in lowered for tok in ("usd", "$", "دولار")):
        currency = "USD"

    # Total amount extraction
    total_amount: float | None = None
    amount_match = re.search(
        r"(?:الإجمالي|الاجمالي|المبلغ|السعر|الحساب|total|amount|price)\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        ascii_chunk,
        flags=re.IGNORECASE,
    )
    if not amount_match:
        amount_match = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:egp|le|l\.e|sar|usd|aed|جنيه|ج|ريال|درهم|دولار)",
            ascii_chunk,
            flags=re.IGNORECASE,
        )
    if amount_match:
        try:
            total_amount = float(amount_match.group(1))
        except ValueError:
            total_amount = None

    # Payment method detection
    payment_method = "Unknown"
    if any(tok in lowered for tok in ("instapay", "انستا", "انستاباي")):
        payment_method = "Instapay"
    elif any(tok in lowered for tok in ("vodafone", "فودافون", "vf cash")):
        payment_method = "Vodafone Cash"
    elif any(tok in lowered for tok in ("card", "visa", "mastercard", "mada", "فيزا", "بطاقة", "مدى")):
        payment_method = "Card"
    elif any(tok in lowered for tok in ("cod", "cash", "عند الاستلام", "كاش")):
        payment_method = "COD"

    # Items & quantity heuristic
    items_match = re.search(
        r"(?:المطلوب|المنتجات|items|order)\s*[:\-]?\s*([^\n\r]+)",
        ascii_chunk,
        flags=re.IGNORECASE,
    )
    if items_match:
        items_summary = items_match.group(1).strip()
    else:
        items_summary = lines[0][:120] if lines else "Custom order items"

    qty_matches = re.findall(r"(?:^|\s)(\d{1,2})\s*[xX×]?", items_summary)
    if qty_matches:
        total_quantity = max(1, sum(int(q) for q in qty_matches))
    else:
        total_quantity = 1

    present_fields = sum(
        1 for val in (customer_name, phone, address, total_amount) if val is not None
    )
    confidence = round(0.55 + (present_fields * 0.08), 2)

    return OrderRecord(
        order_id=order_id,
        customer_name=customer_name,
        phone=phone,
        city_governorate=city_governorate,
        address=address,
        items_summary=items_summary,
        total_quantity=total_quantity,
        total_amount=total_amount,
        currency=currency,
        payment_method=payment_method,
        confidence_score=min(confidence, 0.90),
        notes="Extracted via Demo Mode heuristic parser",
    )


def extract_orders_demo(raw_text: str) -> list[OrderRecord]:
    """Extract WhatsApp/chat orders using built-in ground truth and heuristic fallback."""
    chunks = split_order_messages(raw_text)
    if not chunks:
        return []

    results: list[OrderRecord] = []
    for index, chunk in enumerate(chunks, start=1):
        order_id = f"ORD-{index:03d}"
        sample_match = match_sample_order(chunk)
        if sample_match is not None:
            results.append(sample_match.model_copy(update={"order_id": order_id}))
        else:
            results.append(_heuristic_parse_order(chunk, order_id=order_id))
    return results


def extract_orders_live(raw_text: str, api_key: str) -> list[OrderRecord]:
    """Extract structured orders from messy chat text using Gemini 2.5 Flash."""
    chunks = split_order_messages(raw_text)
    if not chunks:
        return []

    prompt = (
        "You are an expert MENA e-commerce operations data extractor. "
        "Extract every distinct customer order from the text below into structured records. "
        "Messages may contain Egyptian Arabic, Gulf Arabic, Franco-Arabic, or English, "
        "and may use Arabic-Indic numerals.\n"
        "Rules:\n"
        "1. Preserve Arabic names, cities, and addresses accurately.\n"
        "2. Do NOT fabricate or guess missing phone numbers, addresses, or total amounts. "
        "Return null when a field is missing.\n"
        "3. Map payment_method strictly to one of: COD, Instapay, Vodafone Cash, Card, Unknown.\n"
        "4. Normalize currency codes (e.g., EGP, SAR, AED, USD).\n"
        "5. Provide a realistic confidence_score between 0.0 and 1.0.\n\n"
        f"INPUT MESSAGES:\n{raw_text}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=OrderBatchResponse,
                temperature=0.1,
            ),
        )
    except Exception as exc:
        raise ExtractionError(f"Gemini API request failed: {exc}") from exc

    parsed = getattr(response, "parsed", None)
    if parsed is None:
        raw_json = getattr(response, "text", None)
        if not raw_json:
            raise ExtractionError("Gemini returned an empty response for order extraction.")
        try:
            parsed = OrderBatchResponse.model_validate_json(raw_json)
        except Exception as exc:
            raise ExtractionError(f"Failed to parse Gemini JSON output: {exc}") from exc

    orders: list[OrderRecord] = []
    for index, order in enumerate(parsed.orders, start=1):
        orders.append(order.model_copy(update={"order_id": f"ORD-{index:03d}"}))
    return orders


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF using pdfplumber with pypdf fallback."""
    if not file_bytes:
        raise ExtractionError("Uploaded PDF file is empty.")

    collected_pages: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    collected_pages.append(text.strip())
    except Exception:
        collected_pages = []

    if collected_pages:
        return "\n\n".join(collected_pages)

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                collected_pages.append(text.strip())
    except Exception as exc:
        raise ExtractionError(f"Could not read PDF document: {exc}") from exc

    return "\n\n".join(collected_pages)


def _validate_image_bytes(file_bytes: bytes, filename: str) -> None:
    """Verify uploaded image bytes are valid and readable via Pillow."""
    if not file_bytes:
        raise ExtractionError(f"Image file '{filename}' is empty.")
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ExtractionError(f"Corrupted or unsupported image '{filename}': {exc}") from exc


def _heuristic_parse_invoice_text(text: str, filename: str) -> InvoiceRecord:
    """Best-effort regex parser for text-based PDF invoices in Demo Mode."""
    ascii_text = to_ascii_digits(text)
    lines = [line.strip() for line in ascii_text.splitlines() if line.strip()]

    vendor_name = lines[0][:100] if lines else None
    inv_num_match = re.search(
        r"(?:invoice\s*(?:no|number|#)|رقم\s*الفاتورة)\s*[:#\-]?\s*([A-Z0-9\-/]+)",
        ascii_text,
        flags=re.IGNORECASE,
    )
    date_match = re.search(
        r"(\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})",
        ascii_text,
    )

    def _find_amount(pattern: str) -> float:
        m = re.search(pattern, ascii_text, flags=re.IGNORECASE)
        if not m:
            return 0.0
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            return 0.0

    subtotal = _find_amount(r"(?:subtotal|sub-total|المجموع الفرعي)\s*[:\-]?\s*(?:[A-Z]{3}\s*)?([\d,]+\.\d{2}|\d+)")
    tax_amount = _find_amount(r"(?:tax|vat|الضريبة)\s*[:\-]?\s*(?:[A-Z]{3}\s*)?([\d,]+\.\d{2}|\d+)")
    grand_total = _find_amount(r"(?:grand\s*total|total\s*due|الإجمالي النهائي|الإجمالي)\s*[:\-]?\s*(?:[A-Z]{3}\s*)?([\d,]+\.\d{2}|\d+)")

    currency = "EGP"
    lowered = ascii_text.lower()
    if "sar" in lowered or "ريال" in lowered:
        currency = "SAR"
    elif "usd" in lowered or "$" in lowered:
        currency = "USD"
    elif "aed" in lowered:
        currency = "AED"

    items: list[LineItem] = []
    if grand_total > 0 and subtotal == 0.0:
        subtotal = round(grand_total - tax_amount, 2)
    if subtotal > 0:
        items.append(
            LineItem(
                description="Extracted PDF Invoice Summary Item",
                quantity=1.0,
                unit_price=subtotal,
                line_total=subtotal,
            )
        )

    return InvoiceRecord(
        source_file=filename,
        vendor_name=vendor_name,
        invoice_number=inv_num_match.group(1) if inv_num_match else None,
        invoice_date=date_match.group(1) if date_match else None,
        currency=currency,
        subtotal=subtotal,
        tax_amount=tax_amount,
        grand_total=grand_total,
        confidence_score=0.65 if grand_total > 0 else 0.45,
        line_items=items,
    )


def extract_invoices_demo(files: list[tuple[str, str, bytes]]) -> list[InvoiceRecord]:
    """Extract invoices in Demo Mode using sample ground truth and PDF text heuristics."""
    records: list[InvoiceRecord] = []
    for filename, mime_type, file_bytes in files:
        if filename in SAMPLE_INVOICE_GROUND_TRUTH:
            records.append(SAMPLE_INVOICE_GROUND_TRUTH[filename].model_copy(deep=True))
            continue

        is_pdf = mime_type == "application/pdf" or filename.lower().endswith(".pdf")
        if is_pdf:
            pdf_text = extract_text_from_pdf(file_bytes)
            records.append(_heuristic_parse_invoice_text(pdf_text, filename))
        else:
            _validate_image_bytes(file_bytes, filename)
            records.append(
                InvoiceRecord(
                    source_file=filename,
                    vendor_name=f"{filename} (Demo Mode - Add API Key for OCR)",
                    invoice_number=None,
                    invoice_date=None,
                    currency="EGP",
                    subtotal=0.0,
                    tax_amount=0.0,
                    grand_total=0.0,
                    confidence_score=0.35,
                    line_items=[],
                )
            )
    return records


def extract_invoices_live(
    files: list[tuple[str, str, bytes]],
    api_key: str,
) -> list[InvoiceRecord]:
    """Extract structured invoice data from PDFs and images using Gemini 2.5 Flash."""
    client = genai.Client(api_key=api_key)
    records: list[InvoiceRecord] = []

    base_prompt = (
        "Extract the invoice header fields and all line items from the attached document. "
        "Supports Arabic, English, and bilingual invoices.\n"
        "CRITICAL AUDIT RULE: Transcribe the EXACT printed numbers for line_total, subtotal, "
        "tax_amount, and grand_total as written on the invoice. Do NOT fix or recalculate "
        "arithmetic mismatches, because downstream auditing relies on seeing the printed totals."
    )

    for filename, mime_type, file_bytes in files:
        is_pdf = mime_type == "application/pdf" or filename.lower().endswith(".pdf")
        normalized_mime = mime_type
        if is_pdf:
            normalized_mime = "application/pdf"
            extracted_pdf_text = extract_text_from_pdf(file_bytes)
            prompt_text = base_prompt
            if extracted_pdf_text.strip():
                prompt_text = f"{base_prompt}\n\nEXTRACTED PDF TEXT:\n{extracted_pdf_text[:8000]}"
        else:
            _validate_image_bytes(file_bytes, filename)
            if not normalized_mime or not normalized_mime.startswith("image/"):
                normalized_mime = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png"
            prompt_text = base_prompt

        contents: list[object] = [
            types.Part.from_bytes(data=file_bytes, mime_type=normalized_mime),
            prompt_text,
        ]

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=InvoiceExtractionSchema,
                    temperature=0.1,
                ),
            )
        except Exception as exc:
            raise ExtractionError(
                f"Gemini API request failed for '{filename}': {exc}"
            ) from exc

        parsed = getattr(response, "parsed", None)
        if parsed is None:
            raw_json = getattr(response, "text", None)
            if not raw_json:
                raise ExtractionError(
                    f"Gemini returned an empty response for '{filename}'."
                )
            try:
                parsed = InvoiceExtractionSchema.model_validate_json(raw_json)
            except Exception as exc:
                raise ExtractionError(
                    f"Failed to parse Gemini JSON for '{filename}': {exc}"
                ) from exc

        records.append(
            InvoiceRecord(
                source_file=filename,
                **parsed.model_dump(),
            )
        )

    return records

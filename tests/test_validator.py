"""Unit tests for validation, phone normalization, math auditing, and exports."""

from __future__ import annotations

import io
import json

import openpyxl

from src.exporter import (
    export_csv,
    export_invoices_excel,
    export_json,
    export_orders_excel,
    orders_to_dataframe,
)
from src.extractor import extract_invoices_demo, extract_orders_demo
from src.samples import get_sample_invoices, get_sample_orders_text
from src.schemas import InvoiceRecord, LineItem, OrderRecord
from src.validator import (
    is_valid_phone,
    normalize_phone,
    summarize_kpis,
    to_ascii_digits,
    validate_invoice,
    validate_invoices,
    validate_order,
    validate_orders,
)


def test_arabic_digit_conversion_and_phone_normalization() -> None:
    assert to_ascii_digits("٠١١٢٢٣٣٤٤٥٥") == "01122334455"
    assert normalize_phone("٠١١٢٢٣٣٤٤٥٥") == "+201122334455"
    assert normalize_phone("010-1234-5678") == "+201012345678"
    assert normalize_phone("0020 129 876 5432") == "+201298765432"
    assert normalize_phone("055 432 1987") == "+966554321987"
    assert normalize_phone("   ") is None


def test_phone_validation_rules() -> None:
    assert is_valid_phone("01012345678") is True
    assert is_valid_phone("+966554321987") is True
    assert is_valid_phone("12345") is False
    assert is_valid_phone("00000000000") is False
    assert is_valid_phone(None) is False


def test_order_validation_flags_missing_and_ambiguous_fields() -> None:
    clean_order = OrderRecord(
        order_id="ORD-001",
        customer_name="كريم محمود",
        phone="01012345678",
        city_governorate="Cairo",
        address="14 Abbas El Akkad St, Nasr City, Cairo",
        items_summary="2x T-Shirt",
        total_quantity=2,
        total_amount=900.0,
        currency="EGP",
        payment_method="انستا باي",
        confidence_score=0.95,
    )
    validated_clean = validate_order(clean_order)
    assert validated_clean.status == "Verified"
    assert validated_clean.issues == []
    assert validated_clean.record.phone == "+201012345678"
    assert validated_clean.record.payment_method == "Instapay"

    missing_phone_order = OrderRecord(
        order_id="ORD-002",
        customer_name="مصطفى عادل",
        phone=None,
        address="شارع المشاية السفلية برج النيل الدور 4، المنصورة",
        items_summary="2x Olive Oil",
        total_quantity=2,
        total_amount=760.0,
        currency="EGP",
        payment_method="COD",
        confidence_score=0.90,
    )
    validated_missing = validate_order(missing_phone_order)
    assert validated_missing.status == "Needs Review"
    assert "Missing phone number" in validated_missing.issues

    ambiguous_order = OrderRecord(
        order_id="ORD-003",
        customer_name="ياسمين طارق",
        phone="01555667788",
        address="طنطا جنب المسجد الكبير؟",
        items_summary="1x Smart Watch",
        total_quantity=1,
        total_amount=1850.0,
        currency="EGP",
        payment_method="COD",
        confidence_score=0.85,
    )
    validated_ambiguous = validate_order(ambiguous_order)
    assert validated_ambiguous.status == "Needs Review"
    assert "Ambiguous or incomplete delivery address" in validated_ambiguous.issues


def test_sample_orders_demo_pipeline() -> None:
    raw_text = get_sample_orders_text()
    extracted = extract_orders_demo(raw_text)
    assert len(extracted) == 6

    validated = validate_orders(extracted)
    kpis = summarize_kpis(validated)
    assert kpis["total_records"] == 6
    assert kpis["verified_count"] == 4
    assert kpis["needs_review_count"] == 2


def test_invoice_math_reconciliation_and_tolerance() -> None:
    clean_invoice = InvoiceRecord(
        source_file="clean.png",
        vendor_name="NileTech Solutions",
        invoice_number="INV-100",
        invoice_date="2026-11-20",
        currency="EGP",
        subtotal=300.01,
        tax_amount=42.0,
        grand_total=342.01,
        confidence_score=0.97,
        line_items=[
            LineItem(description="Item A", quantity=2, unit_price=100.0, line_total=200.0),
            LineItem(description="Item B", quantity=1, unit_price=100.0, line_total=100.0),
        ],
    )
    val_clean = validate_invoice(clean_invoice, tolerance=0.01)
    assert val_clean.status == "Verified"
    assert abs(val_clean.subtotal_delta) <= 0.01
    assert abs(val_clean.grand_total_delta) <= 0.01

    mismatch_invoice = InvoiceRecord(
        source_file="mismatch.png",
        vendor_name="Delta Freight",
        invoice_number="INV-200",
        invoice_date="2026-11-22",
        currency="USD",
        subtotal=1450.0,
        tax_amount=145.0,
        grand_total=1645.0,
        confidence_score=0.95,
        line_items=[
            LineItem(description="Air Cargo", quantity=1, unit_price=850.0, line_total=850.0),
            LineItem(description="Customs", quantity=1, unit_price=350.0, line_total=350.0),
            LineItem(description="Delivery", quantity=5, unit_price=50.0, line_total=250.0),
        ],
    )
    val_mismatch = validate_invoice(mismatch_invoice, tolerance=0.01)
    assert val_mismatch.status == "Math Mismatch"
    assert val_mismatch.grand_total_delta == 50.0
    assert any("+50.00" in issue for issue in val_mismatch.issues)

    line_error_invoice = InvoiceRecord(
        source_file="line_err.png",
        vendor_name="Vendor X",
        invoice_number="INV-300",
        invoice_date="2026-11-25",
        currency="EGP",
        subtotal=500.0,
        tax_amount=0.0,
        grand_total=500.0,
        confidence_score=0.95,
        line_items=[
            LineItem(description="Widget", quantity=3, unit_price=100.0, line_total=500.0),
        ],
    )
    val_line_err = validate_invoice(line_error_invoice, tolerance=0.01)
    assert val_line_err.status == "Math Mismatch"
    assert any("qty*unit" in issue for issue in val_line_err.issues)


def test_sample_invoices_demo_pipeline() -> None:
    sample_files = get_sample_invoices()
    assert len(sample_files) == 3

    files_payload = [(f.name, f.mime_type, f.data) for f in sample_files]
    extracted = extract_invoices_demo(files_payload)
    validated = validate_invoices(extracted)

    kpis = summarize_kpis(validated)
    assert kpis["total_records"] == 3
    assert kpis["verified_count"] == 2
    assert kpis["math_mismatch_count"] == 1
    assert kpis["needs_review_count"] == 1


def test_exporters_preserve_arabic_and_multi_sheet_excel() -> None:
    orders = validate_orders(extract_orders_demo(get_sample_orders_text()))
    df_orders = orders_to_dataframe(orders)

    utf8_sig_bytes = export_csv(df_orders, encoding="utf-8-sig")
    assert utf8_sig_bytes.startswith(b"\xef\xbb\xbf")
    assert "كريم محمود" in utf8_sig_bytes.decode("utf-8-sig")

    win1256_bytes = export_csv(df_orders, encoding="Windows-1256")
    assert "كريم محمود" in win1256_bytes.decode("cp1256")

    json_bytes = export_json([o.record.model_dump() for o in orders])
    decoded_json = json.loads(json_bytes.decode("utf-8"))
    assert decoded_json[0]["customer_name"] == "كريم محمود"

    xlsx_orders = export_orders_excel(orders)
    wb_orders = openpyxl.load_workbook(io.BytesIO(xlsx_orders))
    assert wb_orders.sheetnames == ["Orders"]

    sample_files = [(f.name, f.mime_type, f.data) for f in get_sample_invoices()]
    invoices = validate_invoices(extract_invoices_demo(sample_files))
    xlsx_invoices = export_invoices_excel(invoices)
    wb_invoices = openpyxl.load_workbook(io.BytesIO(xlsx_invoices))
    assert wb_invoices.sheetnames == ["Invoices", "Line Items"]

"""Styled Excel (.xlsx), Arabic-safe CSV, and JSON export builders."""

from __future__ import annotations

import io
import json

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.schemas import ValidatedInvoice, ValidatedOrder

_HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_BODY_FONT = Font(name="Calibri", size=10, color="0F172A")

_VERIFIED_FILL = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
_VERIFIED_FONT = Font(name="Calibri", size=10, bold=True, color="166534")

_REVIEW_ROW_FILL = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
_REVIEW_FONT = Font(name="Calibri", size=10, bold=True, color="92400E")

_MISMATCH_ROW_FILL = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
_MISMATCH_FONT = Font(name="Calibri", size=10, bold=True, color="991B1B")

_THIN_BORDER = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0"),
)


def orders_to_dataframe(validated_orders: list[ValidatedOrder]) -> pd.DataFrame:
    """Convert validated orders into an analysis-ready DataFrame."""
    rows: list[dict[str, object]] = []
    for item in validated_orders:
        rec = item.record
        rows.append(
            {
                "Order ID": rec.order_id,
                "Status": item.status,
                "Customer Name": rec.customer_name or "",
                "Phone": rec.phone or "",
                "City / Governorate": rec.city_governorate or "",
                "Address": rec.address or "",
                "Items Summary": rec.items_summary,
                "Qty": rec.total_quantity,
                "Total Amount": rec.total_amount if rec.total_amount is not None else 0.0,
                "Currency": rec.currency,
                "Payment Method": rec.payment_method,
                "Confidence": round(rec.confidence_score, 2),
                "Validation Issues": "; ".join(item.issues) if item.issues else "None",
                "Notes": rec.notes or "",
            }
        )
    return pd.DataFrame(rows)


def invoices_to_dataframe(validated_invoices: list[ValidatedInvoice]) -> pd.DataFrame:
    """Convert validated invoices into a summary DataFrame."""
    rows: list[dict[str, object]] = []
    for item in validated_invoices:
        rec = item.record
        rows.append(
            {
                "Source File": rec.source_file or "",
                "Status": item.status,
                "Vendor Name": rec.vendor_name or "",
                "Invoice Number": rec.invoice_number or "",
                "Invoice Date": rec.invoice_date or "",
                "Currency": rec.currency,
                "Line Items Sum": round(item.line_items_sum, 2),
                "Subtotal": round(rec.subtotal, 2),
                "Tax Amount": round(rec.tax_amount, 2),
                "Grand Total": round(rec.grand_total, 2),
                "Subtotal Delta": round(item.subtotal_delta, 2),
                "Grand Total Delta": round(item.grand_total_delta, 2),
                "Confidence": round(rec.confidence_score, 2),
                "Validation Issues": "; ".join(item.issues) if item.issues else "None",
            }
        )
    return pd.DataFrame(rows)


def line_items_to_dataframe(validated_invoices: list[ValidatedInvoice]) -> pd.DataFrame:
    """Flatten invoice line items across all validated invoices into a DataFrame."""
    rows: list[dict[str, object]] = []
    for inv in validated_invoices:
        rec = inv.record
        for idx, line in enumerate(rec.line_items, start=1):
            rows.append(
                {
                    "Source File": rec.source_file or "",
                    "Invoice Number": rec.invoice_number or "",
                    "Vendor Name": rec.vendor_name or "",
                    "Line #": idx,
                    "Description": line.description,
                    "Quantity": line.quantity,
                    "Unit Price": round(line.unit_price, 2),
                    "Line Total": round(line.line_total, 2),
                    "Currency": rec.currency,
                }
            )
    return pd.DataFrame(rows)


def _style_worksheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    status_col_name: str | None = "Status",
    currency_cols: set[str] | None = None,
    percent_cols: set[str] | None = None,
) -> None:
    """Apply enterprise styling, auto-fit widths, frozen headers, and status highlights."""
    currency_cols = currency_cols or set()
    percent_cols = percent_cols or set()

    if ws.max_row < 1 or ws.max_column < 1:
        return

    headers = [ws.cell(row=1, column=col).value for col in range(1, ws.max_column + 1)]
    status_col_idx: int | None = None
    if status_col_name and status_col_name in headers:
        status_col_idx = headers.index(status_col_name) + 1

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 28

    for col_idx in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = _THIN_BORDER

    for row_idx in range(2, ws.max_row + 1):
        ws.row_dimensions[row_idx].height = 22
        row_status = ""
        if status_col_idx is not None:
            row_status = str(ws.cell(row=row_idx, column=status_col_idx).value or "")

        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            col_name = str(headers[col_idx - 1] or "")
            cell.font = _BODY_FONT
            cell.border = _THIN_BORDER
            cell.alignment = Alignment(vertical="center", wrap_text=False)

            if col_name in currency_cols and isinstance(cell.value, (int, float)):
                cell.number_format = "#,##0.00"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in percent_cols and isinstance(cell.value, (int, float)):
                cell.number_format = "0%"
                cell.alignment = Alignment(horizontal="right", vertical="center")

            if row_status == "Needs Review":
                cell.fill = _REVIEW_ROW_FILL
                if col_idx == status_col_idx:
                    cell.font = _REVIEW_FONT
            elif row_status == "Math Mismatch":
                cell.fill = _MISMATCH_ROW_FILL
                if col_idx == status_col_idx:
                    cell.font = _MISMATCH_FONT
            elif row_status == "Verified" and col_idx == status_col_idx:
                cell.fill = _VERIFIED_FILL
                cell.font = _VERIFIED_FONT

    # Auto-fit column widths with generous padding for Arabic/UTF-8 text
    for col_idx in range(1, ws.max_column + 1):
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            text_len = len(str(val)) if val is not None else 0
            if text_len > max_len:
                max_len = text_len
        adjusted_width = min(max(max_len + 4, 12), 48)
        ws.column_dimensions[get_column_letter(col_idx)].width = adjusted_width


def export_orders_excel(validated_orders: list[ValidatedOrder]) -> bytes:
    """Build a styled Excel workbook (.xlsx) for validated orders."""
    df = orders_to_dataframe(validated_orders)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Orders", index=False)
        ws = writer.book["Orders"]
        _style_worksheet(
            ws,
            status_col_name="Status",
            currency_cols={"Total Amount"},
            percent_cols={"Confidence"},
        )
    return buffer.getvalue()


def export_invoices_excel(validated_invoices: list[ValidatedInvoice]) -> bytes:
    """Build a styled two-sheet Excel workbook ('Invoices' and 'Line Items')."""
    inv_df = invoices_to_dataframe(validated_invoices)
    lines_df = line_items_to_dataframe(validated_invoices)
    if lines_df.empty:
        lines_df = pd.DataFrame(
            columns=[
                "Source File",
                "Invoice Number",
                "Vendor Name",
                "Line #",
                "Description",
                "Quantity",
                "Unit Price",
                "Line Total",
                "Currency",
            ]
        )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        inv_df.to_excel(writer, sheet_name="Invoices", index=False)
        lines_df.to_excel(writer, sheet_name="Line Items", index=False)

        _style_worksheet(
            writer.book["Invoices"],
            status_col_name="Status",
            currency_cols={
                "Line Items Sum",
                "Subtotal",
                "Tax Amount",
                "Grand Total",
                "Subtotal Delta",
                "Grand Total Delta",
            },
            percent_cols={"Confidence"},
        )
        _style_worksheet(
            writer.book["Line Items"],
            status_col_name=None,
            currency_cols={"Unit Price", "Line Total"},
        )
    return buffer.getvalue()


def export_csv(df: pd.DataFrame, encoding: str = "utf-8-sig") -> bytes:
    """Export DataFrame to Arabic-safe CSV bytes (UTF-8-SIG or Windows-1256)."""
    csv_text = df.to_csv(index=False)
    normalized_enc = encoding.lower().strip()
    if normalized_enc in ("windows-1256", "cp1256"):
        return csv_text.encode("cp1256", errors="replace")
    return csv_text.encode("utf-8-sig")


def export_json(records: list[dict[str, object]]) -> bytes:
    """Export structured records to UTF-8 JSON bytes preserving Arabic text."""
    return json.dumps(records, indent=2, ensure_ascii=False).encode("utf-8")

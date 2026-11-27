"""ExtractFlow — AI Invoice & Order Extraction Agent (Streamlit UI)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.exporter import (
    export_csv,
    export_invoices_excel,
    export_json,
    export_orders_excel,
    invoices_to_dataframe,
    line_items_to_dataframe,
    orders_to_dataframe,
)
from src.extractor import (
    ExtractionError,
    extract_invoices_demo,
    extract_invoices_live,
    extract_orders_demo,
    extract_orders_live,
)
from src.samples import get_sample_invoices, get_sample_orders_text
from src.schemas import (
    ALLOWED_PAYMENT_METHODS,
    InvoiceRecord,
    LineItem,
    OrderRecord,
    ValidatedInvoice,
    ValidatedOrder,
)
from src.validator import (
    summarize_kpis,
    validate_invoices,
    validate_orders,
)

MODE_ORDERS = "WhatsApp / Chat Orders"
MODE_INVOICES = "Invoices & Receipts"

_SLATE_INDIGO_PALETTE = [
    "#4F46E5",
    "#0F172A",
    "#6366F1",
    "#334155",
    "#818CF8",
    "#64748B",
]

_STATUS_COLOR_MAP = {
    "Verified": "#16A34A",
    "Needs Review": "#D97706",
    "Math Mismatch": "#DC2626",
}


def _load_css() -> None:
    """Inject custom SaaS styling from assets/style.css."""
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def _resolve_api_key(byok_key: str) -> str | None:
    """Resolve Gemini API key from BYOK input, Streamlit secrets, or environment."""
    if byok_key and byok_key.strip():
        return byok_key.strip()

    secret_key: str | None = None
    try:
        raw_secret = st.secrets.get("GEMINI_API_KEY")
        if raw_secret:
            secret_key = str(raw_secret).strip()
    except Exception:
        secret_key = None

    if secret_key:
        return secret_key

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    return None


def _init_session_state() -> None:
    """Initialize required session state keys cleanly."""
    defaults: dict[str, object] = {
        "orders_text": "",
        "orders_records": [],
        "orders_editor_version": 0,
        "invoice_files": [],
        "invoice_records": [],
        "invoice_editor_version": 0,
        "line_editor_version": 0,
        "last_run_engine": "Demo Mode",
        "force_demo_fallback": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _safe_str(value: object) -> str | None:
    """Convert DataFrame cell values cleanly to stripped string or None."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def _safe_float(value: object, default: float | None = 0.0) -> float | None:
    """Convert DataFrame cell values safely to float."""
    if value is None or pd.isna(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: object, default: int = 1) -> int:
    """Convert DataFrame cell values safely to non-negative int."""
    if value is None or pd.isna(value):
        return default
    try:
        return max(0, int(round(float(value))))
    except (TypeError, ValueError):
        return default


def _render_sidebar() -> tuple[str, str | None, bool]:
    """Render sidebar navigation, mode selector, and AI engine status."""
    with st.sidebar:
        st.markdown("## :material/fact_check: ExtractFlow")
        st.caption("Structured extraction and validation for MENA orders and invoices.")
        st.divider()

        mode = st.radio(
            "Extraction Mode",
            options=[MODE_ORDERS, MODE_INVOICES],
            help="Choose between chat order parsing or PDF/image invoice auditing.",
        )

        st.divider()
        st.markdown("#### :material/neurology: AI Engine")
        byok_key = st.text_input(
            "Gemini API Key (Optional BYOK)",
            type="password",
            placeholder="AIza...",
            help="Leave empty to use built-in Demo Mode with deterministic and heuristic extraction.",
        )

        resolved_key = _resolve_api_key(byok_key)
        use_live_ai = bool(resolved_key) and not bool(st.session_state.force_demo_fallback)

        if use_live_ai:
            st.markdown(
                '<span class="ef-badge ef-badge-live">Live AI (Gemini 2.5 Flash)</span>',
                unsafe_allow_html=True,
            )
            st.caption("Pydantic Structured Outputs active.")
        else:
            st.markdown(
                '<span class="ef-badge ef-badge-demo">Demo Mode</span>',
                unsafe_allow_html=True,
            )
            if st.session_state.force_demo_fallback:
                st.caption("Fallback active after API error. Clear fallback below to retry Live AI.")
                if st.button("Re-enable Live AI", icon=":material/refresh:", width="stretch"):
                    st.session_state.force_demo_fallback = False
                    st.rerun()
            else:
                st.caption("No API key set. Built-in samples and heuristics active.")

        st.divider()
        st.caption("Upload limit: <= 25 MB per file. Supports UTF-8-SIG, Windows-1256, and Arabic RTL.")

    return mode, resolved_key, use_live_ai


def _run_order_extraction(raw_text: str, api_key: str | None, use_live_ai: bool) -> None:
    """Execute order extraction in Live AI or Demo Mode with graceful fallback."""
    if not raw_text.strip():
        st.warning("Paste one or more order messages or load the built-in samples first.")
        return

    if use_live_ai and api_key:
        try:
            with st.spinner("Extracting orders with Gemini 2.5 Flash..."):
                records = extract_orders_live(raw_text, api_key=api_key)
            st.session_state.orders_records = records
            st.session_state.orders_editor_version += 1
            st.session_state.last_run_engine = "Live AI (Gemini 2.5 Flash)"
            st.success(f"Extracted {len(records)} orders via Live AI. Open 'Review & Verify' to audit.")
            return
        except ExtractionError as exc:
            st.error(f"Live AI extraction failed: {exc}")
            st.warning("Falling back to Demo Mode so you can continue reviewing without interruption.")
            st.session_state.force_demo_fallback = True

    records = extract_orders_demo(raw_text)
    st.session_state.orders_records = records
    st.session_state.orders_editor_version += 1
    st.session_state.last_run_engine = "Demo Mode"
    st.success(f"Extracted {len(records)} orders via Demo Mode. Open 'Review & Verify' to audit.")


def _run_invoice_extraction(
    files: list[tuple[str, str, bytes]],
    api_key: str | None,
    use_live_ai: bool,
) -> None:
    """Execute invoice extraction in Live AI or Demo Mode with graceful fallback."""
    if not files:
        st.warning("Upload at least one PDF/PNG/JPG invoice or load the built-in sample invoices.")
        return

    if use_live_ai and api_key:
        try:
            with st.spinner("Auditing invoices with Gemini 2.5 Flash..."):
                records = extract_invoices_live(files, api_key=api_key)
            st.session_state.invoice_records = records
            st.session_state.invoice_editor_version += 1
            st.session_state.line_editor_version += 1
            st.session_state.last_run_engine = "Live AI (Gemini 2.5 Flash)"
            st.success(f"Extracted {len(records)} invoices via Live AI. Open 'Review & Verify' to inspect math checks.")
            return
        except ExtractionError as exc:
            st.error(f"Live AI invoice extraction failed: {exc}")
            st.warning("Falling back to Demo Mode for available sample/text invoices.")
            st.session_state.force_demo_fallback = True

    try:
        records = extract_invoices_demo(files)
    except ExtractionError as exc:
        st.error(f"Could not read uploaded document: {exc}")
        return

    st.session_state.invoice_records = records
    st.session_state.invoice_editor_version += 1
    st.session_state.line_editor_version += 1
    st.session_state.last_run_engine = "Demo Mode"
    st.success(f"Extracted {len(records)} invoices via Demo Mode. Open 'Review & Verify' to inspect math checks.")


def _render_orders_input_tab(api_key: str | None, use_live_ai: bool) -> None:
    """Render Tab 1 controls for WhatsApp / Chat Orders."""
    st.subheader(":material/chat: WhatsApp & Chat Order Input")
    st.caption(
        "Paste one or multiple messy Arabic, English, or Franco order messages "
        "separated by blank lines or '---', or upload a .txt batch file."
    )

    col_sample, col_clear, col_spacer = st.columns([2, 1, 3])
    with col_sample:
        if st.button(
            "Load Sample Arabic/Franco Orders",
            icon=":material/dataset:",
            width="stretch",
        ):
            st.session_state.orders_text = get_sample_orders_text()
            st.rerun()
    with col_clear:
        if st.button("Clear Input", icon=":material/delete_sweep:", width="stretch"):
            st.session_state.orders_text = ""
            st.session_state.orders_records = []
            st.session_state.orders_editor_version += 1
            st.rerun()
    with col_spacer:
        st.empty()

    uploaded_txt = st.file_uploader(
        "Optional: Upload .txt chat export (<= 25 MB)",
        type=["txt"],
        accept_multiple_files=False,
        key="orders_txt_uploader",
    )
    if uploaded_txt is not None:
        raw_bytes = uploaded_txt.getvalue()
        decoded_text: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1256"):
            try:
                decoded_text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded_text is None:
            st.error("Unable to decode uploaded text file. Please save it as UTF-8 or Windows-1256.")
        else:
            if decoded_text != st.session_state.orders_text:
                st.session_state.orders_text = decoded_text

    st.text_area(
        "Order Messages",
        key="orders_text",
        height=260,
        placeholder="Paste Arabic, Franco, or English WhatsApp messages here...",
    )

    if st.button(
        "Extract Orders",
        type="primary",
        icon=":material/bolt:",
        width="content",
    ):
        _run_order_extraction(st.session_state.orders_text, api_key, use_live_ai)


def _render_invoices_input_tab(api_key: str | None, use_live_ai: bool) -> None:
    """Render Tab 1 controls for Invoices & Receipts."""
    st.subheader(":material/receipt_long: Invoice & Receipt Documents")
    st.caption(
        "Upload PDF, PNG, or JPG invoices (<= 25 MB each), or load the 3 built-in "
        "sample invoices including a bilingual Arabic/English invoice and an intentional math discrepancy."
    )

    col_sample, col_clear, col_spacer = st.columns([2, 1, 3])
    with col_sample:
        if st.button(
            "Load Sample Invoices",
            icon=":material/description:",
            width="stretch",
        ):
            sample_docs = get_sample_invoices()
            st.session_state.invoice_files = [
                (doc.name, doc.mime_type, doc.data) for doc in sample_docs
            ]
            st.rerun()
    with col_clear:
        if st.button("Clear Files", icon=":material/delete_sweep:", width="stretch"):
            st.session_state.invoice_files = []
            st.session_state.invoice_records = []
            st.session_state.invoice_editor_version += 1
            st.session_state.line_editor_version += 1
            st.rerun()
    with col_spacer:
        st.empty()

    uploaded_files = st.file_uploader(
        "Upload Invoices (PDF, PNG, JPG, JPEG — <= 25 MB)",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="invoices_uploader",
    )

    if uploaded_files:
        st.session_state.invoice_files = [
            (uf.name, uf.type or "", uf.getvalue()) for uf in uploaded_files
        ]

    active_files: list[tuple[str, str, bytes]] = list(st.session_state.invoice_files)
    if active_files:
        st.markdown(f"**Queued Documents ({len(active_files)}):**")
        preview_cols = st.columns(min(len(active_files), 3))
        for idx, (fname, mime_type, fbytes) in enumerate(active_files):
            with preview_cols[idx % 3]:
                with st.container(border=True):
                    size_kb = max(1, len(fbytes) // 1024)
                    st.markdown(f"**{fname}**")
                    st.caption(f"{size_kb} KB")
                    is_image = mime_type.startswith("image/") or fname.lower().endswith(
                        (".png", ".jpg", ".jpeg")
                    )
                    if is_image:
                        st.image(fbytes, width="stretch")
                    else:
                        st.info("PDF document queued for text and layout extraction.")

    if st.button(
        "Extract & Audit Invoices",
        type="primary",
        icon=":material/bolt:",
        width="content",
    ):
        _run_invoice_extraction(active_files, api_key, use_live_ai)


def _render_kpis(items: list[ValidatedOrder] | list[ValidatedInvoice]) -> None:
    """Render the 4 top KPI metric cards."""
    kpis = summarize_kpis(items)
    total_records = int(kpis["total_records"])
    verified_count = int(kpis["verified_count"])
    needs_review_count = int(kpis["needs_review_count"])
    math_mismatch_count = int(kpis["math_mismatch_count"])
    total_value = float(kpis["total_value"])
    primary_currency = str(kpis["primary_currency"])
    currency_totals: dict[str, float] = dict(kpis["currency_totals"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{total_records}")
    with col2:
        if total_records > 0:
            pct = round((verified_count / total_records) * 100)
            st.metric("Verified Clean", f"{verified_count}", delta=f"{pct}% clean")
        else:
            st.metric("Verified Clean", "0")
    with col3:
        if needs_review_count > 0:
            label_delta = f"{needs_review_count} flagged"
            if math_mismatch_count > 0:
                label_delta = f"{needs_review_count} flagged ({math_mismatch_count} math)"
            st.metric(
                "Needs Review",
                f"{needs_review_count}",
                delta=label_delta,
                delta_color="inverse",
            )
        else:
            st.metric("Needs Review", "0", delta="All clean", delta_color="normal")
    with col4:
        if len(currency_totals) == 0:
            st.metric("Total Extracted Value", f"{primary_currency} 0.00")
        elif len(currency_totals) == 1:
            single_cur, single_val = next(iter(currency_totals.items()))
            st.metric("Total Extracted Value", f"{single_cur} {single_val:,.2f}")
        else:
            sorted_totals = sorted(
                currency_totals.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            breakdown_str = " | ".join(
                f"{cur} {val:,.0f}" for cur, val in sorted_totals
            )
            st.metric("Total Extracted Value", f"{len(currency_totals)} Currencies")
            st.caption(breakdown_str)


def _render_orders_review_tab() -> None:
    """Render Tab 2 review, inline editing, and validation for orders."""
    records: list[OrderRecord] = list(st.session_state.orders_records)
    if not records:
        st.info("No extracted orders yet. Go to 'Input & Extract' to run extraction.")
        return

    validated = validate_orders(records)
    _render_kpis(validated)
    st.divider()

    st.subheader(":material/table_view: Interactive Order Verification")
    st.caption(
        "Edit any extracted cell inline. Validation rules and KPIs update immediately."
    )

    df = orders_to_dataframe(validated)
    editor_key = f"orders_editor_{st.session_state.orders_editor_version}"
    edited_df = st.data_editor(
        df,
        key=editor_key,
        width="stretch",
        hide_index=True,
        disabled=["Order ID", "Status", "Confidence", "Validation Issues"],
        column_config={
            "Order ID": st.column_config.TextColumn("Order ID", width="small"),
            "Status": st.column_config.TextColumn("Status", width="small"),
            "Qty": st.column_config.NumberColumn("Qty", min_value=0, step=1),
            "Total Amount": st.column_config.NumberColumn("Total Amount", min_value=0.0, format="%.2f"),
            "Payment Method": st.column_config.SelectboxColumn(
                "Payment Method",
                options=list(ALLOWED_PAYMENT_METHODS),
            ),
            "Confidence": st.column_config.ProgressColumn(
                "Confidence",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
        },
    )

    # Sync edits back to session state if any editable column changed
    updated_records: list[OrderRecord] = []
    changed = False
    for idx, orig in enumerate(records):
        if idx >= len(edited_df):
            continue
        row = edited_df.iloc[idx]
        new_rec = orig.model_copy(
            update={
                "customer_name": _safe_str(row["Customer Name"]),
                "phone": _safe_str(row["Phone"]),
                "city_governorate": _safe_str(row["City / Governorate"]),
                "address": _safe_str(row["Address"]),
                "items_summary": _safe_str(row["Items Summary"]) or "",
                "total_quantity": _safe_int(row["Qty"], default=orig.total_quantity),
                "total_amount": _safe_float(row["Total Amount"], default=None),
                "currency": (_safe_str(row["Currency"]) or "EGP").upper(),
                "payment_method": _safe_str(row["Payment Method"]) or "Unknown",
                "notes": _safe_str(row["Notes"]),
            }
        )
        # Compare against the displayed values so phone formatting doesn't trigger loops
        orig_disp = df.iloc[idx]
        for col_name in (
            "Customer Name",
            "Phone",
            "City / Governorate",
            "Address",
            "Items Summary",
            "Qty",
            "Total Amount",
            "Currency",
            "Payment Method",
            "Notes",
        ):
            if str(row[col_name]) != str(orig_disp[col_name]):
                changed = True
                break
        updated_records.append(new_rec)

    if changed:
        st.session_state.orders_records = updated_records
        st.session_state.orders_editor_version += 1
        st.rerun()

    flagged = [item for item in validated if item.issues]
    if flagged:
        with st.expander(f":material/warning: Validation Alerts ({len(flagged)} flagged)", expanded=True):
            for item in flagged:
                issues_text = " | ".join(item.issues)
                customer_label = item.record.customer_name or "Unnamed Customer"
                st.warning(f"{item.record.order_id} ({customer_label}): {issues_text}")


def _get_invoice_image_bytes(source_file: str | None) -> bytes | None:
    """Look up uploaded/sample image bytes for side-by-side inspector preview."""
    if not source_file:
        return None
    for fname, mime_type, fbytes in st.session_state.invoice_files:
        if fname == source_file:
            is_image = mime_type.startswith("image/") or fname.lower().endswith(
                (".png", ".jpg", ".jpeg")
            )
            if is_image:
                return fbytes
    return None


def _render_inspector_audit_panel(
    selected_val: ValidatedInvoice,
    selected_rec: InvoiceRecord,
    selected_idx: int,
    records: list[InvoiceRecord],
) -> None:
    """Render audit metrics, math alerts, and editable line items table."""
    audit_col1, audit_col2, audit_col3 = st.columns(3)
    with audit_col1:
        if abs(selected_val.subtotal_delta) <= 0.01:
            st.metric(
                "Line Items Sum",
                f"{selected_rec.currency} {selected_val.line_items_sum:,.2f}",
                delta=f"Subtotal delta: {selected_val.subtotal_delta:+.2f}",
                delta_color="off",
                delta_arrow="off",
            )
        else:
            st.metric(
                "Line Items Sum",
                f"{selected_rec.currency} {selected_val.line_items_sum:,.2f}",
                delta=f"Subtotal delta: {selected_val.subtotal_delta:+.2f}",
                delta_color="inverse",
            )
    with audit_col2:
        expected_grand = round(selected_rec.subtotal + selected_rec.tax_amount, 2)
        st.metric(
            "Subtotal + Tax",
            f"{selected_rec.currency} {expected_grand:,.2f}",
        )
    with audit_col3:
        if abs(selected_val.grand_total_delta) <= 0.01:
            st.metric(
                "Printed Grand Total",
                f"{selected_rec.currency} {selected_rec.grand_total:,.2f}",
                delta=f"Grand delta: {selected_val.grand_total_delta:+.2f}",
                delta_color="off",
                delta_arrow="off",
            )
        else:
            st.metric(
                "Printed Grand Total",
                f"{selected_rec.currency} {selected_rec.grand_total:,.2f}",
                delta=f"Grand delta: {selected_val.grand_total_delta:+.2f}",
                delta_color="inverse",
            )

    if selected_val.issues:
        for issue in selected_val.issues:
            if selected_val.status == "Math Mismatch":
                st.error(issue)
            else:
                st.warning(issue)
    else:
        st.success("All line items, subtotal, tax, and grand total reconcile within 0.01 tolerance.")

    line_rows = [
        {
            "Description": li.description,
            "Quantity": li.quantity,
            "Unit Price": li.unit_price,
            "Line Total": li.line_total,
        }
        for li in selected_rec.line_items
    ]
    line_df = pd.DataFrame(
        line_rows,
        columns=["Description", "Quantity", "Unit Price", "Line Total"],
    )

    line_key = f"line_editor_{selected_idx}_{st.session_state.line_editor_version}"
    edited_lines = st.data_editor(
        line_df,
        key=line_key,
        width="stretch",
        num_rows="dynamic",
        hide_index=True,
        column_config={
            "Quantity": st.column_config.NumberColumn("Quantity", min_value=0.0, step=1.0),
            "Unit Price": st.column_config.NumberColumn("Unit Price", min_value=0.0, format="%.2f"),
            "Line Total": st.column_config.NumberColumn("Line Total", min_value=0.0, format="%.2f"),
        },
    )

    if not edited_lines.equals(line_df):
        new_items: list[LineItem] = []
        for _, lrow in edited_lines.iterrows():
            desc = _safe_str(lrow.get("Description")) or ""
            qty = _safe_float(lrow.get("Quantity"), default=0.0) or 0.0
            unit_p = _safe_float(lrow.get("Unit Price"), default=0.0) or 0.0
            ltotal = _safe_float(lrow.get("Line Total"), default=0.0) or 0.0
            if desc or qty > 0 or ltotal > 0:
                new_items.append(
                    LineItem(
                        description=desc,
                        quantity=qty,
                        unit_price=unit_p,
                        line_total=ltotal,
                    )
                )
        records[selected_idx] = selected_rec.model_copy(update={"line_items": new_items})
        st.session_state.invoice_records = records
        st.session_state.invoice_editor_version += 1
        st.session_state.line_editor_version += 1
        st.rerun()


def _render_invoices_review_tab() -> None:
    """Render Tab 2 review, inline editing, and Line Items Math Inspector."""
    records: list[InvoiceRecord] = list(st.session_state.invoice_records)
    if not records:
        st.info("No extracted invoices yet. Go to 'Input & Extract' to upload or load samples.")
        return

    validated = validate_invoices(records)
    _render_kpis(validated)
    st.divider()

    st.subheader(":material/table_view: Invoice Header Audit Table")
    st.caption(
        "Review extracted totals and reconciliation deltas. Edit header fields or line items below to re-audit."
    )

    df = invoices_to_dataframe(validated)
    editor_key = f"invoice_editor_{st.session_state.invoice_editor_version}"
    header_table_height = min(35 * len(df) + 40, 240)
    edited_df = st.data_editor(
        df,
        key=editor_key,
        width="stretch",
        height=header_table_height,
        hide_index=True,
        disabled=[
            "Source File",
            "Status",
            "Line Items Sum",
            "Subtotal Delta",
            "Grand Total Delta",
            "Confidence",
            "Validation Issues",
        ],
        column_config={
            "Subtotal": st.column_config.NumberColumn("Subtotal", format="%.2f"),
            "Tax Amount": st.column_config.NumberColumn("Tax Amount", format="%.2f"),
            "Grand Total": st.column_config.NumberColumn("Grand Total", format="%.2f"),
            "Confidence": st.column_config.ProgressColumn(
                "Confidence",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
        },
    )

    updated_records: list[InvoiceRecord] = []
    changed = False
    for idx, orig in enumerate(records):
        if idx >= len(edited_df):
            continue
        row = edited_df.iloc[idx]
        orig_disp = df.iloc[idx]
        new_rec = orig.model_copy(
            update={
                "vendor_name": _safe_str(row["Vendor Name"]),
                "invoice_number": _safe_str(row["Invoice Number"]),
                "invoice_date": _safe_str(row["Invoice Date"]),
                "currency": (_safe_str(row["Currency"]) or "EGP").upper(),
                "subtotal": _safe_float(row["Subtotal"], default=0.0) or 0.0,
                "tax_amount": _safe_float(row["Tax Amount"], default=0.0) or 0.0,
                "grand_total": _safe_float(row["Grand Total"], default=0.0) or 0.0,
            }
        )
        for col_name in (
            "Vendor Name",
            "Invoice Number",
            "Invoice Date",
            "Currency",
            "Subtotal",
            "Tax Amount",
            "Grand Total",
        ):
            if str(row[col_name]) != str(orig_disp[col_name]):
                changed = True
                break
        updated_records.append(new_rec)

    if changed:
        st.session_state.invoice_records = updated_records
        st.session_state.invoice_editor_version += 1
        st.rerun()

    st.divider()
    st.subheader(":material/calculate: Line Items & Math Audit Inspector")

    invoice_labels = []
    for idx, item in enumerate(validated):
        inv_num = item.record.invoice_number or f"Invoice #{idx + 1}"
        vendor = item.record.vendor_name or "Unknown Vendor"
        invoice_labels.append(f"{inv_num} — {vendor} [{item.status}]")

    selected_idx = st.selectbox(
        "Select Invoice to Inspect",
        options=list(range(len(validated))),
        format_func=lambda i: invoice_labels[i],
    )

    selected_val = validated[selected_idx]
    selected_rec = selected_val.record

    preview_bytes = _get_invoice_image_bytes(selected_rec.source_file)
    if preview_bytes is not None:
        left_col, right_col = st.columns([1.05, 1.95], gap="medium")
        with left_col:
            with st.container(border=True):
                st.caption(f":material/image: {selected_rec.source_file}")
                st.image(preview_bytes, width="stretch")
        with right_col:
            _render_inspector_audit_panel(selected_val, selected_rec, selected_idx, records)
    else:
        _render_inspector_audit_panel(selected_val, selected_rec, selected_idx, records)


def _format_vendor_label(name: str, max_line_len: int = 34) -> str:
    """Wrap bilingual or long vendor names cleanly for Plotly Y-axis labels."""
    cleaned = name.strip()
    if not cleaned:
        return "Unknown Vendor"

    def _shorten(segment: str) -> str:
        if len(segment) <= max_line_len:
            return segment
        return segment[: max_line_len - 3].rstrip() + "..."

    if " / " in cleaned:
        parts = [p.strip() for p in cleaned.split(" / ", 1)]
        return f"{_shorten(parts[0])}<br>{_shorten(parts[1])}"

    return _shorten(cleaned)


def _render_analytics_and_export_tab(mode: str) -> None:
    """Render Tab 3 Plotly analytics charts and 3 styled export cards."""
    if mode == MODE_ORDERS:
        records: list[OrderRecord] = list(st.session_state.orders_records)
        if not records:
            st.info("Extract orders first to view analytics and download exports.")
            return

        validated_orders = validate_orders(records)
        export_df = orders_to_dataframe(validated_orders)
        json_payload = [
            {
                **item.record.model_dump(),
                "status": item.status,
                "issues": item.issues,
            }
            for item in validated_orders
        ]

        st.subheader(":material/bar_chart: Order Operations Summary")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            city_series = (
                export_df["City / Governorate"]
                .replace("", "Unspecified")
                .value_counts()
                .reset_index()
            )
            city_series.columns = ["Governorate / City", "Orders"]
            city_series = city_series.sort_values("Orders", ascending=True)
            fig_city = px.bar(
                city_series,
                x="Orders",
                y="Governorate / City",
                orientation="h",
                title="Orders by Governorate / City",
                color_discrete_sequence=[_SLATE_INDIGO_PALETTE[0]],
            )
            fig_city.update_layout(
                height=310,
                margin=dict(l=12, r=20, t=42, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(dtick=1, gridcolor="#E2E8F0"),
                yaxis=dict(title="", automargin=True),
            )
            st.plotly_chart(fig_city, width="stretch", config={"displayModeBar": False})

        with chart_col2:
            pay_series = export_df["Payment Method"].replace("", "Unknown").value_counts().reset_index()
            pay_series.columns = ["Payment Method", "Count"]
            fig_pay = px.pie(
                pay_series,
                names="Payment Method",
                values="Count",
                hole=0.45,
                title="Payment Method Breakdown",
                color_discrete_sequence=_SLATE_INDIGO_PALETTE,
            )
            fig_pay.update_layout(
                height=310,
                margin=dict(l=10, r=10, t=42, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pay, width="stretch", config={"displayModeBar": False})

        excel_bytes = export_orders_excel(validated_orders)
        excel_filename = "extractflow_orders.xlsx"
        csv_filename = "extractflow_orders.csv"
        json_filename = "extractflow_orders.json"
        excel_caption = "Styled Orders sheet with status highlighting and auto-fit column widths."
    else:
        inv_records: list[InvoiceRecord] = list(st.session_state.invoice_records)
        if not inv_records:
            st.info("Extract invoices first to view analytics and download exports.")
            return

        validated_invoices = validate_invoices(inv_records)
        export_df = invoices_to_dataframe(validated_invoices)
        json_payload = [
            {
                **item.record.model_dump(),
                "status": item.status,
                "issues": item.issues,
                "line_items_sum": item.line_items_sum,
                "subtotal_delta": item.subtotal_delta,
                "grand_total_delta": item.grand_total_delta,
            }
            for item in validated_invoices
        ]

        st.subheader(":material/bar_chart: Invoice Audit Summary")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            vendor_df = export_df.copy()
            vendor_df["Vendor Name"] = vendor_df["Vendor Name"].replace("", "Unknown Vendor")
            vendor_spend = (
                vendor_df.groupby(["Vendor Name", "Currency"], as_index=False)["Grand Total"]
                .sum()
                .sort_values("Grand Total", ascending=True)
            )
            vendor_spend["Display Vendor"] = vendor_spend["Vendor Name"].apply(_format_vendor_label)
            vendor_spend["Amount Label"] = vendor_spend.apply(
                lambda r: f"{r['Currency']} {r['Grand Total']:,.0f}",
                axis=1,
            )
            fig_vendor = px.bar(
                vendor_spend,
                x="Grand Total",
                y="Display Vendor",
                orientation="h",
                text="Amount Label",
                title="Spend by Vendor",
                hover_data={
                    "Vendor Name": True,
                    "Currency": True,
                    "Display Vendor": False,
                    "Amount Label": False,
                    "Grand Total": ":,.2f",
                },
                color_discrete_sequence=[_SLATE_INDIGO_PALETTE[0]],
            )
            fig_vendor.update_traces(textposition="outside", cliponaxis=False)
            fig_vendor.update_layout(
                height=310,
                margin=dict(l=12, r=55, t=42, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#E2E8F0"),
                yaxis=dict(title="", automargin=True),
            )
            st.plotly_chart(fig_vendor, width="stretch", config={"displayModeBar": False})

        with chart_col2:
            status_df = export_df["Status"].value_counts().reset_index()
            status_df.columns = ["Status", "Count"]
            fig_status = px.pie(
                status_df,
                names="Status",
                values="Count",
                hole=0.45,
                title="Verification Status Breakdown",
                color="Status",
                color_discrete_map=_STATUS_COLOR_MAP,
            )
            fig_status.update_layout(
                height=310,
                margin=dict(l=10, r=10, t=42, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_status, width="stretch", config={"displayModeBar": False})

        excel_bytes = export_invoices_excel(validated_invoices)
        excel_filename = "extractflow_invoices.xlsx"
        csv_filename = "extractflow_invoices.csv"
        json_filename = "extractflow_invoices.json"
        excel_caption = "Two-sheet workbook ('Invoices' + 'Line Items') with mismatch highlighting."

    st.divider()
    st.subheader(":material/download: Export Clean Data")

    exp_col1, exp_col2, exp_col3 = st.columns(3)

    with exp_col1:
        with st.container(border=True):
            st.markdown("#### :material/table_chart: Formatted Excel (.xlsx)")
            st.caption(excel_caption)
            st.download_button(
                label="Download Excel Workbook",
                data=excel_bytes,
                file_name=excel_filename,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:",
                width="stretch",
            )

    with exp_col2:
        with st.container(border=True):
            st.markdown("#### :material/csv: Arabic-Safe CSV (.csv)")
            st.caption("Select UTF-8-SIG for modern Excel or Windows-1256 for legacy Arabic systems.")
            csv_encoding = st.radio(
                "CSV Encoding",
                options=["UTF-8-SIG", "Windows-1256"],
                horizontal=True,
                key="csv_encoding_choice",
            )
            csv_bytes = export_csv(export_df, encoding=csv_encoding)
            st.download_button(
                label="Download CSV",
                data=csv_bytes,
                file_name=csv_filename,
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

    with exp_col3:
        with st.container(border=True):
            st.markdown("#### :material/data_object: Structured JSON (.json)")
            st.caption("UTF-8 JSON (ensure_ascii=False) ready for ERP, CRM, or webhook integration.")
            json_bytes = export_json(json_payload)
            st.download_button(
                label="Download JSON",
                data=json_bytes,
                file_name=json_filename,
                mime="application/json",
                icon=":material/download:",
                width="stretch",
            )

    if mode == MODE_INVOICES:
        line_df = line_items_to_dataframe(validate_invoices(inv_records))
        if not line_df.empty:
            with st.expander(":material/list_alt: Preview Flattened Line Items Sheet", expanded=False):
                st.dataframe(line_df, width="stretch", hide_index=True)


def main() -> None:
    """Entrypoint for the ExtractFlow Streamlit application."""
    st.set_page_config(
        page_title="ExtractFlow — AI Order & Invoice Extractor",
        page_icon=":material/fact_check:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _load_css()
    _init_session_state()

    mode, api_key, use_live_ai = _render_sidebar()

    if use_live_ai:
        header_badge = '<span class="ef-badge ef-badge-live">Live AI (Gemini 2.5 Flash)</span>'
    else:
        header_badge = '<span class="ef-badge ef-badge-demo">Demo Mode</span>'

    st.markdown(
        f"""
        <div class="ef-page-header">
            <div>
                <h1 class="ef-title">ExtractFlow</h1>
                <p class="ef-subtitle">Convert messy MENA WhatsApp orders and PDF/image invoices into audited spreadsheets.</p>
            </div>
            <div>{header_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_input, tab_review, tab_analytics = st.tabs(
        [
            ":material/upload_file: Input & Extract",
            ":material/fact_check: Review & Verify",
            ":material/analytics: Analytics & Export",
        ]
    )

    with tab_input:
        if mode == MODE_ORDERS:
            _render_orders_input_tab(api_key, use_live_ai)
        else:
            _render_invoices_input_tab(api_key, use_live_ai)

    with tab_review:
        if mode == MODE_ORDERS:
            _render_orders_review_tab()
        else:
            _render_invoices_review_tab()

    with tab_analytics:
        _render_analytics_and_export_tab(mode)


if __name__ == "__main__":
    main()

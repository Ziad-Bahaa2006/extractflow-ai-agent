"""Built-in realistic MENA WhatsApp order samples and programmatic invoice generator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import io
from pathlib import Path
import re

import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont

from src.schemas import InvoiceRecord, LineItem, OrderRecord


@dataclass(frozen=True)
class SampleFile:
    """In-memory sample invoice document for Demo Mode and testing."""

    name: str
    mime_type: str
    data: bytes
    description: str


SAMPLE_ORDERS: list[tuple[str, OrderRecord]] = [
    (
        (
            "مساء الخير لو سمحت عايز أوردر باسم كريم محمود\n"
            "رقم الموبايل 01012345678\n"
            "العنوان: القاهرة - مدينة نصر، 14 شارع عباس العقاد الدور الثالث\n"
            "المطلوب: 2 تيشيرت قطن أسود L + 1 هودي رمادي XL\n"
            "الإجمالي 1450 جنيه والدفع انستا باي"
        ),
        OrderRecord(
            order_id="ORD-001",
            customer_name="كريم محمود",
            phone="+201012345678",
            city_governorate="Cairo / مدينة نصر",
            address="14 شارع عباس العقاد الدور الثالث، مدينة نصر، القاهرة",
            items_summary="2x تيشيرت قطن أسود L, 1x هودي رمادي XL",
            total_quantity=3,
            total_amount=1450.0,
            currency="EGP",
            payment_method="Instapay",
            confidence_score=0.96,
            notes="Egyptian colloquial Arabic WhatsApp order",
        ),
    ),
    (
        (
            "Salam! Order gadid pls:\n"
            "Name: Omar Hassan\n"
            "Mob: 012-9876-5432\n"
            "Alexandria, Smouha, 22 Victor Emmanuel Sq, Apt 8\n"
            "Items: 1x Wireless Keyboard + 2x USB-C Hub\n"
            "Total: 2350 EGP - Vodafone Cash"
        ),
        OrderRecord(
            order_id="ORD-002",
            customer_name="Omar Hassan",
            phone="+201298765432",
            city_governorate="Alexandria / سموحة",
            address="22 Victor Emmanuel Sq, Apt 8, Smouha, Alexandria",
            items_summary="1x Wireless Keyboard, 2x USB-C Hub",
            total_quantity=3,
            total_amount=2350.0,
            currency="EGP",
            payment_method="Vodafone Cash",
            confidence_score=0.95,
            notes="Franco-Arabic and English mixed order",
        ),
    ),
    (
        (
            "السلام عليكم، طلب جديد للتوصيل اليوم:\n"
            "العميل: فهد السبيعي\n"
            "الجوال: 0554321987\n"
            "المدينة: الرياض - حي العليا، طريق الملك فهد مبنى 19\n"
            "المنتجات: 3 علب قهوة مختصة + 1 مطحنة يدوية\n"
            "المبلغ الإجمالي: 480 ريال - الدفع بطاقة مدى"
        ),
        OrderRecord(
            order_id="ORD-003",
            customer_name="فهد السبيعي",
            phone="+966554321987",
            city_governorate="Riyadh / العليا",
            address="طريق الملك فهد مبنى 19، حي العليا، الرياض",
            items_summary="3x قهوة مختصة, 1x مطحنة يدوية",
            total_quantity=4,
            total_amount=480.0,
            currency="SAR",
            payment_method="Card",
            confidence_score=0.97,
            notes="Saudi Gulf Arabic order with Mada card payment",
        ),
    ),
    (
        (
            "لو سمحت احجزلي شنطة لاب توب ١٥ بوصة عدد ٢\n"
            "الاسم: سارة أحمد علي\n"
            "تليفون: ٠١١٢٢٣٣٤٤٥٥\n"
            "الجيزة - الدقي، ٢٥ شارع التحرير\n"
            "الحساب ١١٠٠ جنيه الدفع عند الاستلام"
        ),
        OrderRecord(
            order_id="ORD-004",
            customer_name="سارة أحمد علي",
            phone="+201122334455",
            city_governorate="Giza / الدقي",
            address="25 شارع التحرير، الدقي، الجيزة",
            items_summary="2x شنطة لاب توب 15 بوصة",
            total_quantity=2,
            total_amount=1100.0,
            currency="EGP",
            payment_method="COD",
            confidence_score=0.94,
            notes="Arabic-Indic numerals in phone, quantity, and price",
        ),
    ),
    (
        (
            "عايزين نطلب 2 زجاجة زيت زيتون بكر 1 لتر\n"
            "الاسم: مصطفى عادل\n"
            "العنوان: المنصورة - شارع المشاية السفلية برج النيل الدور 4\n"
            "الإجمالي 760 جنيه كاش"
        ),
        OrderRecord(
            order_id="ORD-005",
            customer_name="مصطفى عادل",
            phone=None,
            city_governorate="Mansoura / الدقهلية",
            address="شارع المشاية السفلية برج النيل الدور 4، المنصورة",
            items_summary="2x زيت زيتون بكر 1 لتر",
            total_quantity=2,
            total_amount=760.0,
            currency="EGP",
            payment_method="COD",
            confidence_score=0.88,
            notes="Customer omitted phone number in message",
        ),
    ),
    (
        (
            "مساء النور ابعتولي 1 ساعة سمارت و 2 إيربودز\n"
            "الاسم: ياسمين طارق\n"
            "موبايل: 01555667788\n"
            "العنوان: طنطا جنب المسجد الكبير؟\n"
            "السعر 1850 ج الدفع عند الاستلام"
        ),
        OrderRecord(
            order_id="ORD-006",
            customer_name="ياسمين طارق",
            phone="+201555667788",
            city_governorate="Tanta / الغربية",
            address="طنطا جنب المسجد الكبير؟",
            items_summary="1x ساعة سمارت, 2x إيربودز",
            total_quantity=3,
            total_amount=1850.0,
            currency="EGP",
            payment_method="COD",
            confidence_score=0.79,
            notes="Ambiguous landmark address requires confirmation",
        ),
    ),
]


def get_sample_orders_text() -> str:
    """Return all 6 sample WhatsApp order messages joined with standard separators."""
    return "\n\n---\n\n".join(raw for raw, _ in SAMPLE_ORDERS)


def match_sample_order(chunk: str) -> OrderRecord | None:
    """Return ground-truth OrderRecord if chunk matches a built-in sample message."""
    normalized_chunk = " ".join(chunk.split())
    for raw, record in SAMPLE_ORDERS:
        if " ".join(raw.split()) == normalized_chunk:
            return record.model_copy(deep=True)
    return None


SAMPLE_INVOICE_GROUND_TRUTH: dict[str, InvoiceRecord] = {
    "INV-2026-1042_NileTech_Solutions.png": InvoiceRecord(
        source_file="INV-2026-1042_NileTech_Solutions.png",
        vendor_name="NileTech Solutions LLC",
        invoice_number="INV-2026-1042",
        invoice_date="2026-11-12",
        currency="EGP",
        subtotal=15000.0,
        tax_amount=2100.0,
        grand_total=17100.0,
        confidence_score=0.98,
        line_items=[
            LineItem(
                description="Cloud ERP License (Annual Seat)",
                quantity=5.0,
                unit_price=1800.0,
                line_total=9000.0,
            ),
            LineItem(
                description="WhatsApp Webhook Integration Setup",
                quantity=1.0,
                unit_price=4000.0,
                line_total=4000.0,
            ),
            LineItem(
                description="Priority SLA Support Package",
                quantity=2.0,
                unit_price=1000.0,
                line_total=2000.0,
            ),
        ],
    ),
    "INV-2026-2088_AlRiyadh_Supplies.png": InvoiceRecord(
        source_file="INV-2026-2088_AlRiyadh_Supplies.png",
        vendor_name="شركة الرياض للتوريدات المكتبية / Al-Riyadh Office Supplies",
        invoice_number="INV-2026-2088",
        invoice_date="2026-11-18",
        currency="SAR",
        subtotal=3200.0,
        tax_amount=480.0,
        grand_total=3680.0,
        confidence_score=0.96,
        line_items=[
            LineItem(
                description="A4 Copy Paper Box (5 Reams) / ورق طباعة",
                quantity=10.0,
                unit_price=120.0,
                line_total=1200.0,
            ),
            LineItem(
                description="Laser Printer Toner Cartridge / حبر طابعة",
                quantity=4.0,
                unit_price=350.0,
                line_total=1400.0,
            ),
            LineItem(
                description="Thermal Shipping Labels Roll / ملصقات شحن",
                quantity=12.0,
                unit_price=50.0,
                line_total=600.0,
            ),
        ],
    ),
    "INV-2026-3095_Delta_Logistics.png": InvoiceRecord(
        source_file="INV-2026-3095_Delta_Logistics.png",
        vendor_name="Delta Freight & Logistics Corp",
        invoice_number="INV-2026-3095",
        invoice_date="2026-11-22",
        currency="USD",
        subtotal=1450.0,
        tax_amount=145.0,
        grand_total=1645.0,
        confidence_score=0.95,
        line_items=[
            LineItem(
                description="Cairo to Jeddah Air Cargo (120 kg)",
                quantity=1.0,
                unit_price=850.0,
                line_total=850.0,
            ),
            LineItem(
                description="Customs Clearance & Documentation Fee",
                quantity=1.0,
                unit_price=350.0,
                line_total=350.0,
            ),
            LineItem(
                description="Last-Mile Cold Chain Delivery",
                quantity=5.0,
                unit_price=50.0,
                line_total=250.0,
            ),
        ],
    ),
}


_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_BUNDLED_FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"


def _shape_text(text: str) -> str:
    """Reshape and apply BiDi ordering when text contains Arabic characters."""
    if not text or not _ARABIC_CHAR_RE.search(text):
        return text
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Locate bundled Arabic+Latin TTF font first, with cross-platform system fallbacks."""
    candidates: list[Path] = []
    if bold:
        candidates.extend(
            [
                _BUNDLED_FONTS_DIR / "Amiri-Bold.ttf",
                Path("C:/Windows/Fonts/arialbd.ttf"),
                Path("C:/Windows/Fonts/tahomabd.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            ]
        )
    candidates.extend(
        [
            _BUNDLED_FONTS_DIR / "Amiri-Regular.ttf",
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/tahoma.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        ]
    )

    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(
                    str(path),
                    size=size,
                    layout_engine=ImageFont.Layout.BASIC,
                )
            except OSError:
                continue
    return ImageFont.load_default()


def _render_invoice_png(record: InvoiceRecord, header_subtitle: str) -> bytes:
    """Render a crisp 1000x1300 invoice image in memory using Pillow."""
    width, height = 1000, 1300
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_title = _load_font(34, bold=True)
    font_sub = _load_font(22, bold=True)
    font_body = _load_font(20, bold=False)
    font_small = _load_font(17, bold=False)

    # Top slate header banner
    draw.rectangle([(0, 0), (width, 165)], fill=(15, 23, 42))
    draw.text((55, 42), "COMMERCIAL INVOICE", fill=(255, 255, 255), font=font_title)
    draw.text((55, 96), _shape_text(header_subtitle), fill=(148, 163, 184), font=font_body)
    draw.text(
        (710, 52),
        f"NO: {record.invoice_number or ''}",
        fill=(199, 210, 254),
        font=font_sub,
    )
    draw.text(
        (710, 96),
        f"DATE: {record.invoice_date or ''}",
        fill=(226, 232, 240),
        font=font_body,
    )

    # Vendor and billing block
    draw.rounded_rectangle([(55, 200), (945, 342)], radius=10, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
    draw.text((80, 220), "VENDOR / ISSUER", fill=(71, 85, 105), font=font_small)
    vendor_raw = record.vendor_name or "Unknown Vendor"
    if " / " in vendor_raw:
        parts = [part.strip() for part in vendor_raw.split(" / ", 1)]
        draw.text((80, 252), _shape_text(parts[0]), fill=(15, 23, 42), font=font_sub)
        draw.text((80, 288), _shape_text(parts[1]), fill=(71, 85, 105), font=font_body)
    else:
        draw.text((80, 256), _shape_text(vendor_raw), fill=(15, 23, 42), font=font_sub)
    draw.text((710, 220), "CURRENCY", fill=(71, 85, 105), font=font_small)
    draw.text((710, 256), record.currency, fill=(79, 70, 229), font=font_sub)

    # Line items table header
    y = 385
    draw.rectangle([(55, y), (945, y + 54)], fill=(30, 41, 59))
    draw.text((75, y + 14), "Description", fill=(255, 255, 255), font=font_body)
    draw.text((545, y + 14), "Qty", fill=(255, 255, 255), font=font_body)
    draw.text((650, y + 14), "Unit Price", fill=(255, 255, 255), font=font_body)
    draw.text((805, y + 14), "Line Total", fill=(255, 255, 255), font=font_body)

    y += 66
    for idx, item in enumerate(record.line_items):
        row_height = 82 if " / " in item.description else 72
        row_fill = (248, 250, 252) if idx % 2 == 1 else (255, 255, 255)
        draw.rectangle([(55, y), (945, y + row_height)], fill=row_fill, outline=(226, 232, 240), width=1)
        if " / " in item.description:
            eng_part, ar_part = [p.strip() for p in item.description.split(" / ", 1)]
            draw.text((75, y + 14), eng_part[:48], fill=(15, 23, 42), font=font_small)
            draw.text((75, y + 42), _shape_text(ar_part), fill=(71, 85, 105), font=font_small)
        else:
            draw.text((75, y + 22), _shape_text(item.description[:46]), fill=(15, 23, 42), font=font_body)
        text_y = y + (26 if row_height == 82 else 22)
        draw.text((545, text_y), f"{item.quantity:g}", fill=(51, 65, 85), font=font_body)
        draw.text((650, text_y), f"{item.unit_price:,.2f}", fill=(51, 65, 85), font=font_body)
        draw.text((805, text_y), f"{item.line_total:,.2f}", fill=(15, 23, 42), font=font_sub)
        y += row_height

    # Summary totals card
    summary_top = max(y + 60, 760)
    draw.rounded_rectangle(
        [(520, summary_top), (945, summary_top + 220)],
        radius=12,
        fill=(248, 250, 252),
        outline=(203, 213, 225),
        width=2,
    )
    draw.text((550, summary_top + 28), "Subtotal", fill=(71, 85, 105), font=font_body)
    draw.text(
        (765, summary_top + 28),
        f"{record.currency} {record.subtotal:,.2f}",
        fill=(15, 23, 42),
        font=font_body,
    )
    draw.text((550, summary_top + 78), "Tax / VAT", fill=(71, 85, 105), font=font_body)
    draw.text(
        (765, summary_top + 78),
        f"{record.currency} {record.tax_amount:,.2f}",
        fill=(15, 23, 42),
        font=font_body,
    )
    draw.line([(545, summary_top + 128), (920, summary_top + 128)], fill=(203, 213, 225), width=2)
    draw.text((550, summary_top + 152), "GRAND TOTAL", fill=(15, 23, 42), font=font_sub)
    draw.text(
        (745, summary_top + 152),
        f"{record.currency} {record.grand_total:,.2f}",
        fill=(79, 70, 229),
        font=font_sub,
    )

    # Footer
    draw.line([(55, 1180), (945, 1180)], fill=(226, 232, 240), width=2)
    draw.text(
        (55, 1205),
        "Generated sample document for ExtractFlow automated invoice auditing.",
        fill=(100, 116, 139),
        font=font_small,
    )

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


@lru_cache(maxsize=1)
def get_sample_invoices() -> list[SampleFile]:
    """Generate and cache 3 realistic sample invoice PNGs (including 1 bilingual & 1 mismatch)."""
    specs = [
        (
            "INV-2026-1042_NileTech_Solutions.png",
            "NileTech Solutions LLC - Cairo, Egypt",
            "Clean EGP SaaS invoice (14% VAT, Verified)",
        ),
        (
            "INV-2026-2088_AlRiyadh_Supplies.png",
            "Al-Riyadh Office Supplies - فاتورة ضريبية مبسطة",
            "Bilingual Arabic/English SAR invoice (15% VAT, Verified)",
        ),
        (
            "INV-2026-3095_Delta_Logistics.png",
            "Delta Freight & Logistics Corp - USD Freight Bill",
            "USD freight invoice with intentional +50.00 Math Mismatch",
        ),
    ]

    samples: list[SampleFile] = []
    for filename, subtitle, description in specs:
        truth = SAMPLE_INVOICE_GROUND_TRUTH[filename]
        png_bytes = _render_invoice_png(truth, subtitle)
        samples.append(
            SampleFile(
                name=filename,
                mime_type="image/png",
                data=png_bytes,
                description=description,
            )
        )
    return samples

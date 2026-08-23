"""PDF assessment report generation (Feature 3).

Renders a PDF entirely from an already-computed PredictResponse (the exact
JSON shape returned by POST /api/v1/predict, which the frontend already
holds after a successful analysis) - no new model inference, no filesystem
access, no duplicate calculation of anything Feature 1 (change_analysis)
or the base prediction already computed. Pure presentation layer.
"""

import base64
import binascii
import io
from datetime import datetime, timezone
from uuid import uuid4
from xml.sax.saxutils import escape

from PIL import Image as PILImage, UnidentifiedImageError
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from api.schemas import PredictResponse

# App accent palette, reused from frontend/static/css/style.css so the PDF
# doesn't invent a different color language.
ACCENT = colors.HexColor("#3b82f6")
TEXT_MUTED = colors.HexColor("#6b7280")
BORDER = colors.HexColor("#d1d5db")
DAMAGE_COLORS = {
    "no-damage": colors.HexColor("#228b22"),
    "minor-damage": colors.HexColor("#f0d228"),
    "major-damage": colors.HexColor("#ff8c00"),
    "destroyed": colors.HexColor("#dc1414"),
}
LEVEL_COLORS = {
    "LOW": colors.HexColor("#228b22"),
    "MODERATE": colors.HexColor("#c9a400"),
    "HIGH": colors.HexColor("#ff8c00"),
    "CRITICAL": colors.HexColor("#dc1414"),
    "NONE": TEXT_MUTED,
    "N/A": TEXT_MUTED,
}

PAGE_SIZE = letter
MARGIN = 0.65 * inch
CONTENT_WIDTH = PAGE_SIZE[0] - 2 * MARGIN


class ReportGenerationError(Exception):
    """Raised for any problem building the PDF - caught by the route and
    turned into a clean 400/500, never left to crash the server."""


def _decode_b64_image(b64_str: str, field_name: str) -> PILImage.Image:
    try:
        raw = base64.b64decode(b64_str, validate=True)
        return PILImage.open(io.BytesIO(raw)).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise ReportGenerationError(f"Could not decode image '{field_name}': {e}") from e


REPORT_IMAGE_MAX_PX = 700  # downsampled for the PDF only - the API's own
# PNG responses (full resolution, lossless) are unaffected by this.


def _rl_image(pil_img: PILImage.Image, width_in: float):
    """PIL image -> reportlab Image flowable, aspect-ratio preserved.

    Downsampled and JPEG-recompressed for the PDF specifically: these are
    photographic satellite images, so lossy compression at a report-viewing
    resolution is appropriate and keeps the PDF a reasonable download size
    (full-resolution lossless PNGs are still what the JSON API returns).
    """
    if max(pil_img.size) > REPORT_IMAGE_MAX_PX:
        scale = REPORT_IMAGE_MAX_PX / max(pil_img.size)
        new_size = (round(pil_img.width * scale), round(pil_img.height * scale))
        pil_img = pil_img.resize(new_size, PILImage.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    aspect = pil_img.height / pil_img.width
    return RLImage(buf, width=width_in * inch, height=width_in * inch * aspect)


def _styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("ReportTitle", parent=base["Title"], fontSize=20, textColor=ACCENT, spaceAfter=2),
        "subtitle": ParagraphStyle("ReportSubtitle", parent=base["Normal"], fontSize=11, textColor=TEXT_MUTED, spaceAfter=10),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontSize=14, textColor=ACCENT, spaceBefore=16, spaceAfter=8),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontSize=9.5, leading=13),
        "caption": ParagraphStyle("Caption", parent=base["Normal"], fontSize=8.5, textColor=TEXT_MUTED, alignment=1, spaceBefore=4),
        "meta": ParagraphStyle("Meta", parent=base["Normal"], fontSize=9, textColor=TEXT_MUTED),
        "disclaimer": ParagraphStyle("Disclaimer", parent=base["Normal"], fontSize=8.5, textColor=TEXT_MUTED, leading=12),
    }
    return styles


_KV_KEY_STYLE = ParagraphStyle(
    "KVKey", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=colors.HexColor("#111827")
)
_KV_VALUE_STYLE = ParagraphStyle(
    "KVValue", fontName="Helvetica", fontSize=9.5, leading=12, textColor=colors.HexColor("#111827")
)


def _kv_table(rows: list[tuple[str, str]], col_widths=None) -> Table:
    # Cell values are wrapped in Paragraph (not left as raw strings) so long
    # text word-wraps within the column width. Plain strings in a reportlab
    # Table are drawn as single-line text and get silently truncated once
    # they exceed the cell width instead of wrapping - e.g. the Stage 2
    # architecture description used to render as "...5-class damage seg"
    # with the rest of the word cut off.
    col_widths = col_widths or [CONTENT_WIDTH * 0.42, CONTENT_WIDTH * 0.58]
    wrapped = [
        [Paragraph(escape(str(k)), _KV_KEY_STYLE), Paragraph(escape(str(v)), _KV_VALUE_STYLE)] for k, v in rows
    ]
    t = Table(wrapped, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return t


def _image_row(items: list[tuple[str, PILImage.Image]], styles) -> Table:
    """items: [(caption, PIL image), ...] - 1 or 2 per row, side by side."""
    width_in = (CONTENT_WIDTH / inch) / len(items) - 0.15
    cells = []
    for caption, pil_img in items:
        cell = [_rl_image(pil_img, width_in), Paragraph(caption, styles["caption"])]
        cells.append(cell)
    t = Table([cells], colWidths=[CONTENT_WIDTH / len(items)] * len(items), hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    return t


def _pct(fraction: float) -> str:
    return f"{fraction * 100:.1f}%"


def _hex(c: colors.Color) -> str:
    return "#%02x%02x%02x" % (round(c.red * 255), round(c.green * 255), round(c.blue * 255))


def _damage_table(data: PredictResponse, styles) -> Table:
    header = ["Damage Class", "Pixels", "% of Image"]
    rows = [header]
    for c in data.damage.per_class:
        rows.append([c.class_name.replace("-", " ").title(), f"{c.pixel_count:,}", _pct(c.pixel_fraction)])
    t = Table(rows, colWidths=[CONTENT_WIDTH * 0.4, CONTENT_WIDTH * 0.3, CONTENT_WIDTH * 0.3], hAlign="LEFT")
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, BORDER),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ]
    for i, c in enumerate(data.damage.per_class, start=1):
        color = DAMAGE_COLORS.get(c.class_name)
        if color:
            style.append(("TEXTCOLOR", (0, i), (0, i), color))
    t.setStyle(TableStyle(style))
    return t


class _NumberedCanvas(pdfcanvas.Canvas):
    """Buffers pages so the footer can show 'Page X of Y' - standard
    reportlab two-pass pattern."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total)
            super().showPage()
        super().save()

    def _draw_footer(self, total_pages: int):
        self.setFont("Helvetica", 8)
        self.setFillColor(TEXT_MUTED)
        self.drawString(MARGIN, 0.4 * inch, "DisasterVision AI — model-generated estimate, not a verified damage report")
        self.drawRightString(
            PAGE_SIZE[0] - MARGIN, 0.4 * inch, f"Page {self._pageNumber} of {total_pages}"
        )


def generate_report_pdf(data: PredictResponse) -> bytes:
    try:
        styles = _styles()
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=PAGE_SIZE,
            leftMargin=MARGIN,
            rightMargin=MARGIN,
            topMargin=MARGIN,
            bottomMargin=0.7 * inch,
            title="DisasterVision AI Assessment Report",
        )

        report_id = uuid4().hex[:10].upper()
        generated_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

        story = []

        # ---------- 1. Header ----------
        header_block = [
            Paragraph("DisasterVision AI", styles["title"]),
            Paragraph("Automated Disaster Assessment Report", styles["subtitle"]),
            _kv_table(
                [
                    ["Report generated", generated_at],
                    ["Report ID", report_id],
                    ["Image resolution", f"{data.image.width} × {data.image.height} px"],
                    ["Inference time", f"{data.inference_time_sec:.2f}s"],
                ]
            ),
            Spacer(1, 4),
            Paragraph(
                "Report ID is generated at report-export time as a document reference; it does not "
                "identify a persisted analysis record.",
                styles["caption"],
            ),
        ]
        story.append(KeepTogether(header_block))

        # ---------- 2 & 3. Input images + model visualizations ----------
        pre_img = _decode_b64_image(data.visualizations.original_pre, "original_pre")
        post_img = _decode_b64_image(data.visualizations.original_post, "original_post")
        story.append(
            KeepTogether(
                [
                    Paragraph("Input Images", styles["h2"]),
                    _image_row([("Pre-Disaster", pre_img), ("Post-Disaster", post_img)], styles),
                ]
            )
        )

        building_img = _decode_b64_image(data.visualizations.building_overlay, "building_overlay")
        damage_img = _decode_b64_image(data.visualizations.damage_overlay, "damage_overlay")
        story.append(
            KeepTogether(
                [
                    Paragraph("Model Visualizations", styles["h2"]),
                    _image_row(
                        [("Building Localization", building_img), ("Damage Segmentation / Severity Map", damage_img)],
                        styles,
                    ),
                ]
            )
        )
        story.append(Spacer(1, 8))
        combined_img = _decode_b64_image(data.visualizations.combined_overlay, "combined_overlay")
        row2 = [("Combined Overlay", combined_img)]
        if data.visualizations.change_map:
            row2.append(("Before vs After Change Map", _decode_b64_image(data.visualizations.change_map, "change_map")))
        story.append(_image_row(row2, styles))

        # ---------- 4. Damage breakdown ----------
        story.append(
            KeepTogether([Paragraph("Damage Breakdown", styles["h2"]), _damage_table(data, styles)])
        )

        story.append(PageBreak())

        # ---------- 5. Change analysis (Feature 1, reused) ----------
        ca = data.change_analysis
        if ca.available:
            change_block = [
                Paragraph("Before vs After Change Analysis", styles["h2"]),
                _kv_table(
                    [
                        ["Detected building area", _pct(ca.detected_building_area_fraction)],
                        ["Unchanged building area", _pct(ca.unchanged_building_fraction)],
                        ["Affected building area", _pct(ca.affected_building_fraction)],
                        ["Major + Destroyed area", _pct(ca.major_destroyed_fraction)],
                        ["Overall change level", ca.overall_change_level],
                    ]
                ),
            ]
        else:
            change_block = [
                Paragraph("Before vs After Change Analysis", styles["h2"]),
                Paragraph(ca.message or "Change analysis was not available for this pair.", styles["body"]),
            ]
        story.append(KeepTogether(change_block))

        # ---------- 6. Severity assessment (Feature 2, reused) ----------
        sev = data.severity
        if sev.available:
            level_color = LEVEL_COLORS.get(sev.severity_label, TEXT_MUTED)
            severity_block = [
                Paragraph("Severity Assessment", styles["h2"]),
                Paragraph(
                    f"Model-Derived Severity Score: <b>{sev.severity_score:.1f} / 100</b> — "
                    f"<font color='{_hex(level_color)}'><b>{sev.severity_label}</b></font>",
                    styles["body"],
                ),
                Spacer(1, 6),
                _kv_table(
                    [
                        ["Buildings detected", f"{sev.buildings_detected:,}"],
                        ["Classified building pixels", f"{sev.classified_building_pixels:,}"],
                        [
                            "Weights (no/minor/major/destroyed)",
                            f"{sev.weights['no-damage']:.0f} / {sev.weights['minor-damage']:.0f} / "
                            f"{sev.weights['major-damage']:.0f} / {sev.weights['destroyed']:.0f}",
                        ],
                        [
                            "Level thresholds (LOW/MODERATE/HIGH)",
                            f"{sev.level_thresholds['LOW']:.0f} / {sev.level_thresholds['MODERATE']:.0f} / "
                            f"{sev.level_thresholds['HIGH']:.0f} (CRITICAL ≥ {sev.level_thresholds['HIGH']:.0f})",
                        ],
                    ]
                ),
            ]
        else:
            severity_block = [
                Paragraph("Severity Assessment", styles["h2"]),
                Paragraph(sev.message or "Severity assessment was not available for this pair.", styles["body"]),
            ]
        story.append(KeepTogether(severity_block))

        # ---------- 7. Model information ----------
        model_info_block = [
            Paragraph("Model Information", styles["h2"]),
            _kv_table(
                [
                    ["Stage 1 architecture", "U-Net, ResNet34 encoder (ImageNet-pretrained) - binary building localization"],
                    ["Stage 1 checkpoint", f"epoch {data.model_info.stage1_epoch}"],
                    [
                        "Stage 2 architecture",
                        "Siamese U-Net, shared ResNet34 encoder (pre+post pair) - 5-class damage segmentation",
                    ],
                    ["Stage 2 checkpoint", f"epoch {data.model_info.stage2_epoch}"],
                    ["Inference device", data.model_info.device],
                    ["Building probability threshold", f"{data.building.threshold:.2f}"],
                ]
            ),
            Spacer(1, 4),
            Paragraph(
                "Checkpoint paths and exact training run identifiers are internal to the serving "
                "environment; epoch numbers above are the actual values reported by the loaded "
                "checkpoints at inference time.",
                styles["caption"],
            ),
        ]
        story.append(KeepTogether(model_info_block))

        # ---------- 8. Technical statistics ----------
        tech_stats_block = [
            Paragraph("Technical Statistics", styles["h2"]),
            _kv_table(
                [
                    ["Image dimensions", f"{data.image.width} × {data.image.height} px"],
                    ["Inference time", f"{data.inference_time_sec:.3f} s"],
                    ["Building pixel fraction", _pct(data.building.pixel_fraction)],
                    ["Mean Stage 1 building probability", _pct(data.building.mean_probability)],
                    [
                        "Damage pixels (minor / major / destroyed)",
                        ", ".join(
                            f"{c.pixel_count:,}"
                            for c in data.damage.per_class
                            if c.class_name in ("minor-damage", "major-damage", "destroyed")
                        ),
                    ],
                ]
            ),
            Spacer(1, 4),
            Paragraph(
                "No per-class confidence/probability statistic is reported beyond the Stage 1 mean "
                "building probability above - the current API does not expose per-pixel Stage 2 "
                "softmax confidence, so none is fabricated here.",
                styles["caption"],
            ),
        ]
        story.append(KeepTogether(tech_stats_block))

        # ---------- 9. Disclaimer ----------
        disclaimer_block = [
            Paragraph("Disclaimer", styles["h2"]),
            Paragraph(
                "This report is generated entirely by an automated machine learning pipeline "
                "(DisasterVision AI) and reflects model estimates only. It is <b>not</b> a verified "
                "disaster damage report, and the Model-Derived Severity Score is <b>not</b> an "
                "official structural safety, insurance, or disaster-risk rating. Predictions have "
                "known limitations (see the project documentation) and should not replace "
                "professional structural inspection, ground survey, or official emergency "
                "assessment. Do not use this report as the sole basis for safety, evacuation, "
                "insurance, or resource-allocation decisions.",
                styles["disclaimer"],
            ),
        ]
        story.append(KeepTogether(disclaimer_block))

        doc.build(story, canvasmaker=_NumberedCanvas)
        return buf.getvalue()

    except ReportGenerationError:
        raise
    except Exception as e:
        raise ReportGenerationError(f"PDF generation failed: {e}") from e

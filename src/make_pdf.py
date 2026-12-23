"""The one-page summary. Every number in it is read from the summary tables.

Run `python -m src.make_pdf`. It writes report/one_page.pdf.
"""

from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from src import charts
from src import config as c

PATH = c.REPORT / "one_page.pdf"
MARGIN = 40
INK, MUTED, RULE = HexColor("#191919"), HexColor("#666666"), HexColor("#c2c2c2")


def _fonts():
    """DejaVu Sans comes with matplotlib, so the page looks the same on every computer."""
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("Sans", folder / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("Sans-Bold", folder / "DejaVuSans-Bold.ttf"))
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold")


def _style(size, leading, colour=INK, font="Sans"):
    return ParagraphStyle("s", fontName=font, fontSize=size, leading=leading, textColor=colour)


def _write(page, text, style, x, y, width):
    """Draw a paragraph with its top at y. Returns the y below it."""
    paragraph = Paragraph(text, style)
    _, height = paragraph.wrap(width, 1000)
    if y - height < MARGIN - 14:
        raise ValueError("The text no longer fits on one page. Shorten it.")
    paragraph.drawOn(page, x, y - height)
    return y - height


def _column(page, title, points, x, y, width):
    y = _write(page, title, _style(12, 16, font="Sans-Bold"), x, y, width) - 5
    for point in points:
        y = _write(page, point, _style(10, 13.6), x, y, width) - 7
    return y


def words():
    """All the text on the page, with the numbers filled in from the tables."""
    table = charts.read("headline").query("fits == 'all'")
    table = table.set_index(["batch", "model", "overlap", "rule"])

    def error(model, overlap, rule="naive_90", batch="test", name="actual_error"):
        return f"{table.loc[(batch, model, overlap, rule), name]:.1%}"

    def share(model, overlap, rule, name, batch="test"):
        return f"{table.loc[(batch, model, overlap, rule), name]:.0%}"

    simple, bayes = c.REGRESSION, c.BAYES
    return {
        "question": "When should a marketing model say “I don’t know”?",
        "answer": (
            "When its channels move together and it has only a few years of sales to learn from. "
            "At high overlap a simple regression claimed that "
            f"<b>{error(simple, 0.8, name='claimed_error')}</b> of the budget shifts it recommended "
            f"were wrong. The real share was <b>{error(simple, 0.8)}</b>."
        ),
        "note": (
            "All data is synthetic: 300 simulated companies per dot, five channels, three years of "
            "weekly sales. Counting wrong decisions needs the right answer, and real sales data "
            "never gives it."
        ),
        "findings": [
            "<b>Overlap drives the error, and the regression does not notice.</b> Its claimed error "
            f"stays under 5% while its real error climbs from {error(simple, 0.0)} to "
            f"{error(simple, 0.95)}. The Bayesian model stays under 10% up to overlap 0.8, partly by "
            "refusing more often.",
            "<b>A tuned threshold works, at a price.</b> At overlap 0.5 it cut the Bayesian model’s "
            f"error from {error(bayes, 0.5)} to {error(bayes, 0.5, 'tuned')}, but kept only "
            f"{share(bayes, 0.5, 'tuned', 'gain_captured')} of the possible gain, against "
            f"{share(bayes, 0.5, 'always_act', 'gain_captured')} for always acting. From overlap 0.8 "
            "up no threshold could be shown to be safe. The honest answer there is “test first”.",
            "<b>It cannot fix a wrong picture of the market.</b> With hidden demand the same "
            f"threshold let through {error(bayes, 0.5, 'tuned', 'hidden_demand')} wrong moves. With "
            f"a confident wrong prior it was {error(bayes, 0.5, 'tuned', 'wrong_prior')}.",
        ],
        "limits": [
            "<b>These rates describe the simulation</b>, not a real company. Every setting is an "
            "assumption.",
            "<b>The Bayesian model is given the right curve shapes.</b> Real curves are unknown, so "
            "its real errors are probably higher.",
            "<b>A threshold travels only as far as the simulation resembles the company.</b> It was "
            "tuned where the truth is known.",
        ],
        "next": (
            "<b>With real data:</b> fit the model, simulate many companies that look like the real "
            "one, tune the threshold on those, apply it to the real recommendation, and check it "
            "against past experiments."
        ),
    }


def build_page(path=PATH):
    _fonts()
    text = words()
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = A4
    inner = width - 2 * MARGIN
    page = canvas.Canvas(str(path), pagesize=A4, invariant=True)
    page.setTitle("When should a marketing model say “I don’t know”?")

    y = height - MARGIN
    y = _write(page, text["question"], _style(16.4, 21, font="Sans-Bold"), MARGIN, y, inner) - 10
    y = _write(page, text["answer"], _style(12, 17.5), MARGIN, y, inner) - 8
    y = _write(page, text["note"], _style(10, 13.6, MUTED), MARGIN, y, inner) - 12

    picture = BytesIO()
    figure = charts.hero()
    figure.savefig(picture, dpi=220, bbox_inches="tight")
    plt.close(figure)
    picture.seek(0)
    image = ImageReader(picture)
    pixels_wide, pixels_high = image.getSize()
    tall = inner * pixels_high / pixels_wide
    page.drawImage(image, MARGIN, y - tall, inner, tall)
    y -= tall + 10

    gap = 22
    half = (inner - gap) / 2
    left = _column(page, "Three findings", text["findings"], MARGIN, y, half)
    right = _column(page, "Three limits", text["limits"], MARGIN + half + gap, y, half)
    y = min(left, right) - 4
    page.setStrokeColor(RULE)
    page.setLineWidth(0.6)
    page.line(MARGIN, y, width - MARGIN, y)
    _write(page, text["next"], _style(10, 13.6), MARGIN, y - 8, inner)
    page.showPage()
    page.save()
    return path


def main():
    print("Saved", build_page().relative_to(c.ROOT))


if __name__ == "__main__":
    main()

"""Every chart in the project. The notebooks draw these, and the README shows the same files.

Run `python -m src.charts` to redraw all of them from the saved summary tables.
Each function returns a figure. `save` writes it to results/charts.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

from src import config as c

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ORANGE, BLUE, GREY = "#f47230", "#257de0", "#8c8c8c"
COLOURS = {c.REGRESSION: ORANGE, c.BAYES: BLUE, c.REFERENCE: GREY}
CHANNEL_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
VERDICT_COLOURS = {"Move": "#008a17", "Test first": "#f2a600", "Hold": "#d9d9d9"}
SHORT = {
    c.REGRESSION: "Simple regression",
    c.BAYES: "Bayesian model",
    c.REFERENCE: "Regression given true curves",
}
USABLE = [c.REGRESSION, c.BAYES]  # the reference is not something anyone could use
ERROR_TOP = 0.62  # shared top of every error axis, so charts can be compared
DASHED = {"color": MUTED, "linewidth": 1.3, "linestyle": (0, (6, 4))}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",  # ships with matplotlib, so charts look alike everywhere
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "lines.linewidth": 2,
    }
)


# ---------------------------------------------------------------- helpers
def save(fig, name):
    c.CHARTS.mkdir(parents=True, exist_ok=True)
    path = c.CHARTS / f"{name}.png"
    fig.canvas.draw()  # lets the layout settle, so the file matches what a notebook shows
    fig.savefig(path, bbox_inches="tight")
    return path


def read(name):
    return pd.read_csv(c.SUMMARY / f"{name}.csv")


def headline_rows(rule, batch="test"):
    table = read("headline").fillna({"note": ""})
    return table[(table.batch == batch) & (table.rule == rule) & (table.fits == "all")]


def _panels(columns, width, height, rows=1, header=0.95, **options):
    """Panels with a strip above them (in inches) for the title, subtitle and legend."""
    total = height + header
    fig, axes = plt.subplots(
        rows, columns, figsize=(width, total), layout="constrained", squeeze=False, **options
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, height / total))
    return fig, axes.ravel()


def _header(fig, title, subtitle, handles=None, labels=None):
    inch = 1 / fig.get_figheight()
    fig.text(0.004, 1, title, fontsize=13.5, fontweight="bold", va="top")
    fig.text(0.004, 1 - 0.30 * inch, subtitle, fontsize=9.5, color=MUTED, va="top")
    if handles:
        fig.legend(
            handles, labels, loc="upper left", bbox_to_anchor=(0.004, 1 - 0.58 * inch),
            ncols=len(handles), fontsize=9, labelcolor=MUTED, borderpad=0, borderaxespad=0,
            handletextpad=0.6, columnspacing=1.6,
        )


def _dot(colour, marker="o", size=8):
    return Line2D([], [], marker=marker, linestyle="", color=colour, markersize=size)


def _line(colour, marker=None):
    return Line2D([], [], color=colour, marker=marker)


def _percent(axis, ticks=None):
    axis.set_major_formatter(lambda value, _: f"{value:.0%}")
    if ticks is not None:
        axis.set_ticks(ticks)


def _overlap_ticks(ax, extra=None):
    labels = [f"{overlap:g}\n{c.OVERLAP_NAMES[overlap]}" for overlap in c.OVERLAPS]
    if extra is not None:
        labels = [f"{label}\n{more}" for label, more in zip(labels, extra)]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, len(labels) - 0.4)
    ax.set_xlabel("Overlap between channels")


def _overlap_title(ax, overlap):
    ax.set_title(f"Overlap {overlap:g} ({c.OVERLAP_NAMES[overlap]})")


def _error_axis(ax):
    ax.set_ylim(0, ERROR_TOP)
    _percent(ax.yaxis)
    ax.axhline(c.TARGET_ERROR, zorder=1, **DASHED)


def _claimed_and_actual(ax, x, row, colour):
    """Hollow dot: claimed error. Filled dot: actual error. Soft bar: its 95% interval."""
    if row.note:
        words = f"{row.note}\n({row.moves} moves)" if row.moves else "never moves"
        ax.text(x, ERROR_TOP / 2, words, ha="center", va="center", color=MUTED, fontsize=8.5,
                rotation=90)
        return
    ax.plot([x, x], [row.claimed_error, row.actual_error], color=AXIS, linewidth=1.2, zorder=2)
    ax.plot([x, x], [row.actual_low, row.actual_high], color=colour, alpha=0.28, linewidth=9,
            solid_capstyle="butt", zorder=3)
    ax.plot(x, row.actual_error, "o", color=colour, markersize=9, zorder=5, clip_on=False)
    ax.plot(x, row.claimed_error, "o", markerfacecolor="white", markeredgecolor=colour,
            markeredgewidth=1.8, markersize=8, zorder=5, clip_on=False)
    ax.annotate(f"{row.actual_error:.1%}", (x, row.actual_error), xytext=(10, 0),
                textcoords="offset points", va="center", fontweight="bold", fontsize=10,
                path_effects=[withStroke(linewidth=3, foreground="white")], zorder=6)


def _claimed_and_actual_legend():
    hollow = _dot(MUTED)
    hollow.set(markerfacecolor="white", markeredgewidth=1.8)
    handles = [hollow, _dot(MUTED, size=9), Patch(facecolor=MUTED, alpha=0.28)]
    handles.append(Line2D([], [], **DASHED))
    labels = ["Claimed error", "Actual error", "95% interval"]
    return handles, labels + ["10%: the error that “90% confident” suggests"]


# ---------------------------------------------------------------- the main charts
def hero():
    """Claimed against actual error of the shifts recommended at 90% confidence."""
    rows = headline_rows("naive_90")
    fig, axes = _panels(2, 9.6, 4.0, sharey=True)
    for ax, model in zip(axes, USABLE):
        mine = rows[rows.model == model].sort_values("overlap")
        for x, row in enumerate(mine.itertuples()):
            _claimed_and_actual(ax, x, row, COLOURS[model])
        _error_axis(ax)
        _overlap_ticks(ax, [f"acts in {rate:.0%}" for rate in mine.action_rate])
        ax.set_title(SHORT[model])
    axes[0].set_ylabel("Share of recommended shifts that are wrong")
    _header(
        fig,
        "How often is a “90% confident” budget shift wrong?",
        "300 synthetic companies per overlap level. “Acts in” is the share of companies where "
        "the model recommends a shift.",
        *_claimed_and_actual_legend(),
    )
    return fig


def trade_off():
    """Error against how often the model is allowed to act, over all thresholds."""
    curve = read("tradeoff").fillna({"note": ""}).query("batch == 'test' and note == ''")
    tuned = headline_rows("tuned").query("note == ''")
    fig, axes = _panels(4, 12.0, 3.5, sharey=True)
    for ax, overlap in zip(axes, c.OVERLAPS):
        for model in [c.REFERENCE, *USABLE]:
            line = curve[(curve.model == model) & (curve.overlap == overlap)]
            ax.plot(line.action_rate, line.actual_error, color=COLOURS[model], zorder=3)
            naive = line[np.isclose(line.tau, c.NAIVE_TAU)]
            best = tuned[(tuned.model == model) & (tuned.overlap == overlap)]
            for spot, marker, size in ((naive, "o", 10), (best, "D", 9)):
                if not spot.empty:
                    ax.plot(spot.action_rate, spot.actual_error, marker, color=COLOURS[model],
                            markeredgecolor="white", markeredgewidth=1.5, markersize=size,
                            zorder=5, clip_on=False)
        if tuned[tuned.overlap == overlap].empty:
            ax.text(0.03, 0.56, "Tuned rule: never move", color=MUTED, fontsize=9.5)
        _error_axis(ax)
        ax.set_xlim(0, 1.02)
        _percent(ax.xaxis, [0, 0.25, 0.5, 0.75, 1.0])
        _overlap_title(ax, overlap)
        ax.set_xlabel("Companies where it moves")
    axes[0].set_ylabel("Actual error of those moves")
    models = [*USABLE, c.REFERENCE]
    _header(
        fig,
        "Refusing more often buys accuracy, and overlap raises the price",
        "Each line runs from a 60% threshold (right) to 99.9% (left). Settings with fewer than "
        "30 moves are not drawn.",
        [_line(COLOURS[m]) for m in models]
        + [_dot(MUTED, size=9), _dot(MUTED, "D"), Line2D([], [], **DASHED)],
        [SHORT[m] for m in models] + ["90% threshold", "Tuned threshold", "10% target"],
    )
    return fig


def calibration(batch="test"):
    """Claimed chance of a gain against how often it came true, over all 20 shifts."""
    table = read("calibration").query("batch == @batch")
    models = [c.BAYES] if batch == "control" else USABLE
    overlaps = sorted(table.overlap.unique())
    fig, axes = _panels(len(overlaps), max(3.0 * len(overlaps), 5.6), 3.1, sharey=True)
    for ax, overlap in zip(axes, overlaps):
        ax.plot([0, 1], [0, 1], **DASHED)
        for model in models:
            line = table[(table.model == model) & (table.overlap == overlap)]
            ax.plot(line.claimed, line.actual, "o-", color=COLOURS[model], markersize=6.5,
                    markeredgecolor="white", markeredgewidth=1.0)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Claimed chance of a gain")
        ax.set_anchor("NW")
        _percent(ax.xaxis, [0, 0.25, 0.5, 0.75, 1.0])
        _percent(ax.yaxis, [0, 0.25, 0.5, 0.75, 1.0])
        _overlap_title(ax, overlap)
    axes[0].set_ylabel("Share that truly gain")
    _header(
        fig,
        "When a model says 80%, is it right 80% of the time?",
        f"All 20 shifts of {c.BATCHES[batch]['companies']} companies per panel, grouped by "
        "claimed chance.",
        [_line(COLOURS[m], "o") for m in models] + [Line2D([], [], **DASHED)],
        [SHORT[m] for m in models] + ["Perfect honesty"],
    )
    return fig


def stress():
    """The same dots as the hero chart, when demand is hidden or the prior is wrong.

    Overlap 0.5 shows the tuned thresholds. At 0.8 the tuned rule never moves, so there
    is nothing to break, and the 90% threshold is shown instead.
    """
    settings = {"test": "Normal", "hidden_demand": "Hidden\ndemand", "wrong_prior": "Wrong\nprior"}
    views = [(0.5, "tuned", "tuned threshold"), (0.8, "naive_90", "90% threshold")]
    panels = [(model, *view) for view in views for model in USABLE]
    fig, axes = _panels(4, 12.0, 4.0, sharey=True)
    for ax, (model, overlap, rule, rule_name) in zip(axes, panels):
        ticks = []
        for x, (batch, label) in enumerate(settings.items()):
            if model == c.REGRESSION and batch == "wrong_prior":
                ax.text(x, ERROR_TOP / 2, "has no priors,\nso not affected", ha="center",
                        va="center", color=MUTED, fontsize=8.5, rotation=90)
                ticks.append(label)
                continue
            rows = headline_rows(rule, batch).query("model == @model and overlap == @overlap")
            row = next(rows.itertuples())
            _claimed_and_actual(ax, x, row, COLOURS[model])
            newline = "\n" if "\n" in label else "\n\n"
            ticks.append(f"{label}{newline}acts in {row.action_rate:.0%}")
        _error_axis(ax)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlim(-0.5, 2.8)
        ax.set_title(f"{SHORT[model]}\noverlap {overlap:g}, {rule_name}")
    axes[0].set_ylabel("Share of recommended shifts that are wrong")
    _header(
        fig,
        "What a stricter threshold can and cannot fix",
        "300 companies per dot. Thresholds were tuned on normal companies and are not re-tuned. "
        "At overlap 0.8 the tuned rule never moves, so the 90% threshold is shown.",
        *_claimed_and_actual_legend(),
    )
    return fig


def gain():
    """What caution costs: share of the possible gain each rule keeps."""
    rules = [("always_act", "Always act", 0.30), ("naive_90", "90% threshold", 0.60)]
    rules.append(("tuned", "Tuned threshold", 1.0))
    fig, axes = _panels(2, 9.6, 3.5, sharey=True)
    for ax, model in zip(axes, USABLE):
        for offset, (rule, _, strength) in zip((-0.25, 0, 0.25), rules):
            rows = headline_rows(rule).query("model == @model").sort_values("overlap")
            x = np.arange(len(rows)) + offset
            ax.bar(x, rows.gain_captured, width=0.23, color=COLOURS[model], alpha=strength)
            for position, value in zip(x, rows.gain_captured):
                ax.text(position, max(value, 0) + 0.012, f"{value:.0%}", ha="center",
                        va="bottom", fontsize=7.8)
        ax.axhline(0, color=AXIS, linewidth=1)
        _percent(ax.yaxis)
        _overlap_ticks(ax)
        ax.set_title(SHORT[model])
    axes[0].set_ylabel("Share of possible gain kept")
    _header(
        fig,
        "What caution costs",
        "Total true gain of the recommended shifts, as a share of what perfect knowledge would "
        "earn (100%).",
        [Patch(facecolor=MUTED, alpha=strength) for _, _, strength in rules],
        [label for _, label, _ in rules],
    )
    return fig


def verdict_mix(rule="tuned"):
    """Share of shifts marked Move, Test first and Hold."""
    table = read("verdict_mix").query("batch == 'test' and rule == @rule")
    table = table[np.isclose(table.test_first_level, c.TEST_FIRST_LEVEL, atol=1e-3)]
    parts = [("move", "Move"), ("test_first", "Test first"), ("hold", "Hold")]
    fig, axes = _panels(2, 9.6, 3.5, sharey=True)
    for ax, model in zip(axes, USABLE):
        mine = table[table.model == model].sort_values("overlap")
        base = np.zeros(len(mine))
        for column, label in parts:
            share = mine[column].to_numpy()
            ax.bar(range(len(mine)), share, bottom=base, width=0.42, linewidth=1.6,
                   edgecolor="white", color=VERDICT_COLOURS[label])
            for x, (start, value) in enumerate(zip(base, share)):
                if value >= 0.07:
                    ax.text(x, start + value / 2, f"{value:.0%}", ha="center", va="center",
                            color="white" if label == "Move" else INK, fontsize=9)
                elif label == "Move":
                    ax.annotate(f"{value:.1%}" if value else "none", (x + 0.21, value / 2),
                                xytext=(4, 5), textcoords="offset points", va="center",
                                fontsize=9)
            base += share
        ax.set_ylim(0, 1)
        _percent(ax.yaxis)
        ax.grid(False)
        _overlap_ticks(ax)
        ax.set_title(SHORT[model])
    axes[0].set_ylabel("Share of all 20 shifts")
    used = "the tuned thresholds" if rule == "tuned" else "a 90% threshold"
    _header(
        fig,
        "What the three-way rule says",
        f"Every shift of 300 test companies per level, using {used}.",
        [Patch(facecolor=VERDICT_COLOURS[label]) for _, label in parts],
        [label for _, label in parts],
    )
    return fig


def roi_coverage():
    """Do the 90% ROI intervals contain the true ROI 90% of the time? By channel."""
    table = read("roi_coverage").query("batch == 'test' and channel != 'all'")
    channels = c.CHANNELS[::-1]
    fig, axes = _panels(4, 12.0, 3.1, sharey=True)
    for ax, overlap in zip(axes, c.OVERLAPS):
        for shift, model in zip((0.16, -0.16), USABLE):
            mine = table[(table.model == model) & (table.overlap == overlap)]
            mine = mine.set_index("channel").loc[channels]
            y = np.arange(len(channels)) + shift
            ax.hlines(y, mine.coverage_low, mine.coverage_high, color=COLOURS[model],
                      alpha=0.28, linewidth=7)
            ax.plot(mine.coverage, y, "o", color=COLOURS[model], markersize=8,
                    markeredgecolor="white", markeredgewidth=1.0, clip_on=False, zorder=4)
        ax.axvline(0.9, zorder=1, **DASHED)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_yticks(range(len(channels)), [c.CHANNEL_NAMES[name] for name in channels])
        ax.set_xlim(0.7, 1.0)
        _percent(ax.xaxis, [0.7, 0.8, 0.9, 1.0])
        _overlap_title(ax, overlap)
        ax.set_xlabel("Intervals containing the true ROI")
    _header(
        fig,
        "Can the channel ROI ranges be trusted?",
        "How often each model’s 90% ROI interval contains the channel’s true ROI. 300 companies "
        "per dot.",
        [_dot(COLOURS[m]) for m in USABLE]
        + [Patch(facecolor=MUTED, alpha=0.28), Line2D([], [], **DASHED)],
        [SHORT[m] for m in USABLE] + ["95% interval", "Promised: 90%"],
    )
    return fig


def pilot():
    """Overlap alone, with the curves known: the headline shift, and one fixed in advance."""
    rows = read("pilot").query("model == @c.REFERENCE").sort_values("overlap")
    x = np.arange(len(rows))
    fig, (ax,) = _panels(1, 7.2, 3.7)
    ax.vlines(x, rows.fixed_actual_low, rows.fixed_actual_high, color=GREY, alpha=0.35, linewidth=7)
    ax.vlines(x, rows.actual_low, rows.actual_high, color=INK, alpha=0.35, linewidth=7)
    ax.plot(x, rows.fixed_actual_error, "s-", color=GREY, markersize=7)
    ax.plot(x, rows.actual_error, "o-", color=INK, markersize=7)
    ax.plot(x, rows.claimed_error, "o-", color=INK, markersize=7, markerfacecolor="white",
            markeredgewidth=1.6, linewidth=1.2)
    ax.set_ylim(0, 0.5)
    _percent(ax.yaxis)
    _overlap_ticks(ax)
    ax.set_ylabel("Share of shifts that are wrong")
    hollow = _dot(INK)
    hollow.set(markerfacecolor="white", markeredgewidth=1.6)
    _header(
        fig,
        "Weak data does the damage, not picking a winner",
        "Regression given the true curves, acting at 90%. 5,000 companies per level.",
        [_dot(INK), _dot(GREY, "s"), hollow],
        ["Actual, best of 20 shifts", "Actual, one shift fixed in advance", "Claimed"],
    )
    return fig


# ---------------------------------------------------------------- one company
def company_overlap(seed=1, dataset=0):
    """Weekly spend of the same company with no overlap and with extreme overlap."""
    from src.simulate import make_company, vif

    fig, axes = _panels(1, 9.6, 4.8, rows=2, sharex=True, sharey=True)
    weeks = np.arange(1, c.N_WEEKS + 1)
    for ax, overlap in zip(axes, (0.0, 0.95)):
        company = make_company(seed, dataset, overlap)
        for column, colour in enumerate(CHANNEL_COLOURS):
            ax.plot(weeks, company.spend_index[:, column], color=colour, linewidth=1.4)
        average = vif(np.log(company.spend)).mean()
        ax.set_title(f"Overlap {overlap:g}, average VIF {average:.1f}")
        ax.set_ylabel("Spend (1 = normal week)")
        ax.set_xlim(1, c.N_WEEKS)
    axes[1].set_xlabel("Week")
    _header(
        fig,
        "The same company, with channels that move apart or together",
        "When every line moves at once, sales cannot say which channel did the work.",
        [_line(colour) for colour in CHANNEL_COLOURS],
        [c.CHANNEL_NAMES[name] for name in c.CHANNELS],
    )
    return fig


def response_curves():
    """The two curves behind every company: carryover and diminishing returns."""
    from src.curves import adstock, saturation

    fig, (left, right) = _panels(2, 9.6, 3.2, header=0.62)
    spike = np.zeros((c.ADSTOCK_WEEKS, 5))
    spike[0] = 1
    fading = adstock(spike, c.CARRYOVER_CENTRE)
    for column, (name, colour) in enumerate(zip(c.CHANNELS, CHANNEL_COLOURS)):
        left.plot(range(c.ADSTOCK_WEEKS), fading[:, column], "o-", color=colour, markersize=5,
                  label=c.CHANNEL_NAMES[name])
    left.set(title="Carryover", xlabel="Weeks after the spend", ylabel="Share of the effect")
    left.legend(fontsize=9, labelcolor=MUTED)
    _percent(left.yaxis)

    spend = np.linspace(0, 3, 100)
    for lam, strength in ((2.5, 1.0), (1.5, 0.65), (0.7, 0.35)):
        right.plot(spend, saturation(spend, lam), color=INK, alpha=strength, label=f"λ = {lam}")
    right.legend(loc="lower right", fontsize=9, labelcolor=MUTED)
    right.axvline(1, **DASHED)
    right.annotate("a normal week", (1, 0.02), xytext=(5, 0), textcoords="offset points",
                   fontsize=9, color=MUTED)
    right.set(title="Diminishing returns", xlabel="Spend (1 = normal week)", xlim=(0, 3),
              ylim=(0, 1.02), ylabel="Effect, share of the maximum")
    _header(fig, "How spend turns into sales", "The same two formulas PyMC-Marketing uses.")
    return fig


def interval_widths(seed=1, companies=300):
    """Width and honesty of the reference regression's 90% ROI intervals, per overlap."""
    from src.regression import fit_reference, roi_intervals
    from src.simulate import make_company

    rows = []
    for overlap in c.OVERLAPS:
        for dataset in range(companies):
            company = make_company(seed, dataset, overlap)
            roi, truth = roi_intervals(fit_reference(company)), company.truth.roi
            for i, channel in enumerate(c.CHANNELS):
                covered = roi["roi_low"][i] <= truth[i] <= roi["roi_high"][i]
                width = roi["roi_high"][i] - roi["roi_low"][i]
                rows.append((overlap, channel, width, covered))
    return pd.DataFrame(rows, columns=["overlap", "channel", "width", "covered"])


def overlap_and_certainty(widths=None):
    """The more the channels overlap, the wider an honest interval has to be."""
    widths = interval_widths() if widths is None else widths
    typical = widths.pivot_table(index="overlap", columns="channel", values="width", aggfunc="median")
    covered = widths.groupby("overlap").covered.mean()
    fig, (ax,) = _panels(1, 8.4, 3.6)
    for name, colour in zip(c.CHANNELS, CHANNEL_COLOURS):
        ax.plot(range(len(typical)), typical[name], "o-", color=colour, markersize=6)
    ax.set_ylim(0)
    _overlap_ticks(ax, [f"{share:.0%} contain\nthe true ROI" for share in covered])
    ax.set_ylabel("Width of the interval, £ per £1")
    _header(
        fig,
        "Overlap makes an honest model less certain",
        "Typical 90% ROI interval over 300 companies, from a regression given the true curves.",
        [_line(colour, "o") for colour in CHANNEL_COLOURS],
        [c.CHANNEL_NAMES[name] for name in c.CHANNELS],
    )
    return fig


def gain_beliefs(fit, draws, position):
    """What each model believes about the gain from one shift."""
    from scipy import stats

    from src.curves import shift_gain
    from src.regression import score_shifts

    a, b = (c.CHANNEL_NAMES[c.CHANNELS[i]] for i in c.SHIFTS[position])
    gains = shift_gain(draws.beta, draws.lam).reshape(-1, len(c.SHIFTS))[:, position]
    scores = {name: values[position] for name, values in score_shifts(fit).items()}
    centre = scores["mean_gain"]
    se = centre / stats.t.ppf(scores["p_gain"], fit.dof)
    low = min(np.quantile(gains, 0.001), centre - 3 * se, -2)
    high = max(np.quantile(gains, 0.999), centre + 3 * se, 3)
    x = np.linspace(low, high, 300)

    fig, (ax,) = _panels(1, 8.4, 3.3)
    ax.hist(gains, bins=60, range=(low, high), density=True, color=BLUE, alpha=0.35)
    ax.plot(x, stats.t.pdf((x - centre) / se, fit.dof) / se, color=ORANGE)
    top = 1.12 * ax.get_ylim()[1]
    ax.set_ylim(0, top)
    for value, words, side in ((0, "no gain", -4), (c.MIN_WORTHWHILE_GAIN, "worth acting on", 4)):
        ax.axvline(value, **DASHED)
        ax.annotate(words, (value, top), xytext=(side, -4), textcoords="offset points",
                    ha="right" if side < 0 else "left", va="top", fontsize=9, color=MUTED)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel("Gain in weekly sales, £k")
    _header(
        fig,
        f"What each model believes about moving £4k a week from {a} to {b}",
        "Area to the right of a dashed line is the claimed chance of passing it.",
        [_line(ORANGE), Patch(facecolor=BLUE, alpha=0.35)],
        [SHORT[c.REGRESSION], f"{SHORT[c.BAYES]} ({len(gains):,} draws)"],
    )
    return fig


def verdict_grids(scores, truth=None, tau=c.NAIVE_TAU):
    """A 5 by 5 grid per model, from channel to channel, with a verdict in every cell.

    scores maps a model name to the output of its score_shifts function. With truth
    given, each cell also shows the true gain.
    """
    from src.decide import verdicts

    names = [c.CHANNEL_NAMES[name] for name in c.CHANNELS]
    fig, axes = _panels(len(scores), 6.0 * len(scores), 3.7, sharey=True)
    for ax, (model, found) in zip(axes, scores.items()):
        verdict = verdicts(found["p_gain"], found["mean_gain"], found["p_worth"], tau)
        for position, (a, b) in enumerate(c.SHIFTS):
            word = str(verdict[position])
            ink = "white" if word == "Move" else INK
            ax.add_patch(plt.Rectangle((b - 0.48, a - 0.47), 0.96, 0.94, linewidth=0,
                                       facecolor=VERDICT_COLOURS[word]))
            below = f"{found['p_gain'][position]:.0%} sure"
            if truth is not None:
                sign = "−" if truth[position] < 0 else "+"
                below = f"truly {sign}£{abs(truth[position]):.1f}k"
            ax.text(b, a - 0.14, word, ha="center", va="center", color=ink, fontsize=9.5,
                    fontweight="bold")
            ax.text(b, a + 0.20, below, ha="center", va="center", color=ink, fontsize=8.5)
        ax.set(xlim=(-0.5, 4.5), ylim=(4.5, -0.5))
        ax.set_xticks(range(5), names)
        ax.set_yticks(range(5), names)
        ax.spines["bottom"].set_visible(False)
        ax.grid(False)
        ax.set_title(SHORT[model])
        ax.set_xlabel("Move £4k a week to")
    axes[0].set_ylabel("From")
    _header(
        fig,
        "Every possible shift, one company" + ("" if truth is None else ", with the truth"),
        f"Verdicts at a {tau:.0%} threshold.",
        [Patch(facecolor=colour) for colour in VERDICT_COLOURS.values()],
        list(VERDICT_COLOURS),
    )
    return fig


def residuals(fit):
    """What the regression could not explain, week by week. It should look like noise."""
    left_over = fit.residuals * c.BASE_SALES
    spread = left_over.std(ddof=c.N_WEEKS - fit.dof)
    fig, (ax,) = _panels(1, 9.6, 2.6, header=0.62)
    ax.axhspan(-2 * spread, 2 * spread, color=GREY, alpha=0.15, linewidth=0)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.plot(np.arange(1, len(left_over) + 1), left_over, "o", color=ORANGE, markersize=5)
    ax.set(xlabel="Week", ylabel="Actual minus fitted, £k", xlim=(0, len(left_over) + 1))
    _header(
        fig,
        "What the regression could not explain",
        "One dot per week. About 95% should fall in the grey band, with no pattern over time.",
    )
    return fig


def predictive_check(sales, predicted, title, subtitle):
    """The range of sales a model expects, with the actual sales on top."""
    low, middle, high = np.quantile(predicted, [0.05, 0.5, 0.95], axis=1)
    weeks = np.arange(1, len(sales) + 1)
    fig, (ax,) = _panels(1, 9.6, 3.0)
    ax.fill_between(weeks, low, high, color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(weeks, middle, color=BLUE, linewidth=1.6)
    ax.plot(weeks, sales, color=INK, linewidth=1.0)
    ax.set(xlabel="Week", ylabel="Sales, £k per week", xlim=(1, len(sales)))
    _header(
        fig, title, subtitle,
        [Patch(facecolor=BLUE, alpha=0.18), _line(BLUE), _line(INK)],
        ["Middle 90% of what the model expects", "Its middle guess", "Actual sales"],
    )
    return fig


def roi_estimates(company, estimates):
    """Each channel's estimated ROI with its 90% interval, beside the truth.

    estimates maps a model name to the output of its roi_intervals function.
    """
    rows = np.arange(5)[::-1]
    fig, (ax,) = _panels(1, 8.0, 3.2)
    shifts = np.linspace(0.17, -0.17, len(estimates)) if len(estimates) > 1 else [0]
    for shift, (model, roi) in zip(shifts, estimates.items()):
        ax.hlines(rows + shift, roi["roi_low"], roi["roi_high"], color=COLOURS[model],
                  alpha=0.30, linewidth=7)
        ax.plot(roi["roi_mean"], rows + shift, "o", color=COLOURS[model], markersize=8,
                markeredgecolor="white")
    ax.plot(company.truth.roi, rows, "|", color=INK, markersize=27, markeredgewidth=2.2)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(rows, [c.CHANNEL_NAMES[name] for name in c.CHANNELS])
    ax.set_ylim(-0.6, 4.6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("ROI: £ of sales per £1 spent")
    _header(
        fig,
        "Estimated ROI against the truth, one company",
        "Dots are estimates, soft bars are 90% intervals.",
        [_dot(COLOURS[model]) for model in estimates] + [_dot(INK, "|", 12)],
        [SHORT[model] for model in estimates] + ["True ROI"],
    )
    return fig


CHARTS = {
    "response_curves": response_curves,
    "company_overlap": company_overlap,
    "overlap_and_certainty": overlap_and_certainty,
    "pilot": pilot,
    "hero": hero,
    "trade_off": trade_off,
    "calibration": calibration,
    "stress": stress,
    "gain": gain,
    "verdict_mix": verdict_mix,
    "roi_coverage": roi_coverage,
}


def main():
    for name, draw in CHARTS.items():
        fig = draw()
        print("Saved", save(fig, name).relative_to(c.ROOT))
        plt.close(fig)


if __name__ == "__main__":
    main()

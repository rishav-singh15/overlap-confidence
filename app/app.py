"""When should a marketing model say "I don't know"?

A small app that reads the saved tables in results/summary. It never fits a model and
uses nothing from src, so it needs only streamlit and pandas.

    streamlit run app/app.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary"
REPO = ""  # paste the GitHub address here to show a link on the last tab

CHANNELS = {
    "reps": "Rep visits",
    "email": "Email",
    "webinars": "Webinars",
    "congresses": "Congresses",
    "display": "Display",
}
MODELS = {
    "regression": "Simple regression",
    "bayes": "Bayesian model",
    "regression_true_curves": "Regression given the true curves",
}
USABLE = ["regression", "bayes"]
OVERLAPS = {0.0: "none", 0.5: "mild", 0.8: "high", 0.95: "extreme"}
COLOURS = {"regression": "#f47230", "bayes": "#257de0", "regression_true_curves": "#8c8c8c"}
VERDICT_COLOURS = {"Move": "#008a17", "Test first": "#f2a600", "Hold": "#d9d9d9"}
INK, MUTED = "#191919", "#666666"


@st.cache_data
def read(name):
    return pd.read_csv(SUMMARY / f"{name}.csv")


def percent(value, digits=0):
    return "–" if pd.isna(value) else f"{value:.{digits}%}"


def pounds(value):
    """£3.2k, with a proper minus sign."""
    return f"{'−' if value < 0 else ''}£{abs(value):.1f}k"


def overlap_label(overlap):
    return f"{overlap:g} ({OVERLAPS[overlap]})"


def headline(batch="test", rule="naive_90"):
    table = read("headline").fillna({"note": ""})
    return table[(table.batch == batch) & (table.rule == rule) & (table.fits == "all")]


def note_for(row):
    """What to print where an error rate would be misleading."""
    if row.moves == 0:
        return "never moves"
    return f"{row.note}\n({row.moves} moves)" if row.note else ""


def sentence(words):
    return words.replace("\n", " ").capitalize()


# ---------------------------------------------------------------- charts
def claimed_and_actual(rows, x, x_order, x_title, colour, height=330):
    """Hollow dot: claimed error. Filled dot: actual error. Bar: 95% interval."""
    rows = rows.assign(words=[note_for(row) for row in rows.itertuples()], target=0.10)
    base = alt.Chart(rows).encode(
        x=alt.X(f"{x}:N", sort=x_order, title=x_title, axis=alt.Axis(labelAngle=0)),
        tooltip=[
            alt.Tooltip(f"{x}:N", title=x_title),
            alt.Tooltip("claimed_error:Q", format=".1%", title="Claimed error"),
            alt.Tooltip("actual_error:Q", format=".1%", title="Actual error"),
            alt.Tooltip("actual_low:Q", format=".1%", title="95% interval, low"),
            alt.Tooltip("actual_high:Q", format=".1%", title="95% interval, high"),
            alt.Tooltip("moves:Q", title="Shifts recommended"),
        ],
    )
    y = alt.Y(
        "actual_low:Q",
        title="Recommended shifts that are wrong",
        axis=alt.Axis(format="%", tickCount=6),
        scale=alt.Scale(domain=[0, 0.65]),
    )
    interval = base.mark_bar(size=12, opacity=0.28, color=colour).encode(y=y, y2="actual_high:Q")
    link = base.mark_rule(color="#c2c2c2").encode(y="claimed_error:Q", y2="actual_error:Q")
    actual = base.mark_point(size=130, filled=True, opacity=1, color=colour).encode(y="actual_error:Q")
    claimed = base.mark_point(size=95, filled=True, opacity=1, color="white", stroke=colour,
                              strokeWidth=2).encode(y="claimed_error:Q")
    value = base.mark_text(dx=28, fontWeight="bold", fontSize=13, color=INK).encode(
        y="actual_error:Q", text=alt.Text("actual_error:Q", format=".1%")
    )
    words = base.mark_text(color=MUTED, fontSize=12, lineBreak="\n").encode(
        y=alt.datum(0.25), text="words:N"
    )
    target = base.mark_rule(strokeDash=[6, 4], color=MUTED).encode(y="target:Q", x=alt.value(0),
                                                                   x2=alt.value("width"))
    return (target + interval + link + actual + claimed + value + words).properties(height=height)


def legend():
    st.caption(
        "Hollow dot: the error the model claimed. Filled dot: the error that really happened, "
        "with its 95% interval. Dashed line: 10%, the error that “90% confident” suggests."
    )


# ---------------------------------------------------------------- tab 1
def tab_result():
    overlap = st.select_slider(
        "How much do the channels move together?",
        options=list(OVERLAPS),
        value=0.8,
        format_func=overlap_label,
    )
    rows = headline().set_index(["model", "overlap"])
    simple = rows.loc[("regression", overlap)]
    st.markdown(
        f"### At overlap {overlap_label(overlap)}, the simple regression claimed a "
        f"{percent(simple.claimed_error, 1)} error on the shifts it recommended. "
        f"The real error was {percent(simple.actual_error, 1)}."
    )
    for column, model in zip(st.columns(2, gap="large"), USABLE):
        row = rows.loc[(model, overlap)]
        with column:
            st.markdown(f"**{MODELS[model]}**")
            claimed, actual, acts = st.columns(3)
            claimed.metric("Claimed error", percent(row.claimed_error, 1))
            actual.metric("Actual error", percent(row.actual_error, 1))
            acts.metric("Recommends a shift in", percent(row.action_rate))
            if note_for(row):
                st.caption(f"{sentence(note_for(row))} at this overlap.")
            mine = headline().query("model == @model").copy()
            mine["level"] = mine.overlap.map(overlap_label)
            order = [overlap_label(o) for o in OVERLAPS]
            chart = claimed_and_actual(mine, "level", order, "Overlap", COLOURS[model])
            st.altair_chart(chart, width="stretch")
    legend()
    st.info(
        "Synthetic data. Every company here is simulated, because counting wrong decisions "
        "needs the true answer, and real sales data never gives it."
    )


# ---------------------------------------------------------------- tab 2
def tab_trade_off():
    left, middle, right = st.columns([1, 1, 2], gap="large")
    model = left.radio("Model", list(MODELS), index=1, format_func=MODELS.get, key="trade-model")
    overlap = middle.radio("Overlap", list(OVERLAPS), index=2, format_func=overlap_label)
    curve = read("tradeoff").fillna({"note": ""}).query("batch == 'test'")
    taus = sorted(curve.tau.unique())
    tau = right.select_slider(
        "Only move when the model is at least this confident",
        options=taus,
        value=0.90,
        format_func=lambda t: f"{t:.1%}",
    )
    mine = curve[(curve.model == model) & (curve.overlap == overlap)]
    now = mine[np.isclose(mine.tau, tau)].iloc[0]
    boxes = st.columns(4)
    boxes[0].metric("Recommends a shift in", percent(now.action_rate))
    boxes[1].metric("Claimed error", percent(now.claimed_error, 1))
    boxes[2].metric("Actual error", percent(now.actual_error, 1))
    boxes[3].metric("Possible gain kept", percent(now.gain_captured))
    if note_for(now):
        st.caption(f"{sentence(note_for(now))}. No percentage is shown below 30 moves.")

    judged = mine[mine.note == ""].assign(threshold=lambda d: d.tau.map("{:.1%}".format))
    x = alt.X("action_rate:Q", title="Share of companies where it recommends a shift",
              axis=alt.Axis(format="%", tickCount=5), scale=alt.Scale(domain=[0, 1]))
    y = alt.Y("actual_error:Q", title="Actual error of those shifts",
              axis=alt.Axis(format="%", tickCount=6), scale=alt.Scale(domain=[0, 0.65]))
    tips = [
        alt.Tooltip("threshold:N", title="Threshold"),
        alt.Tooltip("action_rate:Q", format=".0%", title="Recommends in"),
        alt.Tooltip("actual_error:Q", format=".1%", title="Actual error"),
        alt.Tooltip("claimed_error:Q", format=".1%", title="Claimed error"),
        alt.Tooltip("gain_captured:Q", format=".0%", title="Gain kept"),
    ]
    line = alt.Chart(judged).mark_line(color=COLOURS[model], strokeWidth=2, order=True)
    line = line.encode(x=x, y=y, order="tau:Q")
    dots = alt.Chart(judged).mark_point(size=70, filled=True, opacity=1, color=COLOURS[model])
    dots = dots.encode(x=x, y=y, tooltip=tips)
    chosen = alt.Chart(judged[np.isclose(judged.tau, tau)]).mark_point(
        size=330, color=INK, strokeWidth=2
    )
    target = alt.Chart(pd.DataFrame({"y": [0.10]})).mark_rule(strokeDash=[6, 4], color=MUTED)
    st.altair_chart(
        (target.encode(y="y:Q") + line + dots + chosen.encode(x=x, y=y)).properties(height=340),
        width="stretch",
    )
    st.caption("Circle: the threshold you chose. Dashed line: the 10% target.")

    limits = read("thresholds").set_index(["model", "overlap"])
    best = limits.loc[(model, overlap), "tau"]
    if np.isinf(best):
        st.markdown(
            f"**No threshold up to 99.9% was shown to be safe for this model at overlap {overlap:g}.** "
            "The tuned rule is to never move, and to test instead."
        )
    else:
        st.markdown(
            f"**To be wrong at most 10% of the time here, demand {best:.1%} confidence.** "
            "That threshold was set on separate companies, before these results existed."
        )

    st.markdown("##### Would another definition of “Test first” change the picture?")
    mix = read("verdict_mix").query("batch == 'test' and rule == 'tuned'")
    mix = mix[(mix.model == model) & (mix.overlap == overlap)].copy()
    names = {0.25: "1 in 4", 0.333: "1 in 3 (used)", 0.5: "1 in 2"}
    mix["level"] = [names[min(names, key=lambda k: abs(k - v))] for v in mix.test_first_level]
    long = mix.melt("level", ["move", "test_first", "hold"], "verdict", "share")
    long["verdict"] = long.verdict.map({"move": "Move", "test_first": "Test first", "hold": "Hold"})
    long["rank"] = long.verdict.map(list(VERDICT_COLOURS).index)
    bars = alt.Chart(long).mark_bar(size=22, stroke="white", strokeWidth=2).encode(
        y=alt.Y("level:N", sort=list(names.values()), title="Chance of £1k needed"),
        x=alt.X("share:Q", axis=alt.Axis(format="%", tickCount=5), title="Share of all shifts",
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("verdict:N", title=None, sort=list(VERDICT_COLOURS),
                        scale=alt.Scale(domain=list(VERDICT_COLOURS),
                                        range=list(VERDICT_COLOURS.values())),
                        legend=alt.Legend(orient="top")),
        order="rank:Q",
        tooltip=["level:N", "verdict:N", alt.Tooltip("share:Q", format=".1%")],
    )
    st.altair_chart(bars.properties(height=240), width="stretch")


# ---------------------------------------------------------------- tab 3
def tab_stress():
    left, right = st.columns(2, gap="large")
    model = left.radio("Model", USABLE, index=1, format_func=MODELS.get, horizontal=True,
                       key="stress-model")
    overlap = right.radio("Overlap", [0.5, 0.8], format_func=overlap_label, horizontal=True,
                          key="stress-overlap")
    names = {
        "test": "Normal",
        "hidden_demand": "Hidden demand",
        "wrong_prior": "Wrong prior",
    }
    if model == "regression":
        names.pop("wrong_prior")
        st.caption("The regression has no priors, so the wrong-prior test does not apply to it.")
    rules = {"naive_90": "90% threshold", "tuned": "Tuned threshold"}
    for column, (rule, title) in zip(st.columns(2, gap="large"), rules.items()):
        rows = pd.concat([headline(batch, rule) for batch in names])
        rows = rows[(rows.model == model) & (rows.overlap == overlap)].copy()
        rows["setting"] = rows.batch.map(names)
        with column:
            st.markdown(f"**{title}**")
            chart = claimed_and_actual(rows, "setting", list(names.values()), "Setting",
                                       COLOURS[model])
            st.altair_chart(chart, width="stretch")
            show = rows.set_index("setting")[["action_rate", "gain_captured"]].rename_axis("Setting")
            show.columns = ["Recommends a shift in", "Possible gain kept"]
            st.dataframe(show.style.format("{:.0%}"), width="stretch")
    legend()
    st.markdown(
        "The same 300 companies in every setting. **Hidden demand** means spend rises when demand "
        "rises, and nobody told the model. **Wrong prior** means the model starts out confident "
        "that reps and congresses work and digital does not. The tuned thresholds were set on "
        "normal companies and are not re-tuned, because a real company would not know to do so. "
        "At overlap 0.8 the tuned rule never moves, so nothing can break it."
    )


# ---------------------------------------------------------------- tab 4
def tab_company():
    examples = read("examples")
    options = sorted(examples[["overlap", "dataset"]].drop_duplicates().itertuples(index=False, name=None))
    left, middle, right = st.columns([2, 1.4, 1.2], gap="large")
    overlap, dataset = left.selectbox(
        "Company",
        options,
        index=6,
        format_func=lambda pair: f"Overlap {overlap_label(pair[0])}, company {pair[1] + 1}",
    )
    model = middle.radio("Model", USABLE, index=1, format_func=MODELS.get, horizontal=True,
                         key="company-model")
    rule = right.radio("Threshold", ["naive", "tuned"], horizontal=True,
                       format_func={"naive": "90%", "tuned": "Tuned"}.get)
    rows = examples[
        (examples.overlap == overlap) & (examples.dataset == dataset) & (examples.model == model)
    ].copy()
    rows["verdict"] = rows[f"verdict_{rule}"]
    rows["From"], rows["To"] = rows["from"].map(CHANNELS), rows["to"].map(CHANNELS)

    st.markdown(f"#### {answer(rows)}")
    reveal = st.toggle("Reveal the truth", key=f"reveal-{overlap}-{dataset}-{model}-{rule}")
    rows["top"] = rows.verdict
    rows["bottom"] = [
        f"true gain {pounds(gain)}" if reveal else f"{chance:.0%} sure of a gain"
        for gain, chance in zip(rows.true_gain, rows.p_gain)
    ]
    order = list(CHANNELS.values())
    grid = alt.Chart(rows).encode(
        x=alt.X("To:N", sort=order, title="Move £4k a week to", scale=alt.Scale(domain=order),
                axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("From:N", sort=order, title="From", scale=alt.Scale(domain=order)),
        tooltip=[
            "From:N", "To:N", alt.Tooltip("verdict:N", title="Verdict"),
            alt.Tooltip("p_gain:Q", format=".1%", title="Claimed chance of a gain"),
            alt.Tooltip("mean_gain:Q", format=".1f", title="Expected gain, £k a week"),
            alt.Tooltip("p_worth:Q", format=".1%", title="Claimed chance of £1k or more"),
        ] + ([alt.Tooltip("true_gain:Q", format=".1f", title="True gain, £k a week")] if reveal else []),
    )
    cells = grid.mark_rect(stroke="white", strokeWidth=3, cornerRadius=4).encode(
        color=alt.Color("verdict:N", title=None, sort=list(VERDICT_COLOURS),
                        scale=alt.Scale(domain=list(VERDICT_COLOURS),
                                        range=list(VERDICT_COLOURS.values())),
                        legend=alt.Legend(orient="bottom")),
    )
    ink = alt.condition("datum.verdict == 'Move'", alt.value("white"), alt.value(INK))
    top = grid.mark_text(dy=-8, fontWeight="bold", fontSize=13).encode(text="top:N", color=ink)
    bottom = grid.mark_text(dy=10, fontSize=11.5).encode(text="bottom:N", color=ink)
    st.altair_chart((cells + top + bottom).properties(height=400), width="stretch")
    if reveal:
        st.markdown(truth(rows))
    st.caption(
        "These are the first three test companies at each overlap level, chosen by that rule and "
        "not for how they look. Guess first, then reveal."
    )


def best_move(rows):
    moves = rows[rows.verdict == "Move"]
    return None if moves.empty else moves.loc[moves.mean_gain.idxmax()]


def answer(rows):
    move = best_move(rows)
    if move is not None:
        return (
            f"The model says: move £4k a week from {move.From} to {move.To}. "
            f"It is {move.p_gain:.0%} sure this gains."
        )
    if (rows.verdict == "Test first").any():
        return "The model says: I don’t know. Test first."
    return "The model says: stay put."


def truth(rows):
    move, best = best_move(rows), rows.loc[rows.true_gain.idxmax()]
    ideal = (
        f"The best possible shift was {best.From} to {best.To}, worth {pounds(best.true_gain)} a week."
        if best.true_gain > 0
        else "No shift would have gained anything."
    )
    if move is None:
        return f"**It did not act.** {ideal}"
    outcome = "Right" if move.true_gain > 0 else "Wrong"
    return f"**{outcome}. That shift truly brings {pounds(move.true_gain)} a week.** {ideal}"


# ---------------------------------------------------------------- tab 5
def tab_method():
    st.markdown(
        """
#### The question
Marketing channels often run together: reps, emails and webinars all push the same campaign.
When everything moves at once, sales data cannot easily say which channel did the work. A model
will still say “move money from A to B, 90% confident”. How often is that wrong?

#### The method
1. Simulate companies whose true channel returns are known: five channels, 156 weeks.
2. Dial the overlap between channels from none to extreme.
3. Let two models score all 20 ways to move £4k a week from one channel to another.
4. Count how often the shift each model would act on truly loses money.
5. On separate companies, find the confidence threshold that keeps that error at or below 10%.
6. Check the threshold on fresh companies, then break the assumptions on purpose.

#### The rule
| Verdict | When |
|---|---|
| **Move** | The chance of a gain reaches the threshold, and the expected gain is at least £1k a week |
| **Test first** | Not a Move, but at least a 1 in 3 chance that the gain is £1k a week or more |
| **Hold** | Everything else |

#### The limits
- The data is synthetic. These error rates describe the simulation, not any real company.
- The Bayesian model is given the right curve shapes. Real curves are unknown, so real errors are
  probably higher.
- Refusing to answer does not fix hidden demand or a wrong prior. A model cannot doubt what it
  cannot see.
- The thresholds were tuned where the truth is known. On real data they are only as good as the match
  between the simulation and the company.

#### Where the ideas come from
- Chan and Perry, [Challenges and Opportunities in Media Mix Modeling](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/2d0395bc7d4d13ddedef54d744ba7748e8ba8dd1.pdf)
- Smith and Winkler, [The Optimizer’s Curse](https://fds.duke.edu/db/aas/stat/faculty/bob.winkler/publications/278471)
- Gelman and Carlin, [Beyond Power Calculations](https://sites.stat.columbia.edu/gelman/research/published/PPS551642_REV2.pdf)
- Jin and others, [Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects](https://research.google/pubs/bayesian-methods-for-media-mix-modeling-with-carryover-and-shape-effects/)
- Geifman and El-Yaniv, [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)
- Zhang and others, [Media Mix Model Calibration With Bayesian Priors](https://research.google/pubs/media-mix-model-calibration-with-bayesian-priors/)
"""
    )
    if REPO:
        st.markdown(f"#### The code\n[{REPO}]({REPO})")


def main():
    st.set_page_config(page_title="When should a model say “I don’t know”?", layout="wide")
    st.title("When should a marketing model say “I don’t know”?")
    tabs = {
        "The result": tab_result,
        "The trade-off": tab_trade_off,
        "Stress tests": tab_stress,
        "One company": tab_company,
        "How it works": tab_method,
    }
    for tab, draw in zip(st.tabs(list(tabs)), tabs.values()):
        with tab:
            draw()


main()

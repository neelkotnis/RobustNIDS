"""The dashboard: a Streamlit app, started with ``robustnids dashboard``.

Three pages (docs/SERVING.md, section 4):

- **Results**: the experiments' run records as charts and tables; works without
  the datasets or the service.
- **Score flows**: scores a CSV of flow records through the service and, if the
  file is labelled, reports detection per family and false alarms.
- **Evade**: perturbs one malicious flow within the threat model and shows how
  its score and flags change.

Settings come from environment variables set by the command:
``ROBUSTNIDS_SERVICE_URL``, ``ROBUSTNIDS_SAMPLE``, ``ROBUSTNIDS_REPORTS_DIR`` and
``ROBUSTNIDS_CONFIGS_DIR``.
"""

from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from robustnids.adversarial import attack
from robustnids.serving import evasion, results
from robustnids.serving.client import DEFAULT_URL, ServiceClient, ServiceError
from robustnids.serving.detector import FLAGS

SERVICE_URL = os.environ.get("ROBUSTNIDS_SERVICE_URL", DEFAULT_URL)
SAMPLE = os.environ.get(
    "ROBUSTNIDS_SAMPLE", "data/samples/random-forest-augmented-test.csv"
)
REPORTS_DIR = Path(os.environ.get("ROBUSTNIDS_REPORTS_DIR", "reports/experiments"))
CONFIGS_DIR = Path(os.environ.get("ROBUSTNIDS_CONFIGS_DIR", "configs/experiments"))

PAGES = ("Results", "Score flows", "Evade")
FLAG_LABELS = {"alert": "Alert", "strict_alert": "Strict alert", "review": "Review"}

# One colour per model, fixed, so a model keeps its colour on every chart.
# Categorical slots 1-5 of the reference palette, checked with the palette
# validator in both modes; each chart also offers its data as a table.
MODEL_ORDER = ("logreg", "random_forest", "xgboost", "mlp", "numpy_logreg")
MODEL_COLOURS = {
    "light": ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"),
    "dark": ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"),
}
SEQUENTIAL = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
NOT_SCORED = {"light": "#d4d4d4", "dark": "#4a4a4a"}
SURFACE = {"light": "#ffffff", "dark": "#0e1117"}
INK = {"light": "#191919", "dark": "#efefef"}


def _mode() -> str:
    theme = getattr(getattr(st, "context", None), "theme", None)
    return "dark" if getattr(theme, "type", None) == "dark" else "light"


def _model_scale(models: set[str]) -> alt.Scale:
    """Colours for the models shown; each model keeps its own colour."""
    colours = zip(MODEL_ORDER, MODEL_COLOURS[_mode()], strict=True)
    slots = [(model, colour) for model, colour in colours if model in models]
    return alt.Scale(
        domain=[results.MODEL_LABELS[m] for m, _ in slots],
        range=[colour for _, colour in slots],
    )


@st.cache_data
def _runs() -> pd.DataFrame:
    return results.runs(REPORTS_DIR, CONFIGS_DIR)


@st.cache_data
def _experiments() -> pd.DataFrame:
    return results.experiments(CONFIGS_DIR)


def _pick_experiment(label: str, ids: list[str], key: str) -> str:
    titles = _experiments()["title"]
    return st.selectbox(label, ids, format_func=lambda e: f"{e}: {titles[e]}", key=key)


def _recall_bars(summary: pd.DataFrame, x: str, x_title: str, order: list) -> None:
    """Grouped bars: mean recall over seeds, with the range across seeds."""
    data = summary.assign(Model=summary["model"].map(results.MODEL_LABELS))
    shown = [m for m in MODEL_ORDER if m in set(summary["model"])]
    offset = alt.XOffset("Model:N", sort=[results.MODEL_LABELS[m] for m in shown])
    base = alt.Chart(data).encode(
        x=alt.X(f"{x}:N", title=x_title, sort=order, axis=alt.Axis(labelAngle=0)),
        xOffset=offset,
    )
    tooltip = [
        alt.Tooltip(f"{x}:N", title=x_title),
        alt.Tooltip("Model:N"),
        alt.Tooltip("recall:Q", title="Recall (mean)", format=".3f"),
        alt.Tooltip("recall_min:Q", title="Lowest seed", format=".3f"),
        alt.Tooltip("recall_max:Q", title="Highest seed", format=".3f"),
        alt.Tooltip("false_positive_rate:Q", title="False-positive rate", format=".4f"),
        alt.Tooltip("seeds:Q", title="Seeds"),
    ]
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("recall:Q", title="Recall at 1% FPR", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "Model:N",
            scale=_model_scale(set(shown)),
            legend=alt.Legend(orient="top", labelLimit=0),
        ),
        tooltip=tooltip,
    )
    # Centred on each bar: a rule on a band scale otherwise sits at its start.
    spread = base.mark_rule(strokeWidth=2, color="#666666").encode(
        x=alt.X(f"{x}:N", sort=order, bandPosition=0.5),
        xOffset=alt.XOffset(
            "Model:N", sort=[results.MODEL_LABELS[m] for m in shown], bandPosition=0.5
        ),
        y="recall_min:Q",
        y2="recall_max:Q",
        tooltip=tooltip,
    )
    st.altair_chart((bars + spread).properties(height=360), use_container_width=True)


def _family_label(name: str) -> str:
    """``brute_force`` -> ``Brute force``; acronyms stay in capitals."""
    special = {"dos": "DoS", "ddos": "DDoS"}
    return special.get(name, name.replace("_", " ").capitalize())


def _table(frame: pd.DataFrame, label: str = "Table") -> None:
    with st.expander(label):
        st.dataframe(frame, hide_index=True, use_container_width=True)


def results_page() -> None:
    st.header("Results")
    st.caption(
        f"Read from the run records in `{REPORTS_DIR.as_posix()}`: the numbers the "
        "experiments recorded, nothing recomputed. Recall is at the threshold that "
        "flags 1% of benign validation traffic; bars are means over seeds and the "
        "lines span the lowest to the highest seed."
    )
    runs = _runs()
    protocols, unseen, evasion_tab, defences = st.tabs(
        ["Evaluation protocols", "Unseen families", "Evasion", "Defences"]
    )

    with protocols:
        ids = sorted(
            e
            for e, group in runs[runs["held_out"].isna()].groupby("experiment")
            if group["split"].nunique() > 1
        )
        experiment = _pick_experiment("Experiment", ids, "protocol_experiment")
        summary = results.by_split(runs, experiment)
        summary["Split"] = summary["split"].map(results.SPLIT_LABELS)
        order = [
            label
            for split, label in results.SPLIT_LABELS.items()
            if split in set(summary["split"])
        ]
        _recall_bars(summary, "Split", "Split", order)
        _table(summary.drop(columns="split"))

    with unseen:
        ids = sorted(runs.loc[runs["held_out"].notna(), "experiment"].unique())
        experiment = _pick_experiment("Experiment", ids, "unseen_experiment")
        summary = results.by_held_out_family(runs, experiment)
        st.caption(
            "Each family in turn is left out of training and validation; recall is "
            "on that family only."
        )
        summary["Family"] = summary["held_out"].map(_family_label)
        _recall_bars(
            summary, "Family", "Held-out family", sorted(summary["Family"].unique())
        )
        _table(summary)

    with evasion_tab:
        ids = sorted(runs.loc[runs["attacked"], "experiment"].unique())
        experiment = _pick_experiment("Experiment", ids, "evasion_experiment")
        models = [
            m
            for m in MODEL_ORDER
            if m in set(runs.loc[runs["experiment"] == experiment, "model"])
        ]
        model = st.selectbox(
            "Model", models, format_func=results.MODEL_LABELS.get, key="evasion_model"
        )
        threshold = st.radio(
            "Threshold",
            [results.ALERT, results.STRICT],
            format_func={results.ALERT: "1% FPR", results.STRICT: "0.1% FPR"}.get,
            horizontal=True,
        )
        grid = results.robust_recall(REPORTS_DIR, experiment, model, threshold)
        st.caption(
            "Share of malicious test flows still detected when the attacker may slow "
            "each flow by up to the given factor and pad each data packet by up to "
            "the given bytes (docs/THREAT_MODEL.md)."
        )
        _heatmap(grid, "recall", "Still detected", ".3f")
        _table(grid)

    with defences:
        st.caption(
            "Every defence on every axis (`adversarial compare-defences`), means over "
            "seeds. Attacked columns use the full budget: 10 times slower and 1,024 "
            "bytes of padding."
        )
        table = results.defences(REPORTS_DIR)
        st.dataframe(
            table.style.format(
                {
                    column: "{:.0f}"
                    if column.startswith(("Training", "Prediction"))
                    else "{:.3f}"
                    for column in table.columns
                    if column not in ("model", "defence")
                }
            ),
            hide_index=True,
            use_container_width=True,
        )


def _heatmap(
    grid: pd.DataFrame,
    value: str,
    title: str,
    fmt: str,
    selected: tuple[float, float] | None = None,
) -> None:
    """Dilation against padding, one cell per grid pair; grey where not scored."""
    x = alt.X(
        "padding:O",
        title="Padding per data packet (bytes)",
        axis=alt.Axis(labelAngle=0),
        sort=list(attack.PADDINGS),
    )
    y = alt.Y(
        "dilation:O",
        title="Slowdown (times)",
        sort=list(reversed(attack.DILATIONS)),
    )
    position = [
        alt.Tooltip("dilation:O", title="Slowdown"),
        alt.Tooltip("padding:O", title="Padding (bytes)"),
    ]
    status = [alt.Tooltip("status:N", title="Perturbation")] if "status" in grid else []
    scored = grid[grid[value].notna()]
    # Drawn as their own layer: Vega-Lite drops rows without a value from a
    # colour scale, which would leave these cells blank rather than grey.
    unscored = grid[grid[value].isna()]
    layers = (
        alt.Chart(scored)
        .mark_rect(stroke=SURFACE[_mode()], strokeWidth=2)
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                f"{value}:Q",
                title=title,
                scale=alt.Scale(domain=[0, 1], range=list(SEQUENTIAL)),
            ),
            tooltip=[
                *position,
                alt.Tooltip(f"{value}:Q", title=title, format=fmt),
                *status,
            ],
        )
    )
    if not unscored.empty:
        layers += (
            alt.Chart(unscored)
            .mark_rect(
                stroke=SURFACE[_mode()], strokeWidth=2, color=NOT_SCORED[_mode()]
            )
            .encode(x=x, y=y, tooltip=[*position, *status])
        )
    if selected is not None:
        chosen = grid[
            (grid["dilation"] == selected[0]) & (grid["padding"] == selected[1])
        ]
        layers += (
            alt.Chart(chosen)
            .mark_rect(fill=None, stroke=INK[_mode()], strokeWidth=3)
            .encode(x=x, y=y)
        )
    st.altair_chart(layers.properties(height=320), use_container_width=True)


def _client() -> ServiceClient:
    return ServiceClient(st.session_state.get("service_url", SERVICE_URL))


def _service_card() -> dict | None:
    """The served model's card, or None after explaining what is wrong."""
    try:
        return _client().model_card()
    except ServiceError as error:
        st.error(str(error))
        return None


@st.cache_data
def _read_sample(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _sample_from_path() -> pd.DataFrame | None:
    path = st.session_state.get("sample_path", SAMPLE)
    if not Path(path).is_file():
        st.info(
            f"No sample file at `{path}`. Write one with "
            "`uv run python -m robustnids model sample` (needs the processed data), "
            "or give another path in the sidebar."
        )
        return None
    return _read_sample(path)


def score_page() -> None:
    st.header("Score flows")
    card = _service_card()
    if card is None:
        return
    st.caption(
        f"Scored by **{card['name']}** (commit `{card['built']['commit'][:7]}`) "
        f"through the service at {_client().url}."
    )
    upload = st.file_uploader("CSV of flow records", type="csv")
    flows = pd.read_csv(upload) if upload is not None else _sample_from_path()
    if flows is None:
        return
    st.write(f"{len(flows):,} flows loaded.")
    if st.button("Score flows", type="primary"):
        try:
            st.session_state["scored"] = flows.join(_client().score(flows))
        except ServiceError as error:
            st.error(str(error))
            return
    scored = st.session_state.get("scored")
    if scored is None or len(scored) != len(flows):
        return

    columns = st.columns(4)
    columns[0].metric("Flows", f"{len(scored):,}")
    for column, flag in zip(columns[1:], FLAGS, strict=True):
        count = int(scored[flag].sum())
        column.metric(FLAG_LABELS[flag], f"{count:,} ({count / len(scored):.1%})")

    labelled = "is_attack" in scored
    threshold = card["thresholds"]["alert"]["threshold"]
    groups = (
        [
            ("Benign", scored[~scored["is_attack"]]),
            ("Attack", scored[scored["is_attack"]]),
        ]
        if labelled
        else [("Flows", scored)]
    )
    colours = MODEL_COLOURS[_mode()]
    st.caption(
        f"Scores by traffic, each with its own scale. Flows to the right of the line "
        f"(alert threshold {threshold:.4f}) raise an alert."
    )
    for (name, group), colour in zip(groups, colours, strict=False):
        if group.empty:
            continue
        bars = (
            alt.Chart(group)
            .mark_bar(color=colour, cornerRadiusEnd=2)
            .encode(
                x=alt.X(
                    "score:Q",
                    bin=alt.Bin(extent=[0, 1], step=0.02),
                    title="Attack score",
                ),
                y=alt.Y("count():Q", title="Flows"),
                tooltip=[
                    alt.Tooltip("score:Q", bin=alt.Bin(extent=[0, 1], step=0.02)),
                    alt.Tooltip("count():Q", title="Flows"),
                ],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"threshold": [threshold]}))
            .mark_rule(color=INK[_mode()], strokeDash=[4, 3], strokeWidth=2)
            .encode(x="threshold:Q")
        )
        st.altair_chart(
            (bars + rule).properties(height=180, title=f"{name}: {len(group):,} flows"),
            use_container_width=True,
        )

    if labelled:
        st.subheader("By family")
        st.caption(
            "Share of each family's flows flagged: detection for attacks, false alarms "
            "for benign traffic. A sample caps each family, so these shares describe "
            "the sample, not the dataset."
        )
        table = scored.groupby("family").agg(
            flows=("score", "size"),
            **{FLAG_LABELS[f]: (f, "mean") for f in FLAGS},
        )
        st.dataframe(
            table.reset_index().style.format({FLAG_LABELS[f]: "{:.3f}" for f in FLAGS}),
            hide_index=True,
            use_container_width=True,
        )
    _table(scored, "All scored flows")


@st.cache_data
def _grid(flow: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return evasion.perturbation_grid(flow)


def evade_page() -> None:
    st.header("Evade")
    st.caption(
        "Slow a malicious flow down and pad its data packets, as the threat model's "
        "attacker can (docs/THREAT_MODEL.md). Each perturbed flow is recomputed "
        "exactly and checked by the constraint validator; a perturbation the threat "
        "model does not allow for this flow is shown as such, not approximated."
    )
    card = _service_card()
    if card is None:
        return
    flows = _sample_from_path()
    if flows is None:
        return
    needed = ["family", "is_attack", "protocol", *card["features"]]
    if any(column not in flows for column in needed):
        st.warning(
            "This page needs a labelled sample with the protocol column, as written "
            "by `robustnids model sample`."
        )
        return
    attacks = flows[flows["is_attack"]]
    family = st.selectbox("Attack family", sorted(attacks["family"].unique()))
    candidates = attacks[attacks["family"] == family].head(200)
    id_column = "flow_id" if "flow_id" in candidates else None
    choice = st.selectbox(
        "Flow",
        candidates.index,
        format_func=lambda i: (
            f"flow {candidates.loc[i, id_column]}" if id_column else f"row {i}"
        ),
    )
    left, right = st.columns(2)
    dilation = left.select_slider("Slow down by (times)", attack.DILATIONS, value=1.0)
    padding = right.select_slider(
        "Pad each data packet by (bytes)", attack.PADDINGS, value=0
    )

    # Floats, as in the processed data, so perturbed values are never truncated.
    flow = flows.loc[[choice], card["features"]].astype(float)
    flow["protocol"] = flows.loc[[choice], "protocol"].astype(int)
    grid, perturbed = _grid(flow)
    try:
        scores = _client().score(perturbed)
    except ServiceError as error:
        st.error(str(error))
        return
    grid = grid.join(scores)
    original = grid[grid["status"] == evasion.ORIGINAL].iloc[0]
    current = grid[(grid["dilation"] == dilation) & (grid["padding"] == padding)].iloc[
        0
    ]

    columns = st.columns(2)
    columns[0].metric("Original score", f"{original['score']:.3f}")
    columns[0].write(_flags_text(original))
    if current["status"] in (evasion.ORIGINAL, evasion.ALLOWED):
        change = current["score"] - original["score"]
        columns[1].metric(
            f"Score at {dilation:g}× slower, {padding} bytes",
            f"{current['score']:.3f}",
            f"{change:+.3f}" if current["status"] == evasion.ALLOWED else None,
            delta_color="inverse",
        )
        columns[1].write(_flags_text(current))
    else:
        columns[1].metric(f"At {dilation:g}× slower, {padding} bytes", "—")
        if current["status"] == evasion.NOT_ALLOWED:
            why = evasion.reasons(flow, dilation, padding)
            columns[1].write(
                "Not allowed for this flow under the threat model: "
                + "; ".join(why)
                + "."
            )
        else:
            columns[1].write(
                "This perturbation failed the constraint validator, which should "
                "not happen; please report it."
            )

    cheapest = evasion.cheapest_evasion(grid, "alert")
    if not bool(original["alert"]):
        st.info("The original flow does not raise an alert.")
    elif cheapest is None:
        st.success(
            "No allowed perturbation in the grid avoids the alert for this flow."
        )
    else:
        st.warning(
            "The cheapest perturbation that avoids the alert: "
            f"{cheapest['dilation']:g}× slower with {cheapest['padding']} bytes of "
            "padding (score "
            f"{cheapest['score']:.3f})."
        )
    st.caption(
        f"Alert threshold {card['thresholds']['alert']['threshold']:.4f}. Grey cells: "
        "perturbations the threat model does not allow for this flow."
    )
    _heatmap(grid, "score", "Attack score", ".3f", selected=(dilation, padding))
    _table(grid)


def _flags_text(row: pd.Series) -> str:
    raised = [FLAG_LABELS[f] for f in FLAGS if bool(row[f])]
    return "Flags: " + (", ".join(raised) if raised else "none")


def main() -> None:
    st.set_page_config(page_title="RobustNIDS", layout="wide")
    with st.sidebar:
        st.title("RobustNIDS")
        page = st.radio("Page", PAGES, key="page")
        st.text_input("Service", SERVICE_URL, key="service_url")
        st.text_input("Sample file", SAMPLE, key="sample_path")
    {"Results": results_page, "Score flows": score_page, "Evade": evade_page}[page]()


main()

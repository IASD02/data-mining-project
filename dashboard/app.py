"""F1 Driver vs Car — analysis dashboard.

Reads only `results/` and `docs/` artifacts; never recomputes anything.
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("F1DM_RESULTS", ROOT / "results"))
DOCS = ROOT / "docs"

GROUP_COLORS = {"car": "#d62728", "driver": "#1f77b4", "context": "#7f7f7f"}

st.set_page_config(page_title="F1 Driver vs Car", layout="wide")


def _file_key(path: Path) -> tuple[str, float]:
    """Cache key includes mtime so a rerun invalidates stale artifacts."""
    try:
        return str(path), path.stat().st_mtime
    except FileNotFoundError:
        return str(path), -1.0


@st.cache_data
def _read_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


@st.cache_data
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def _read_bytes(path: str, mtime: float) -> bytes:
    return Path(path).read_bytes()


@st.cache_data
def _read_text(path: str, mtime: float) -> str:
    return Path(path).read_text()


def load_json(rel: str) -> dict:
    return _read_json(*_file_key(RESULTS / rel))


def load_csv(rel: str) -> pd.DataFrame:
    return _read_csv(*_file_key(RESULTS / rel))


def load_bytes(rel: str) -> bytes:
    return _read_bytes(*_file_key(RESULTS / rel))


def load_doc(rel: str) -> str:
    return _read_text(*_file_key(DOCS / rel))


def load_md(rel: str) -> str:
    return _read_text(*_file_key(RESULTS / rel))


def missing_artifact(stage: str, exc: Exception) -> None:
    st.error(f"Artifact missing ({exc}). Run `{stage}` first.")


def show_image(rel: str, stage: str, **kwargs) -> None:
    try:
        st.image(load_bytes(rel), **kwargs)
    except FileNotFoundError as exc:
        missing_artifact(stage, exc)


def show_csv(rel: str, stage: str, **kwargs) -> None:
    try:
        frame = load_csv(rel)
    except FileNotFoundError as exc:
        missing_artifact(stage, exc)
        return
    st.dataframe(frame, **kwargs)


def importance_chart(task: str, model: str):
    imp = load_csv("classification/importance.csv")
    sub = imp[(imp["task"] == task) & (imp["model"] == model)]
    sub = sub.nlargest(12, "importance_mean")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(
        sub["feature"][::-1],
        sub["importance_mean"][::-1],
        color=[GROUP_COLORS[g] for g in sub["group"][::-1]],
    )
    ax.set_xlabel("permutation importance (mean over blocked folds)")
    ax.set_title(f"{task} — {model}: top 12 features by group")
    ax.legend(
        handles=[Patch(facecolor=c, label=g) for g, c in GROUP_COLORS.items()],
        loc="lower right",
    )
    fig.tight_layout()
    return fig


try:
    integration = load_json("integration.json")
except FileNotFoundError as exc:
    missing_artifact("python pipeline/08_integrate.py", exc)
    st.stop()

(
    tab_overview,
    tab_clf,
    tab_clust,
    tab_mates,
    tab_assoc,
    tab_data,
) = st.tabs(
    [
        "Overview",
        "Classification",
        "Clustering",
        "Teammates",
        "Association",
        "Data",
    ]
)

with tab_overview:
    st.subheader("Headline")
    st.markdown(f"### {integration['headline']}")
    avg = integration["averages"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Car share of importance", f"{avg['car']:.0%}")
    c2.metric("Driver share", f"{avg['driver']:.0%}")
    c3.metric("Context share", f"{avg['context']:.0%}")
    mate_list = integration.get("top_teammates") or []
    if mate_list:
        top = mate_list[0]
        c4.metric("Top teammate overperformer", top["name"],
                  f"{top['significant_pairings']} significant pairings")
    else:
        c4.metric("Top teammate overperformer", "n/a",
                  "no significant pairings")
    car_rule = (integration.get("strongest_rules", {})
                .get("run_a", {}).get("car"))
    c5.metric("Strongest pure-car rule lift",
              f"{car_rule['lift']:.2f}" if car_rule else "n/a")
    st.markdown(
        "**Three lenses on the same question** — grouped permutation "
        "importance (classification), teammate battles (same machinery), and "
        "association rules (co-occurrence). All artifacts are precomputed "
        "under `results/`."
    )
    with st.expander("Full integration report (integration.md)"):
        st.markdown(load_md("integration.md"))


with tab_clf:
    st.subheader("Classification — season-blocked CV")
    grouped = integration["grouped_importance"]
    cols = st.columns(len(grouped))
    for col, (task, row) in zip(cols, grouped.items()):
        with col:
            st.markdown(f"**{task}**")
            st.metric("macro-F1", f"{row['macro_f1']:.3f}",
                      help=f"best model: {row['best_model']}")
            st.progress(max(row["share_car"], 0.0),
                        text=f"car {row['share_car']:.0%} · "
                             f"driver {row['share_driver']:.0%} · "
                             f"context {row['share_context']:.0%}")
    task = st.selectbox("Task", list(grouped), key="clf_task")
    model = grouped[task]["best_model"]
    st.markdown(f"Best model for **{task}**: `{model}`")
    left, right = st.columns(2)
    with left:
        show_image(
            f"classification/confusion_{task}.png",
            "python pipeline/05_classification.py",
            caption=f"confusion matrix — {task} ({model})",
        )
    with right:
        try:
            chart = importance_chart(task, model)
        except FileNotFoundError as exc:
            missing_artifact("python pipeline/05_classification.py", exc)
        else:
            st.pyplot(chart)
    st.caption(
        "Importance grouped into car / driver / context; grid & qualifying "
        "are grouped as *car* (teammate battles isolate the pure driver "
        "effect)."
    )

with tab_clust:
    st.subheader("Clustering — DBSCAN on career profiles")
    try:
        summary = load_json("clustering/summary.json")
    except FileNotFoundError as exc:
        missing_artifact("python pipeline/06_clustering.py", exc)
        summary = None
    if summary is not None:
        cols = st.columns(5)
        cols[0].metric("Drivers profiled", summary["n_drivers"])
        cols[1].metric("Clusters", summary["n_clusters"])
        cols[2].metric("Noise / outliers", f"{summary['noise_share']:.1%}",
                       f"{summary['noise_count']} drivers")
        cols[3].metric("eps (knee)", summary["eps_used"])
        cols[4].metric("min_samples", summary["min_samples"])
    show_image(
        "clustering/pca_scatter.png",
        "python pipeline/06_clustering.py",
        caption="PCA(2) of the 7 era-normalized profile z-scores; "
                "DBSCAN run in 7-D",
    )
    with st.expander("k-distance knee + eps sweep"):
        show_image("clustering/eps_sweep.png", "python pipeline/06_clustering.py")
    with st.expander("All cluster labels (labels.csv)"):
        show_csv("clustering/labels.csv", "python pipeline/06_clustering.py",
                 height=420, use_container_width=True)

with tab_mates:
    st.subheader("Teammate battles — the pure driver-vs-car instrument")
    st.markdown(
        "Two drivers in the same constructor-season drive the **same car**; "
        "the residual gap is machinery-free. Pairings require ≥ 8 shared "
        "races; `significant_pairings` = pairings won with Wilcoxon "
        "signed-rank p < 0.05."
    )
    try:
        lb = load_csv("teammates/leaderboard.csv")
    except FileNotFoundError as exc:
        missing_artifact("python pipeline/06_clustering.py", exc)
        lb = None
    if lb is not None:
        st.dataframe(lb, height=480, width='stretch', hide_index=True)
        st.caption(
            f"{len(lb)} drivers qualify. Sort key: significant_pairings, then "
            "weighted race battle win rate."
        )

with tab_assoc:
    st.subheader("Association rules — Apriori")
    run_choice = st.radio(
        "Run",
        ["A", "B"],
        horizontal=True,
        key="assoc_run",
        format_func=lambda v: (
            "Run A (1996+, support 0.02)"
            if v == "A"
            else "Run B (2011+ + pit bins, support 0.05)"
        ),
    )
    if run_choice == "A":
        try:
            frame = load_csv("association/rules_run_a.csv")
        except FileNotFoundError as exc:
            missing_artifact("python pipeline/07_association.py", exc)
            frame = None
        else:
            st.caption(
                "lift ≥ 1.2, confidence ≥ 0.35, top 30 by lift. Consequents "
                "are finish tiers; thresholds amended 2026-11-27 — see "
                "`docs/methods/association.md`."
            )
    else:
        try:
            frame = load_csv("association/rules_run_b.csv")
        except FileNotFoundError as exc:
            missing_artifact("python pipeline/07_association.py", exc)
            frame = None
        else:
            st.caption(
                "Descriptive-not-predictive: pit-stop bins are concurrent with "
                "the race outcome and are banned as features everywhere else."
            )
    if frame is not None:
        st.dataframe(frame, height=440, width='stretch', hide_index=True)
    show_image(
        "association/top_rules.png",
        "python pipeline/07_association.py",
        caption="top rules by lift — Run A (left), Run B (right)",
    )

with tab_data:
    st.subheader("Data coverage & quality")
    try:
        st.markdown(load_doc("data-coverage.md"))
    except FileNotFoundError as exc:
        missing_artifact("python pipeline/02_quality.py", exc)
    st.markdown("---")
    try:
        st.markdown(load_doc("data-quality-log.md"))
    except FileNotFoundError as exc:
        missing_artifact("python pipeline/02_quality.py", exc)

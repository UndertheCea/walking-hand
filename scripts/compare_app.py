#!/usr/bin/env python3
"""Visualize the registered v10 comparison and matching 30-second demonstration clips."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from comparison_data import (CATALOG_PATH, REPO_ROOT, MethodRun, clip_info, load_catalog,
                             load_summary, resolve_video as resolve_catalog_video)

RUNS = REPO_ROOT / "runs"
RATE_METRICS = {"finished_rules_rate_mean", "walk_rules_ok_mean", "fall_rate_mean",
                "palm_drag_frac_mean", "push_survival_rate_mean",
                *(f"r{i}_ok_mean" for i in range(1, 7))}
LOWER_IS_BETTER = {"fall_rate_mean", "palm_drag_frac_mean", "slip_total_m_mean"}
METRIC_OPTIONS = [
    ("finished_rules_rate_mean", "Finished + all walking rules"),
    ("distance_m_mean", "Distance (m)"),
    ("mean_speed_mps_mean", "Speed (m/s)"),
    ("walk_rules_ok_mean", "All walking rules (R1–R6)"),
    ("fall_rate_mean", "Environment falls"),
    ("palm_drag_frac_mean", "Palm contact time"),
    ("slip_total_m_mean", "Slip (m)"),
    ("push_survival_rate_mean", "Push survival"),
    *((f"r{i}_ok_mean", f"R{i} pass rate") for i in range(1, 7)),
]
RANK_COLS = [
    ("label", "Method"),
    ("distance_m_mean", "Distance (m)"),
    ("finished_rules_rate_mean", "Finished + rules"),
    ("fall_rate_mean", "Falls"),
    ("walk_rules_ok_mean", "R1–R6 pass"),
    ("palm_drag_frac_mean", "Palm contact"),
    ("slip_total_m_mean", "Slip (m)"),
    ("push_survival_rate_mean", "Push survival"),
    ("episodes", "Episodes"),
]


def discover_methods() -> dict[str, MethodRun]:
    return load_catalog()[1]


def resolve_video(method: MethodRun, condition: str, value: float | None = None,
                  seed: int = 1000) -> Path | None:
    return resolve_catalog_video(method, load_catalog()[0], condition, value, seed)


@st.cache_data(show_spinner=False)
def load_all_summaries(mtime_key: str) -> tuple[dict[str, MethodRun], pd.DataFrame, list[str]]:
    catalog, registered = load_catalog()
    methods, frames, issues = {}, [], []
    for method in registered.values():
        try:
            df = load_summary(method, catalog).copy()
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(str(error))
            continue
        methods[method.method_id] = method
        df["method_id"] = method.method_id
        df["label"] = method.label
        df["family"] = method.family
        frames.append(df)
    return methods, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), issues


def _cache_key() -> str:
    catalog, methods = load_catalog()
    paths = [CATALOG_PATH, REPO_ROOT / catalog["video_index"]]
    for method in methods.values():
        paths.extend([method.summary_path, method.evaluation_dir / "episodes.csv",
                      method.evaluation_dir / "eval_config.json", method.video_config])
    return "|".join(f"{p}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in paths if p.is_file())


def metric_choices(condition: str) -> list[tuple[str, str]]:
    opts = list(METRIC_OPTIONS)
    if condition != "push":
        opts = [(k, lab) for k, lab in opts if k != "push_survival_rate_mean"]
    return opts


def method_filters(methods: dict[str, MethodRun]) -> list[str]:
    """Checkboxes for Overview plots/ranking only (shown in the Overview session)."""
    ordered = _ordered_method_ids(methods)
    for mid in ordered:
        st.session_state.setdefault(f"method_cb_{mid}", True)

    st.markdown("**Methods to compare**")
    st.caption("Default: all on.")

    selected: list[str] = []
    for family, label in [("baseline", "Classical"), ("pure", "Pure PPO"), ("tactile", "Tactile PPO")]:
        st.markdown(f"*{label}*")
        for mid in ordered:
            if methods[mid].family == family and st.checkbox(methods[mid].label, key=f"method_cb_{mid}"):
                selected.append(mid)
    st.caption(f"{len(selected)} / {len(methods)} selected")
    return selected


def _format_table(df: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c, _ in RANK_COLS if c in df.columns]
    out = df[keep].rename(columns=dict(RANK_COLS))
    for col, fmt in {
        "Distance (m)": "{:.3f}",
        "Finished + rules": "{:.0%}",
        "Falls": "{:.0%}",
        "R1–R6 pass": "{:.0%}",
        "Palm contact": "{:.1%}",
        "Slip (m)": "{:.3f}",
        "Push survival": "{:.0%}",
    }.items():
        if col in out.columns:
            out[col] = out[col].map(lambda x, f=fmt: f.format(x) if pd.notna(x) else "—")
    return out


def nominal_rows(all_df: pd.DataFrame, selected: list[str]) -> pd.DataFrame:
    if all_df.empty:
        return all_df
    df = all_df[(all_df["condition"] == "nominal") & (all_df["method_id"].isin(selected))].copy()
    if "episodes" in df.columns:
        df = df.sort_values("episodes", ascending=False)
    return df.drop_duplicates(subset=["method_id"], keep="first").sort_values(
        "distance_m_mean", ascending=False
    )


def condition_rows(all_df: pd.DataFrame, selected: list[str], condition: str) -> pd.DataFrame:
    if all_df.empty:
        return all_df
    mask = (
        (all_df["condition"] == condition)
        & (all_df["method_id"].isin(selected))
        & all_df["value"].notna()
    )
    df = all_df[mask].copy()
    if df.empty:
        return df
    if "episodes" in df.columns:
        df = df.sort_values("episodes", ascending=False)
    return df.drop_duplicates(subset=["method_id", "value"], keep="first")


def _video_meta(path: Path) -> str:
    """Human-readable condition tag from filename / path."""
    name = path.stem.lower()
    bits: list[str] = []
    if name.startswith("friction_"):
        bits.append(f"condition = friction µ={name.split('_')[1]}")
    elif name.startswith("push_"):
        bits.append(f"condition = push {name.split('_')[1]} N")
    elif "nominal" in name:
        bits.append("condition = nominal (scene friction, no pushes)")
    elif path.name == "video.mp4":
        bits.append("legacy baseline demo clip (nominal)")
    else:
        bits.append(f"file = {path.name}")
    if "seed" in name:
        seed = name.split("seed")[-1]
        if seed.isdigit():
            bits.append(f"seed = {seed}")
    info = clip_info(path, load_catalog()[0])
    if info:
        bits.append(f"{info['duration_s']:.1f} s")
    return " · ".join(bits)

def render_nominal_charts(nom: pd.DataFrame) -> None:
    if nom.empty:
        st.warning("No nominal rows for the selected methods.")
        return

    opts = metric_choices("nominal")
    metric_key = st.selectbox(
        "Comparison metric",
        options=[m[0] for m in opts],
        format_func=lambda k: dict(opts)[k],
        key="metric_nominal",
    )
    metric_label = dict(opts)[metric_key]
    if metric_key not in nom.columns:
        st.warning(f"Metric `{metric_key}` missing from summaries.")
        return

    chart = nom.set_index("label")[[metric_key]].rename(columns={metric_key: metric_label})
    if metric_key in RATE_METRICS:
        chart *= 100
        metric_label += " (%)"
    st.markdown(f"**{metric_label}** (nominal)")
    st.bar_chart(chart)

    ranked = nom.sort_values(metric_key, ascending=metric_key in LOWER_IS_BETTER)
    st.markdown(f"**Ranking by {metric_label}**")
    st.dataframe(_format_table(ranked), width="stretch", hide_index=True)


def render_condition_charts(
    rdf: pd.DataFrame, condition: str, missing: list[str], methods: dict[str, MethodRun]
) -> None:
    if missing:
        labels = ", ".join(methods[m].label for m in missing if m in methods)
        st.info(f"No `{condition}` rows yet for: {labels}")
    if rdf.empty:
        st.warning(f"No `{condition}` data for the selected methods.")
        return

    opts = metric_choices(condition)
    metric_key = st.selectbox(
        "Comparison metric",
        options=[m[0] for m in opts],
        format_func=lambda k: dict(opts)[k],
        key=f"metric_{condition}",
    )
    metric_label = dict(opts)[metric_key]
    if metric_key not in rdf.columns:
        st.warning(f"Metric `{metric_key}` missing from summaries.")
        return

    pivot = (
        rdf.pivot_table(index="value", columns="label", values=metric_key, aggfunc="first")
        .sort_index()
    )
    if metric_key in RATE_METRICS:
        pivot *= 100
        metric_label += " (%)"
    xlab = "Friction µ" if condition == "friction" else "Push force (N)"
    st.markdown(f"**{metric_label} vs {xlab}**")
    st.line_chart(pivot)

    values = sorted(rdf["value"].dropna().unique().tolist())
    if values:
        default_v = values[len(values) // 2]
        rank_v = st.selectbox(
            f"Ranking at this {condition} value",
            options=values,
            index=values.index(default_v),
            key=f"rank_value_{condition}",
            format_func=lambda v: f"µ = {v:g}" if condition == "friction" else f"{v:g} N",
        )
        slice_df = rdf[rdf["value"] == rank_v].sort_values(metric_key, ascending=metric_key in LOWER_IS_BETTER)
        tag = f"µ = {rank_v:g}" if condition == "friction" else f"push = {rank_v:g} N"
        st.markdown(f"**Ranking @ {tag}** (by {metric_label})")
        st.dataframe(_format_table(slice_df), width="stretch", hide_index=True)


def render_overview_session(methods: dict[str, MethodRun], all_df: pd.DataFrame) -> None:
    """Session 1: method filters (left) + Nominal / Friction / Push charts."""
    left, right = st.columns([1, 3], gap="large")
    with left:
        selected = method_filters(methods)
    with right:
        if not selected:
            st.warning("Select at least one method on the left.")
            return
        tab_nom, tab_fric, tab_push = st.tabs(["Nominal", "Friction", "Push"])
        with tab_nom:
            render_nominal_charts(nominal_rows(all_df, selected))
        with tab_fric:
            rdf = condition_rows(all_df, selected, "friction")
            present = set(rdf["method_id"].unique()) if not rdf.empty else set()
            missing = [m for m in selected if m not in present]
            render_condition_charts(rdf, "friction", missing, methods)
        with tab_push:
            rdf = condition_rows(all_df, selected, "push")
            present = set(rdf["method_id"].unique()) if not rdf.empty else set()
            missing = [m for m in selected if m not in present]
            render_condition_charts(rdf, "push", missing, methods)


def _ordered_method_ids(methods: dict[str, MethodRun]) -> list[str]:
    return sorted(methods.keys(), key=lambda m: (methods[m].family != "baseline", methods[m].label))


def render_videos_session(methods: dict[str, MethodRun], all_df: pd.DataFrame) -> None:
    """Session 2: play every method's matching clip for the selected condition/level."""
    st.markdown(
        "All methods are shown for the selected **condition + level**. "
        "Clips show one episode of up to **30 seconds** and may end early after a fall. "
        "Charts use **20 episodes of up to 60 seconds**, not these shorter demonstrations."
    )

    condition = st.radio(
        "Condition",
        options=["nominal", "friction", "push"],
        horizontal=True,
        key="video_session_condition",
    )

    level: float | None = None
    rdf = None
    if condition == "nominal":
        st.caption("Playing clips recorded under **nominal** (scene friction, no pushes).")
    else:
        rdf = condition_rows(all_df, list(methods.keys()), condition)
        values = sorted(rdf["value"].dropna().unique().tolist()) if not rdf.empty else []
        if not values:
            st.warning(f"No `{condition}` eval rows found, so level list is empty.")
            return
        level = st.selectbox(
            f"{condition.capitalize()} level",
            options=values,
            key=f"video_session_level_{condition}",
            format_func=lambda v: f"µ = {v:g}" if condition == "friction" else f"{v:g} N",
        )
        tag = f"µ = {level:g}" if condition == "friction" else f"push = {level:g} N"
        st.caption(f"Only plays mp4s named for **{tag}** — will not fall back to nominal.")

    method_ids = _ordered_method_ids(methods)
    st.caption(f"Showing all {len(method_ids)} methods · muted autoplay · loop.")
    st.markdown(
        """
        <style>
        div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.6rem; }
        div[data-testid="stVideo"] video { max-height: 220px; object-fit: contain; background: #111; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    missing_any = False
    n_cols = 4
    for start in range(0, len(method_ids), n_cols):
        row_ids = method_ids[start : start + n_cols]
        vcols = st.columns(n_cols)
        for col, mid in zip(vcols, row_ids):
            method = methods[mid]
            path = resolve_video(method, condition, level)
            with col:
                st.markdown(f"**{method.label}**")
                if condition == "nominal":
                    st.caption("Requested: nominal · no push")
                elif level is not None:
                    tag = f"µ={level:g}" if condition == "friction" else f"push={level:g} N"
                    st.caption(f"Requested: {condition} @ {tag}")
                    if rdf is not None:
                        row = rdf[(rdf["method_id"] == mid) & (rdf["value"] == level)]
                        if not row.empty and pd.notna(row.iloc[0].get("distance_m_mean")):
                            st.caption(f"60 s evaluation mean distance = {float(row.iloc[0]['distance_m_mean']):.3f} m")

                if path is None:
                    missing_any = True
                    st.error(
                        "No verified 30-second clip for this method and condition."
                    )
                else:
                    st.video(str(path), autoplay=True, muted=True, loop=True)
                    st.caption(_video_meta(path))

    if missing_any:
        st.info(
            "Record matching clips with `python scripts/record_compare_videos.py`. "
            "For files already recorded, refresh the index with "
            "`python scripts/record_compare_videos.py --index-only`."
        )


def main() -> None:
    st.set_page_config(
        page_title="Walking Hand — Baseline vs RL",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.title("Walking Hand — Baseline vs RL")
    st.caption(
        "Planar v3 · metrics v10 · 20 episodes per condition · up to 60 seconds per episode"
    )
    st.caption("Pure PPO: training seed 1 · tactile PPO: training seed 0. These checkpoints do not isolate the effect of touch sensing.")
    with st.expander("How to read the metrics"):
        st.write("Finished + all walking rules counts episodes that reach 60 seconds without an environment fall and pass R1–R6. Rule compliance alone does not imply survival. Palm contact is measured separately from environment falls.")
        st.write("R1: no flight; R2: alternating steps; R3: walking fingertips only; R4: limited sliding; R5: limited short recontacts; R6: balanced fingertip load.")

    if not RUNS.is_dir():
        st.error(f"Missing runs directory: {RUNS}")
        st.stop()

    try:
        methods, all_df, issues = load_all_summaries(_cache_key())
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Cannot load the project comparison: {error}")
        st.stop()
    for issue in issues:
        st.warning(f"Excluded incompatible or incomplete evaluation: {issue}")
    if not methods:
        st.error("No method summaries found under runs/.")
        st.stop()
    st.caption(f"{len(methods)} methods · {len(all_df)} condition groups · {int(all_df['episodes'].sum()):,} evaluated episodes")
    st.download_button("Download comparison CSV", all_df.to_csv(index=False).encode("utf-8"),
                       file_name="walking_hand_v10_comparison.csv", mime="text/csv")

    session_overview, session_videos = st.tabs(["1. Overview", "2. Videos"])
    with session_overview:
        render_overview_session(methods, all_df)
    with session_videos:
        render_videos_session(methods, all_df)


if __name__ == "__main__":
    main()

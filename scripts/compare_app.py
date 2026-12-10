#!/usr/bin/env python3
"""Streamlit UI: baseline vs PPO walk comparison (nominal / friction / push).

Run from the walking-hand repo root:

    pip install -r requirements-viz.txt
    streamlit run scripts/compare_app.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "runs"
BASELINE_ROOT = RUNS / "baseline_results"
ROBUST_ROOT = BASELINE_ROOT / "robustness"
COMPARE_VIDEO_ROOT = RUNS / "compare_videos"

BASELINE_STRATEGIES = ("tip", "com", "cp", "wbc", "force")
BASELINE_MODES = ("2d_ol", "2d_cl")
RL_WALK_RUNS = ("walk_v1_push", "walk_v1_slip30", "walk_v1_slip50")

# Shared plot / ranking metrics (no fall-rate comparison).
METRIC_OPTIONS = [
    ("distance_m_mean", "Distance (m)"),
    ("mean_speed_mps_mean", "Speed (m/s)"),
    ("slip_total_m_mean", "Slip (m)"),
    ("walk_rules_ok_mean", "Walk rules OK"),
    ("push_survival_rate_mean", "Push survival"),
]

RANK_COLS = [
    ("label", "Method"),
    ("family", "Family"),
    ("distance_m_mean", "Distance (m)"),
    ("mean_speed_mps_mean", "Speed (m/s)"),
    ("slip_total_m_mean", "Slip (m)"),
    ("walk_rules_ok_mean", "Walk rules OK"),
    ("push_survival_rate_mean", "Push survival"),
    ("episodes", "Episodes"),
]


@dataclass(frozen=True)
class MethodRun:
    method_id: str
    label: str
    family: str
    summary_path: Path
    video_dirs: tuple[Path, ...]
    robust_summary_path: Path | None
    # Legacy nominal demo clip (baseline run folder); only used for condition=nominal fallback.
    legacy_nominal_video: Path | None


def _baseline_id(strategy: str, mode: str) -> str:
    return f"{strategy}{mode}"


def _friendly_baseline(strategy: str, mode: str) -> str:
    return f"{strategy.upper()} 2D {'OL' if mode.endswith('ol') else 'CL'}"


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def _video_dirs_for(method_id: str, *extra: Path) -> tuple[Path, ...]:
    return (
        COMPARE_VIDEO_ROOT / method_id / "videos",
        COMPARE_VIDEO_ROOT / method_id,
        ROBUST_ROOT / method_id / "videos",
        *extra,
    )


def resolve_video(
    method: MethodRun,
    condition: str,
    value: float | None = None,
    seed: int = 1000,
) -> Path | None:
    """Return the mp4 for this method/condition/value, or None if not recorded yet."""
    names: list[str] = []
    if condition == "nominal" or value is None:
        names = [f"nominal_seed{seed}.mp4", "nominal_seed1000.mp4"]
    else:
        # eval_policy names: friction_0.3_seed1000.mp4 / push_0.6_seed1000.mp4
        for vstr in (str(value), f"{value:g}", f"{float(value)}"):
            names.append(f"{condition}_{vstr}_seed{seed}.mp4")
            names.append(f"{condition}_{vstr}_seed1000.mp4")
        # de-dupe preserving order
        names = list(dict.fromkeys(names))

    candidates: list[Path] = []
    for d in method.video_dirs:
        for name in names:
            candidates.append(d / name)
    if condition == "nominal" and method.legacy_nominal_video is not None:
        candidates.append(method.legacy_nominal_video)
    return _first_existing(candidates)


def discover_methods() -> dict[str, MethodRun]:
    methods: dict[str, MethodRun] = {}

    for strategy in BASELINE_STRATEGIES:
        for mode in BASELINE_MODES:
            run_dir = BASELINE_ROOT / strategy / mode
            summary = run_dir / "eval" / "summary.csv"
            if not summary.is_file():
                continue
            method_id = _baseline_id(strategy, mode)
            robust = ROBUST_ROOT / method_id / "summary.csv"
            legacy = _first_existing(
                [
                    run_dir / "eval" / "videos" / "nominal_seed1000.mp4",
                    run_dir / "video.mp4",
                ]
            )
            methods[method_id] = MethodRun(
                method_id=method_id,
                label=_friendly_baseline(strategy, mode),
                family="baseline",
                summary_path=summary,
                video_dirs=_video_dirs_for(
                    method_id,
                    run_dir / "eval" / "videos",
                ),
                robust_summary_path=robust if robust.is_file() else None,
                legacy_nominal_video=legacy,
            )

    for run_name in RL_WALK_RUNS:
        run_dir = RUNS / run_name
        summary = run_dir / "eval" / "summary.csv"
        if not summary.is_file():
            continue
        legacy = _first_existing(
            [
                run_dir / "eval" / "videos" / "nominal_seed1000.mp4",
                run_dir / "video.mp4",
            ]
        )
        methods[run_name] = MethodRun(
            method_id=run_name,
            label=f"PPO {run_name}",
            family="rl",
            summary_path=summary,
            video_dirs=_video_dirs_for(
                run_name,
                run_dir / "eval" / "videos",
            ),
            robust_summary_path=summary,
            legacy_nominal_video=legacy,
        )

    return methods


def _read_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_all_summaries(_mtime_key: str) -> tuple[dict[str, MethodRun], pd.DataFrame]:
    methods = discover_methods()
    rows: list[pd.DataFrame] = []
    for method in methods.values():
        paths = [method.summary_path]
        if (
            method.robust_summary_path is not None
            and method.robust_summary_path.resolve() != method.summary_path.resolve()
        ):
            paths.append(method.robust_summary_path)

        seen: set[Path] = set()
        for path in paths:
            resolved = path.resolve()
            if resolved in seen or not path.is_file():
                continue
            seen.add(resolved)
            df = _read_summary(path).copy()
            df["method_id"] = method.method_id
            df["label"] = method.label
            df["family"] = method.family
            df["source"] = str(path.relative_to(REPO_ROOT))
            rows.append(df)

    if not rows:
        return methods, pd.DataFrame()
    return methods, pd.concat(rows, ignore_index=True)


def _cache_key() -> str:
    stamps: list[str] = []
    for path in [
        *BASELINE_ROOT.glob("*/2d_*/eval/summary.csv"),
        *ROBUST_ROOT.glob("*/summary.csv"),
        *(RUNS / name / "eval" / "summary.csv" for name in RL_WALK_RUNS),
        *COMPARE_VIDEO_ROOT.glob("*/videos/*.mp4"),
    ]:
        if path.is_file():
            stamps.append(f"{path}:{path.stat().st_mtime_ns}")
    return "|".join(sorted(stamps))


def metric_choices(condition: str) -> list[tuple[str, str]]:
    opts = list(METRIC_OPTIONS)
    if condition != "push":
        opts = [(k, lab) for k, lab in opts if k != "push_survival_rate_mean"]
    return opts


def method_filters(methods: dict[str, MethodRun]) -> list[str]:
    """Checkboxes for Overview plots/ranking only (shown in the Overview session)."""
    ordered = sorted(methods.keys(), key=lambda m: (methods[m].family != "rl", methods[m].label))
    for mid in ordered:
        st.session_state.setdefault(f"method_cb_{mid}", True)

    st.markdown("**Methods to compare**")
    st.caption("Default: all on.")

    selected: list[str] = []
    st.markdown("*Baseline*")
    for mid in ordered:
        if methods[mid].family != "baseline":
            continue
        if st.checkbox(methods[mid].label, key=f"method_cb_{mid}"):
            selected.append(mid)
    st.markdown("*PPO*")
    for mid in ordered:
        if methods[mid].family != "rl":
            continue
        if st.checkbox(methods[mid].label, key=f"method_cb_{mid}"):
            selected.append(mid)
    st.caption(f"{len(selected)} / {len(methods)} selected")
    return selected


def _format_table(df: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c, _ in RANK_COLS if c in df.columns]
    out = df[keep].rename(columns=dict(RANK_COLS))
    for col, fmt in {
        "Distance (m)": "{:.3f}",
        "Speed (m/s)": "{:.4f}",
        "Slip (m)": "{:.3f}",
        "Walk rules OK": "{:.2f}",
        "Push survival": "{:.2f}",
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
    rel = str(path.relative_to(REPO_ROOT))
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
    bits.append(rel)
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
    st.markdown(f"**{metric_label}** (nominal)")
    st.bar_chart(chart)

    ranked = nom.sort_values(metric_key, ascending=False)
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
        slice_df = rdf[rdf["value"] == rank_v].sort_values(metric_key, ascending=False)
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
        "All methods play together for the selected **condition + level**. "
        "If a clip is missing, record it with `python scripts/record_compare_videos.py`."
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
    st.caption(f"Showing all {len(method_ids)} methods. Clips start together, muted.")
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
                            st.caption(f"Eval distance = {float(row.iloc[0]['distance_m_mean']):.3f} m")

                if path is None:
                    missing_any = True
                    st.error(
                        "No matching video on disk for this setting. "
                        "Run: `python scripts/record_compare_videos.py`"
                    )
                else:
                    st.video(str(path), autoplay=True, muted=True, loop=True)
                    st.caption(_video_meta(path))

    if missing_any:
        st.info(
            "Record condition-matched clips once (writes `runs/compare_videos/`):\n\n"
            "```bash\npython scripts/record_compare_videos.py\n```"
        )


def main() -> None:
    st.set_page_config(
        page_title="Walking Hand — Baseline vs RL",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.title("Walking Hand — Baseline vs RL")
    st.caption(
        "Fair walk comparison from eval CSVs (20-ep baselines in "
        "`runs/baseline_results/robustness/`, PPO in `runs/walk_v1_*/eval/`)."
    )

    if not RUNS.is_dir():
        st.error(f"Missing runs directory: {RUNS}")
        st.stop()

    methods, all_df = load_all_summaries(_cache_key())
    if not methods:
        st.error("No method summaries found under runs/.")
        st.stop()

    session_overview, session_videos = st.tabs(["1. Overview", "2. Videos"])
    with session_overview:
        render_overview_session(methods, all_df)
    with session_videos:
        render_videos_session(methods, all_df)


if __name__ == "__main__":
    main()

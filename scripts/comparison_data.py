"""Project comparison catalog, compatible evaluation loading, and indexed 30-second clips."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd
from eval_policy import METRICS_VERSION, FRICTIONS, PUSHES

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "configs/comparison_runs.json"


@dataclass(frozen=True)
class MethodRun:
    method_id: str
    label: str
    family: str
    stage: str
    training_seed: int | None
    evaluation_dir: Path
    video_dir: Path
    video_config: Path
    controller: str
    env_id: str
    run_dir: Path | None = None

    @property
    def summary_path(self) -> Path:
        return self.evaluation_dir / "summary.csv"


def load_catalog(path: Path = CATALOG_PATH, root: Path = REPO_ROOT) -> tuple[dict, dict[str, MethodRun]]:
    catalog = json.loads(path.read_text())
    if catalog.get("schema_version") != 1 or catalog.get("metrics_version") != METRICS_VERSION:
        raise ValueError("The comparison catalog needs evaluations from the current metric version.")
    methods = {}
    for record in catalog["methods"]:
        key = record["method_id"]
        if key in methods:
            raise ValueError(f"Duplicate method in comparison catalog: {key}")
        methods[key] = MethodRun(
            method_id=key, label=record["label"], family=record["family"],
            stage=record["stage"], training_seed=record.get("training_seed"),
            evaluation_dir=root / record["evaluation_dir"],
            video_dir=root / record["video_dir"], video_config=root / record["video_config"],
            controller=record["controller"], env_id=record["env_id"],
            run_dir=root / record["run_dir"] if record.get("run_dir") else None,
        )
    return catalog, methods


def _settings(method: MethodRun, path: Path, catalog: dict, video=False) -> dict:
    settings = json.loads(path.read_text())["settings"]
    expected = {
        "controller": method.controller, "env_id": method.env_id,
        "metrics_version": METRICS_VERSION, "seed_base": catalog["seed_base"],
        "episodes": 1 if video else catalog["episodes_per_condition"],
        "max_episode_steps": catalog["video_max_episode_steps"] if video else catalog["max_episode_steps"],
        "push_axis": "sagittal", "stochastic": False, "flight_tol_steps": 0,
        "min_swing_steps": 3, "contact_threshold_N": .001,
        "slip_speed_max": .01, "recontact_rate_max": .1, "stance_share": "0.6 / n_fingers",
    }
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"{method.label}: {key} is {settings.get(key)!r}; expected {value!r}.")
    if method.env_id not in {"WalkingHand-v3", "WalkingHandTactile-v3"}:
        raise ValueError(f"{method.label}: this comparison requires physical v3 dynamics.")
    # The remaining PPO env argument is a reward constant; state/actions/physics stay identical.
    if set(settings.get("env_kwargs", {})) - {"alive_bonus"}:
        raise ValueError(f"{method.label}: unexpected environment overrides need a separate comparison.")
    return settings


def _boolean(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.lower()
    if not text.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Invalid boolean in evaluation episodes.")
    return text.isin(["true", "1"])


def load_summary(method: MethodRun, catalog: dict) -> pd.DataFrame:
    _settings(method, method.evaluation_dir / "eval_config.json", catalog)
    summary = pd.read_csv(method.summary_path)
    episodes = pd.read_csv(method.evaluation_dir / "episodes.csv")
    summary["value"] = pd.to_numeric(summary["value"], errors="coerce")
    episodes["value"] = pd.to_numeric(episodes["value"], errors="coerce")
    required = {"condition", "value", "episodes", "fall_rate_mean", "walk_rules_ok_mean",
                *(f"r{i}_ok_mean" for i in range(1, 7))}
    if not required.issubset(summary.columns):
        raise ValueError(f"{method.label}: summary is missing current walking metrics.")
    expected_grid = {("nominal", -1.0)} | {("friction", x) for x in FRICTIONS} | {("push", x) for x in PUSHES}
    grid = set(zip(summary["condition"], summary["value"].fillna(-1)))
    if grid != expected_grid or len(summary) != len(expected_grid):
        raise ValueError(f"{method.label}: incomplete or duplicate test conditions.")
    n = catalog["episodes_per_condition"]
    if len(episodes) != len(expected_grid) * n or not summary["episodes"].eq(n).all():
        raise ValueError(f"{method.label}: wrong episode count.")
    episodes["_value"] = episodes["value"].fillna(-1)
    groups = episodes.groupby(["condition", "_value"], dropna=False)
    if set(groups.groups) != expected_grid or not all(
        len(group) == n and set(group["seed"]) == set(range(catalog["seed_base"], catalog["seed_base"] + n))
        for _, group in groups
    ):
        raise ValueError(f"{method.label}: missing or duplicate evaluation seeds.")
    episodes["_finished_rules"] = (
        ~_boolean(episodes["fell"]) & _boolean(episodes["walk_rules_ok"])
        & episodes["steps"].eq(catalog["max_episode_steps"])
    )
    # This joint count is an app analysis; the underlying evaluator/version is unchanged.
    finished = episodes.groupby(["condition", "_value"])["_finished_rules"].mean().reset_index()
    summary["_value"] = summary["value"].fillna(-1)
    summary = summary.merge(finished, on=["condition", "_value"], validate="one_to_one")
    return summary.drop(columns="_value").rename(columns={"_finished_rules": "finished_rules_rate_mean"})


@lru_cache(maxsize=8)
def _index(path: str, modified_ns: int) -> dict:
    return json.loads(Path(path).read_text()).get("videos", {})


def clip_info(path: Path, catalog: dict, root: Path = REPO_ROOT) -> dict | None:
    index_path = root / catalog["video_index"]
    if not path.is_file() or not index_path.is_file():
        return None
    entry = _index(str(index_path), index_path.stat().st_mtime_ns).get(str(path.relative_to(root)))
    stat = path.stat()
    if not entry or entry["size_bytes"] != stat.st_size or entry["mtime_ns"] != stat.st_mtime_ns:
        return None
    if not 0 < entry["duration_s"] <= catalog["video_max_episode_steps"] * .02 + .1:
        return None
    return entry


def resolve_video(method: MethodRun, catalog: dict, condition: str,
                  value: float | None = None, seed: int = 1000, root: Path = REPO_ROOT) -> Path | None:
    if condition not in {"nominal", "friction", "push"} or condition != "nominal" and value is None:
        return None
    try:
        _settings(method, method.video_config, catalog, video=True)
    except (OSError, KeyError, ValueError, TypeError):
        return None
    if seed != catalog["seed_base"]:
        return None
    if condition == "nominal":
        names = [f"nominal_seed{seed}.mp4"]
    else:
        names = list(dict.fromkeys(f"{condition}_{v}_seed{seed}.mp4"
                                  for v in (str(value), f"{value:g}", str(float(value)))))
    return next((method.video_dir / name for name in names
                 if clip_info(method.video_dir / name, catalog, root)), None)


def refresh_video_index(catalog: dict, methods: dict[str, MethodRun], root: Path = REPO_ROOT) -> dict:
    """Inspect real encoded durations; called when recordings change, never on app page load."""
    import imageio.v2 as imageio
    records = {}
    for method in methods.values():
        _settings(method, method.video_config, catalog, video=True)
        for path in sorted(method.video_dir.glob("*.mp4")):
            with imageio.get_reader(path) as reader:
                meta = reader.get_meta_data()
            stat = path.stat()
            duration = float(meta["duration"])
            if not 0 < duration <= catalog["video_max_episode_steps"] * .02 + .1:
                raise ValueError(f"{path}: clip is {duration} seconds; expected at most 30 seconds.")
            records[str(path.relative_to(root))] = {
                "duration_s": duration, "fps": float(meta["fps"]),
                "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            }
    target = root / catalog["video_index"]
    target.parent.mkdir(parents=True, exist_ok=True)
    result = {"max_duration_s": catalog["video_max_episode_steps"] * .02, "videos": records}
    target.write_text(json.dumps(result, indent=2) + "\n")
    _index.cache_clear()
    return result

"""Regression checks for result compatibility, joint outcomes, and exact video matching."""
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from comparison_data import MethodRun, load_summary, resolve_video
from eval_policy import FRICTIONS, PUSHES


class ComparisonDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.catalog = {
            "episodes_per_condition": 20, "seed_base": 1000, "max_episode_steps": 3000,
            "video_max_episode_steps": 1500, "video_index": "video_index.json",
        }
        self.settings = {
            "controller": "tip2d_cl", "env_id": "WalkingHand-v3", "metrics_version": 10,
            "seed_base": 1000, "episodes": 20, "max_episode_steps": 3000,
            "push_axis": "sagittal", "stochastic": False, "flight_tol_steps": 0,
            "min_swing_steps": 3, "contact_threshold_N": .001, "slip_speed_max": .01,
            "recontact_rate_max": .1, "stance_share": "0.6 / n_fingers", "env_kwargs": {},
        }
        self.method = MethodRun("tip2d_cl", "Tip CL", "baseline", "classical", None,
                                self.root, self.root / "videos", self.root / "video_config.json",
                                "tip2d_cl", "WalkingHand-v3")
        self.write_config()
        cases = [("nominal", "")] + [("friction", v) for v in FRICTIONS] + [("push", v) for v in PUSHES]
        self.episodes = []
        summaries = []
        for condition, value in cases:
            summaries.append({
                "condition": condition, "value": value, "episodes": 20,
                "fall_rate_mean": .05 if condition == "nominal" else 0,
                "walk_rules_ok_mean": 1, **{f"r{i}_ok_mean": 1 for i in range(1, 7)},
            })
            for seed in range(1000, 1020):
                self.episodes.append({
                    "condition": condition, "value": value, "seed": seed,
                    "steps": 3000, "fell": condition == "nominal" and seed == 1000,
                    "walk_rules_ok": True,
                })
        self.write_csv("summary.csv", summaries)
        self.write_csv("episodes.csv", self.episodes)

    def write_csv(self, name, rows):
        with (self.root / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def write_config(self):
        (self.root / "eval_config.json").write_text(json.dumps({"settings": self.settings}))

    def video(self, duration=30.02):
        self.method.video_dir.mkdir(exist_ok=True)
        path = self.method.video_dir / "nominal_seed1000.mp4"
        path.write_bytes(b"indexed-test-clip")
        settings = {**self.settings, "episodes": 1, "max_episode_steps": 1500}
        self.method.video_config.write_text(json.dumps({"settings": settings}))
        stat = path.stat()
        (self.root / "video_index.json").write_text(json.dumps({"videos": {
            str(path.relative_to(self.root)): {
                "duration_s": duration, "fps": 50, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            }
        }}))
        return path

    def test_joint_outcome_does_not_count_a_fall_as_success(self):
        data = load_summary(self.method, self.catalog)
        nominal = data[data["condition"] == "nominal"].iloc[0]
        self.assertEqual(nominal["walk_rules_ok_mean"], 1)
        self.assertAlmostEqual(nominal["finished_rules_rate_mean"], .95)

    def test_legacy_metric_version_is_rejected(self):
        self.settings["metrics_version"] = 9
        self.write_config()
        with self.assertRaisesRegex(ValueError, "metrics_version"):
            load_summary(self.method, self.catalog)

    def test_video_horizon_is_rejected_for_quantitative_comparison(self):
        self.settings["max_episode_steps"] = 1500
        self.write_config()
        with self.assertRaisesRegex(ValueError, "max_episode_steps"):
            load_summary(self.method, self.catalog)

    def test_duplicate_seed_is_rejected(self):
        self.episodes[1]["seed"] = 1000
        self.write_csv("episodes.csv", self.episodes)
        with self.assertRaisesRegex(ValueError, "seeds"):
            load_summary(self.method, self.catalog)

    def test_verified_clip_resolves(self):
        path = self.video()
        self.assertEqual(resolve_video(self.method, self.catalog, "nominal", root=self.root), path)

    def test_friction_never_falls_back_to_nominal(self):
        self.video()
        self.assertIsNone(resolve_video(self.method, self.catalog, "friction", None, root=self.root))
        self.assertIsNone(resolve_video(self.method, self.catalog, "friction", .1, root=self.root))

    def test_clip_with_wrong_duration_is_rejected(self):
        self.video(duration=60)
        self.assertIsNone(resolve_video(self.method, self.catalog, "nominal", root=self.root))

    def test_modified_unindexed_clip_is_rejected(self):
        path = self.video()
        path.write_bytes(b"replacement-needs-reindex")
        self.assertIsNone(resolve_video(self.method, self.catalog, "nominal", root=self.root))

    def test_wrong_controller_video_is_rejected(self):
        self.video()
        settings = {**self.settings, "controller": "tip2d_ol", "episodes": 1, "max_episode_steps": 1500}
        self.method.video_config.write_text(json.dumps({"settings": settings}))
        self.assertIsNone(resolve_video(self.method, self.catalog, "nominal", root=self.root))


if __name__ == "__main__":
    unittest.main()

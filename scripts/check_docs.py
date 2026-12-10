"""Check roadmap.md and CLAUDE.md against the rules in CLAUDE.md (rules 1 and 5).

Standard library only, so CI can run it without installing MuJoCo.

    python scripts/check_docs.py

Exit code 1 if any check fails. Each failure names the file, line and rule.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROADMAP = ROOT / "roadmap.md"
CLAUDE = ROOT / "CLAUDE.md"
EVAL = ROOT / "scripts" / "eval_policy.py"
RL_COMMON = ROOT / "scripts" / "rl_common.py"
ENV_INIT = ROOT / "walking_hand" / "__init__.py"

CONTROL_DT = 0.02  # s; envs run at 50 Hz (CLAUDE.md, "Classical baseline")

# Rule 1: roadmap is a status board with this structure, in this order.
REQUIRED_SECTIONS = [
    "## Goal",
    "## Current status",
    "## Key decisions",
    "## Open decisions",
    "## Phases",
    "## Eval metrics changelog",
    "## Env changelog",
]
MAX_ROADMAP_LINES = 250
MAX_BULLET_WORDS = 45
RELATIVE_DATES = re.compile(r"\b(today|yesterday|tomorrow|tonight|last night|this morning)\b", re.I)
DIARY_BLOCK = re.compile(r"^\*\*(update|status|note)\b[^*]*\d{4}-\d{2}-\d{2}", re.I)
NUMBERED_CHAIN = re.compile(r"\(1\).*\(2\)")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

errors: list[str] = []


def fail(path: Path, line: int | None, rule: str, msg: str) -> None:
    where = f"{path.name}:{line}" if line else path.name
    errors.append(f"{where}: [{rule}] {msg}")


def strip_code(text: str) -> str:
    return re.sub(r"`[^`]*`", "``", text)


def section(lines: list[str], heading: str) -> list[tuple[int, str]]:
    """Lines (1-based number, text) under a `## heading` until the next `## `."""
    out, inside = [], False
    for i, line in enumerate(lines, 1):
        if line.startswith("## "):
            inside = line.strip() == heading
            continue
        if inside:
            out.append((i, line))
    return out


def table_rows(body: list[tuple[int, str]]) -> list[tuple[int, list[str]]]:
    rows = []
    for i, line in body:
        s = line.strip()
        if not s.startswith("|") or set(s) <= set("|-: "):
            continue
        rows.append((i, [c.strip() for c in s.strip("|").split("|")]))
    return rows[1:]  # drop header


def constants(path: Path) -> dict[str, object]:
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def nesting_depth(text: str) -> int:
    depth = best = 0
    for ch in text:
        if ch == "(":
            depth += 1
            best = max(best, depth)
        elif ch == ")":
            depth = max(depth - 1, 0)
    return best


# ---------------------------------------------------------------- roadmap style

def check_roadmap_style(lines: list[str]) -> None:
    if len(lines) > MAX_ROADMAP_LINES:
        fail(ROADMAP, None, "rule 1, concise",
             f"{len(lines)} lines (max {MAX_ROADMAP_LINES}). Move run details to the PR or run folder.")

    headings = [(i, l.strip()) for i, l in enumerate(lines, 1) if l.startswith("## ")]
    found = [h for _, h in headings]
    pos = -1
    for req in REQUIRED_SECTIONS:
        if req not in found:
            fail(ROADMAP, None, "rule 1, structure", f"missing section '{req}'")
            continue
        idx = found.index(req)
        if idx < pos:
            fail(ROADMAP, headings[idx][0], "rule 1, structure", f"'{req}' is out of order")
        pos = max(pos, idx)

    in_table_section = False
    for i, raw in enumerate(lines, 1):
        if raw.startswith("## "):
            in_table_section = raw.strip() in ("## Env changelog",)  # owned by env PRs, rule 3
        if in_table_section:
            continue
        text = strip_code(raw)
        if DIARY_BLOCK.match(raw.strip()):
            fail(ROADMAP, i, "rule 1, no diary", "dated update block. Update the status in place instead.")
        if RELATIVE_DATES.search(text):
            fail(ROADMAP, i, "rule 1, dates", f"relative date '{RELATIVE_DATES.search(text).group(0)}'. Use YYYY-MM-DD.")
        if raw.lstrip().startswith(("- ", "* ")) or re.match(r"\s*\d+\. ", raw):
            words = len(text.split())
            if words > MAX_BULLET_WORDS:
                fail(ROADMAP, i, "rule 1, one fact per bullet", f"bullet has {words} words (max {MAX_BULLET_WORDS}).")
            if NUMBERED_CHAIN.search(text):
                fail(ROADMAP, i, "rule 1, one fact per bullet", "(1) (2) list inside a bullet. Split it.")
            if text.count(";") >= 2:
                fail(ROADMAP, i, "rule 1, one fact per bullet", "semicolon chain. Split it.")
            if nesting_depth(text) > 1:
                fail(ROADMAP, i, "rule 1, readability", "nested parentheses.")

    for i, cells in table_rows(section(lines, "## Key decisions")):
        if len(cells) < 3 or not ISO_DATE.match(cells[0]):
            fail(ROADMAP, i, "rule 1, decisions", "Key decisions row needs: YYYY-MM-DD | decision | reason.")


# ------------------------------------------------------- docs match the code

def check_metrics_version(lines: list[str]) -> None:
    version = constants(EVAL).get("METRICS_VERSION")
    rows = table_rows(section(lines, "## Eval metrics changelog"))
    listed = [c[0] for _, c in rows if c]
    if not listed:
        fail(ROADMAP, None, "rule 5, metrics", "Eval metrics changelog has no rows.")
        return
    if f"v{version}" not in listed:
        fail(ROADMAP, None, "rule 5, metrics",
             f"eval_policy.py has METRICS_VERSION = {version}, but the Eval metrics changelog has no 'v{version}' row.")
    elif listed[-1] != f"v{version}":
        fail(ROADMAP, None, "rule 5, metrics",
             f"last Eval metrics changelog row is {listed[-1]}, but METRICS_VERSION = {version}.")


def check_env_versions(lines: list[str]) -> None:
    ids = re.findall(r'register\(\s*id="([A-Za-z]+-v\d+)"', ENV_INIT.read_text())
    changelog = "\n".join(l for _, l in section(lines, "## Env changelog"))
    newest: dict[str, int] = {}
    for env_id in ids:
        name, v = env_id.rsplit("-v", 1)
        newest[name] = max(newest.get(name, -1), int(v))
    for name, v in newest.items():
        if f"{name}-v{v}" not in changelog:
            fail(ROADMAP, None, "rule 3, env changelog",
                 f"{name}-v{v} is registered in walking_hand/__init__.py but not in the Env changelog.")


def check_walking_rules() -> None:
    text = CLAUDE.read_text()
    if "### 5. Project rules" not in text:
        fail(CLAUDE, None, "rule 5", "section '### 5. Project rules for every controller' is missing.")
        return
    rows = {c[0].split()[0]: c for _, c in table_rows(list(enumerate(text.splitlines(), 1)))
            if c and re.match(r"R[1-6]\b", c[0])}
    ev, rl = constants(EVAL), constants(RL_COMMON)

    def fmt(x: float) -> str:
        return f"{x:g}"

    expected = {
        "R1": f"{rl.get('FLIGHT_TOL')} control step",
        "R2": f"{fmt(rl.get('MIN_SWING', 0) * CONTROL_DT)} s",
        "R4": f"{fmt(ev.get('SLIP_SPEED_MAX', 0) * 100)} cm/s",
        "R5": f"{fmt(ev.get('RECONTACT_RATE_MAX', 0))} short re-contacts",
        "R6": f"≥ {fmt(rl.get('STANCE_SHARE', 0))} / n",
    }
    for rule in ("R1", "R2", "R3", "R4", "R5", "R6"):
        if rule not in rows:
            fail(CLAUDE, None, "rule 5, walking rules", f"{rule} missing from the walking-rules table.")
            continue
        want = expected.get(rule)
        if want and want not in " ".join(rows[rule]):
            fail(CLAUDE, None, "rule 5, walking rules",
                 f"{rule} row does not say '{want}', which is what the code uses.")
    if rl.get("CONTACT_N") != ev.get("CONTACT_THRESHOLD"):
        fail(CLAUDE, None, "rule 5, walking rules",
             "rl_common.CONTACT_N and eval_policy.CONTACT_THRESHOLD differ: training and eval disagree on contact.")


def main() -> int:
    lines = ROADMAP.read_text().splitlines()
    check_roadmap_style(lines)
    check_metrics_version(lines)
    check_env_versions(lines)
    check_walking_rules()
    if errors:
        print(f"Docs check failed ({len(errors)}):")
        for e in errors:
            print(f"  {e}")
        print("Rules: CLAUDE.md, rule 1 (how to write roadmap.md) and rule 5 (project rules).")
        return 1
    print("Docs check passed: roadmap.md and CLAUDE.md follow rules 1 and 5 and match the code.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

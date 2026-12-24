"""The CI eval gate: the fixed subset, the baseline, and the pass/fail rule."""

import json
from collections import Counter

import pytest

from eval import gate
from eval.suites import FAST_CASES, load_suite


def test_fast_subset_is_fixed_balanced_and_visible():
    ids = FAST_CASES.read_text().split()
    assert ids == gate.select_subset()  # the committed file is what the rule picks
    cases = load_suite("seeded", "fast")
    assert sorted(c.id for c in cases) == sorted(ids) and len(ids) == 50
    visible = {c.id for c in load_suite("seeded", "visible")}
    assert set(ids) <= visible
    kinds = Counter(c.category if c.kind == "bug" else "control" for c in cases)
    assert kinds.pop("control") == gate.CONTROLS
    assert set(kinds.values()) == {gate.BUGS_PER_CATEGORY} and len(kinds) == 10


def test_committed_baseline_rebuilds_from_the_committed_runs():
    if not gate.BASELINE.exists():
        pytest.skip("no baseline committed yet")
    committed = json.loads(gate.BASELINE.read_text())
    assert gate.build_baseline(gate.BASELINE_RUNS) == {
        k: v for k, v in committed.items() if k != "injection"
    }
    if "injection" in committed:  # S20
        assert gate.build_injection_baseline(gate.INJECTION_RUNS) == committed["injection"]


def test_margin_is_the_spread_but_never_less_than_one_case():
    assert gate.limits([0.9, 0.9, 0.9], 0.05, -1)["limit"] == 0.85
    wide = gate.limits([0.8, 0.9, 1.0], 0.05, -1)
    assert wide["spread"] == wide["margin"] == 0.2 and wide["limit"] == 0.7
    assert gate.limits([0.0, 0.1], 0.05, +1)["limit"] == 0.15


BASELINE = {
    "system": "haiku-pr",
    "cases": 50,
    "case_ids_sha256": gate.ids_sha256(FAST_CASES.read_text().split()),
    "bugs": 30,
    "controls": 20,
    "command": "python -m eval.gate baseline",
    "recall": {"mean": 0.9333, "min": 0.9333, "max": 0.9333, "limit": 0.9},
    "fp_per_pr": {"mean": 0.0, "min": 0.0, "max": 0.0, "limit": 0.05},
    "recall_by_category": {"off_by_one": 0.33},
}


def fake_run(tmp_path, misses=0, false_positives=0, errors=0, drop=0, system="haiku-pr"):
    """A judged gate run: `misses` bugs missed, FPs on controls, failed reviews."""
    cases = load_suite("seeded", "fast")[drop:]
    rows, bugs, controls = [], 0, 0
    for c in cases:
        row = {"case_id": c.id, "kind": c.kind, "category": c.category, "status": "ok"}
        row |= {"n_findings": 1, "hits": [], "false_positives": 0}
        if c.kind == "bug":
            row["hits"] = [bugs >= misses for _ in c.bugs]
            bugs += 1
        else:
            row["false_positives"] = int(controls < false_positives)
            controls += 1
        if errors and len(rows) < errors:
            row["status"] = "error"
        rows.append(row)
    run = tmp_path / "gate"
    (run / "judged").mkdir(parents=True)
    manifest = {"system": {"name": system}, "git": {"commit": "abcdef1234"}}
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "judged" / "seeded__structured.json").write_text(json.dumps({"cases": rows}))
    return run


@pytest.mark.parametrize(
    ("kwargs", "passed", "reason"),
    [
        ({}, True, None),
        ({"misses": 3, "false_positives": 1}, True, None),  # at the limits: passes
        ({"misses": 4}, False, "recall 0.87 is below the limit 0.90"),
        ({"false_positives": 2}, False, "above the limit 0.05"),
        ({"drop": 5}, False, "incomplete: 45 of 50"),
        ({"errors": 6}, False, "6 of 50 reviews failed"),
        ({"system": "gemini-pr"}, False, "the run is gemini-pr"),
    ],
)
def test_gate_rule(tmp_path, kwargs, passed, reason):
    run = fake_run(tmp_path, **kwargs)
    ok, summary, reasons = gate.check(run, BASELINE)
    assert ok is passed
    if reason:
        assert any(reason in r for r in reasons)
    text = gate.report(ok, summary, reasons, BASELINE, run)
    assert text.startswith(gate.MARKER)
    assert ("passed" if passed else "failed") in text.splitlines()[1]


def test_check_command_exits_1_and_writes_the_report(tmp_path):
    fake_run(tmp_path, misses=10)
    base = tmp_path / "baseline.json"
    base.write_text(json.dumps(BASELINE))
    out = tmp_path / "gate.md"
    args = ["--runs-dir", str(tmp_path), "check", "--run", "gate", "--baseline", str(base)]
    with pytest.raises(SystemExit) as exc:
        gate.main([*args, "--report", str(out)])
    assert exc.value.code == 1
    assert "Eval gate failed" in out.read_text()

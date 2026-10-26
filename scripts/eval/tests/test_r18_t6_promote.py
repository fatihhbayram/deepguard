"""R18-T6 promotion gate: exact input digests, coverage-aware census, G1-G3, fail-closed decision, LOCKED_TEST never loaded, determinism, report, CLI."""

import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

from eval import r18_t3_freeze_split as t3
from eval import r18_t4_characterize as t4
from eval import r18_t5_calibrate as t5
from eval import r18_t6_promote as pr

AI, REAL, FLAG, NO_SIGNAL, INC = pr.AI, pr.REAL, t5.FLAG, t5.NO_SIGNAL, t5.INCONCLUSIVE


def sha(tag):
    return hashlib.sha256(str(tag).encode()).hexdigest()


def fake_anchors(**over):
    a = {"ruleset_version": "r9-v5.0.0", "svd_t_high": 0.9550971388816833,
         "face_t_high": 0.9867589175701141, "lip_t_high": 0.22962537594139576,
         "risk_engine_worktree_matches_head": True}
    a.update(over)
    return lambda: a


def per_case(real_fp, real_neg, real_inc, ai_tp, ai_neg, ai_inc):
    rows, i = [], 0
    for gt, outcome, n in ((REAL, FLAG, real_fp), (REAL, NO_SIGNAL, real_neg), (REAL, INC, real_inc),
                           (AI, FLAG, ai_tp), (AI, NO_SIGNAL, ai_neg), (AI, INC, ai_inc)):
        for _ in range(n):
            rows.append({"ground_truth": gt, "outcome": outcome, "sha256": sha(i),
                         "probability": None})
            i += 1
    return rows


def entry(challenger, rows):
    m = t5.coverage_metrics([(int(r["ground_truth"] == AI), r["outcome"], None) for r in rows])
    return {"challenger_id": challenger, "metrics": m, "per_case": rows}


# The frozen T5 VAL shape in miniature: 0-FP candidates detect nothing, detectors that detect
# also flag REAL controls.
CANDIDATES = {
    "C1_PLATT": ("C1", (7, 21, 3, 11, 3, 15)),
    "C2_P90": ("C2", (0, 28, 3, 0, 14, 15)),
    "C3_LIP": ("C3", (0, 21, 10, 0, 4, 25)),
}
WINNER = "C2_P90"


def write(path, payload):
    t4.write_json(path, payload)
    return path


def build_inputs(tmp_path, candidates=CANDIDATES, n_expected=None):
    """A complete, consistently linked set of frozen inputs, and their approved digests."""
    records = [{"sha256": sha(f"r{i}"), "split": s}
               for i, s in enumerate([t3.DEV] * 3 + [t3.VAL] * 2 + [t3.LOCKED_TEST] * 4)]
    freeze = {"schema": "r18-t3-freeze-v1", "records": records,
              "split_summary": {t3.LOCKED_TEST: {"total_cases": 4, "total_clusters": 3}}}
    freeze["manifest_sha256"] = t3.manifest_digest(records)
    registry = t5.seal({"schema": t5.SCHEMA_REGISTRY,
                        "freeze": {"manifest_sha256": freeze["manifest_sha256"]},
                        "candidates": [{"candidate_id": cid} for cid in candidates]})
    policy = t5.seal({"schema": t5.SCHEMA_POLICY, "policy_name": "p"})
    paths = {"r18_t3_freeze": write(tmp_path / "freeze.json", freeze),
             "r18_t5_candidate_registry": write(tmp_path / "registry.json", registry),
             "r18_t5_selection_policy": write(tmp_path / "policy.json", policy)}
    ev = {"schema": t5.SCHEMA_VAL_EVALUATION, "partition": t3.VAL,
          "inputs": {"candidate_registry_sha256": registry["seal"]["sha256"],
                     "selection_policy_sha256": policy["seal"]["sha256"]},
          "val": {cid: entry(ch, per_case(*counts)) for cid, (ch, counts) in candidates.items()}}
    paths["r18_t5_val_evaluation"] = write(tmp_path / "evaluation.json", ev)
    spec = {"schema": t5.SCHEMA_SPEC, "winner": {"candidate_id": WINNER},
            "inputs": {"val_evaluation_sha256": t4.sha256_file(paths["r18_t5_val_evaluation"])}}
    paths["r18_t5_challenger_spec"] = write(tmp_path / "spec.json", spec)
    expected = {"r18_t3_freeze": freeze["manifest_sha256"],
                "r18_t5_candidate_registry": registry["seal"]["sha256"],
                "r18_t5_selection_policy": policy["seal"]["sha256"],
                "r18_t5_val_evaluation": t4.sha256_file(paths["r18_t5_val_evaluation"]),
                "r18_t5_challenger_spec": t4.sha256_file(paths["r18_t5_challenger_spec"])}
    return paths, expected


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "EXPECTED_CANDIDATES", len(CANDIDATES))
    return build_inputs(tmp_path)


def args_for(paths, tmp_path):
    return pr.build_parser().parse_args([
        "all", "--freeze", str(paths["r18_t3_freeze"]),
        "--registry", str(paths["r18_t5_candidate_registry"]),
        "--policy", str(paths["r18_t5_selection_policy"]),
        "--evaluation", str(paths["r18_t5_val_evaluation"]),
        "--spec", str(paths["r18_t5_challenger_spec"]),
        "--out", str(tmp_path / "decision.json"), "--decision", str(tmp_path / "decision.json"),
        "--report-out", str(tmp_path / "report.md")])


@pytest.fixture
def cli(inputs, tmp_path, monkeypatch):
    paths, expected = inputs
    monkeypatch.setattr(pr, "EXPECTED_DIGESTS", expected)
    monkeypatch.setattr(t4, "introspect_anchors", fake_anchors())
    return args_for(paths, tmp_path)


def real_gate():
    ev = json.loads(pr.VAL_EVALUATION.read_text())
    reg = json.loads(pr.REGISTRY.read_text())
    return ev, pr.evaluate_gate(ev, reg)


# --- inputs -----------------------------------------------------------------------------------

def test_inputs_verify_when_present_and_exact(inputs):
    paths, expected = inputs
    loaded, digests = pr.verify_inputs(paths, expected)
    assert digests == expected and set(loaded) == set(pr.INPUTS)


def test_abbreviated_digest_is_rejected(inputs):
    paths, expected = inputs
    short = dict(expected, r18_t3_freeze=expected["r18_t3_freeze"][:8])
    with pytest.raises(pr.IntegrityError, match="r18_t3_freeze"):
        pr.verify_inputs(paths, short)


def test_corrupted_artifact_is_rejected(inputs):
    paths, expected = inputs
    p = paths["r18_t5_challenger_spec"]
    p.write_text(p.read_text().replace(WINNER, "C1_PLATT"))
    with pytest.raises(pr.IntegrityError, match="r18_t5_challenger_spec"):
        pr.verify_inputs(paths, expected)


def test_resealed_registry_still_fails_the_approved_digest(inputs):
    paths, expected = inputs
    reg = json.loads(paths["r18_t5_candidate_registry"].read_text())
    reg["candidates"].append({"candidate_id": "NEW"})
    write(paths["r18_t5_candidate_registry"], t5.seal(reg))
    with pytest.raises(pr.IntegrityError, match="r18_t5_candidate_registry"):
        pr.verify_inputs(paths, expected)


def test_missing_artifact_is_rejected(inputs):
    paths, expected = inputs
    paths["r18_t5_selection_policy"].unlink()
    with pytest.raises(pr.IntegrityError, match="missing"):
        pr.verify_inputs(paths, expected)


def test_wrong_schema_is_rejected(inputs):
    paths, expected = inputs
    spec = json.loads(paths["r18_t5_challenger_spec"].read_text())
    spec["schema"] = "other"
    write(paths["r18_t5_challenger_spec"], spec)
    with pytest.raises(pr.IntegrityError, match="schema"):
        pr.verify_inputs(paths, expected)


def test_broken_cross_link_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "EXPECTED_CANDIDATES", len(CANDIDATES))
    paths, expected = build_inputs(tmp_path)
    spec = json.loads(paths["r18_t5_challenger_spec"].read_text())
    spec["inputs"]["val_evaluation_sha256"] = "0" * 64
    write(paths["r18_t5_challenger_spec"], spec)
    expected["r18_t5_challenger_spec"] = t4.sha256_file(paths["r18_t5_challenger_spec"])
    with pytest.raises(pr.IntegrityError, match="spec -> evaluation"):
        pr.verify_inputs(paths, expected)


def test_candidate_count_must_match_the_plan(tmp_path):
    paths, expected = build_inputs(tmp_path)  # 3 candidates against the plan's 15
    with pytest.raises(pr.IntegrityError, match="15"):
        pr.verify_inputs(paths, expected)


def test_challenger_spec_digest_is_the_committed_raw_file_digest():
    assert pr.EXPECTED_DIGESTS["r18_t5_challenger_spec"] == \
        "6ce9d91c88e5f922c72065a0e51a518feb4d644a1a553e53304fcaabe1f13699"
    assert pr.INPUTS["r18_t5_challenger_spec"][1] == pr.FILE


def test_approved_digests_are_full_length():
    assert all(len(d) == 64 and int(d, 16) >= 0 for d in pr.EXPECTED_DIGESTS.values())


def test_frozen_repository_inputs_verify():
    """The committed T3/T5 artifacts against the digests approved in plan §5."""
    _, digests = pr.verify_inputs()
    assert digests == pr.EXPECTED_DIGESTS


# --- production -------------------------------------------------------------------------------

def test_production_ruleset_and_thresholds_verify():
    p = pr.verify_production(fake_anchors())
    assert p["active_ruleset_version"] == "r9-v5.0.0"
    assert p["production_anchors"] == pr.PRODUCTION_ANCHORS
    assert p["production_thresholds_modified"] is False


@pytest.mark.parametrize("over", [{"ruleset_version": "r10-v6.0.0"}, {"face_t_high": 0.9},
                                  {"risk_engine_worktree_matches_head": False}])
def test_production_drift_is_rejected(over):
    with pytest.raises(pr.IntegrityError):
        pr.verify_production(fake_anchors(**over))


def test_production_anchors_at_head_are_r9():
    assert pr.verify_production()["active_ruleset_version"] == "r9-v5.0.0"


# --- census and gate --------------------------------------------------------------------------

def test_real_census_and_coverage():
    c = pr.census(per_case(2, 26, 3, 0, 0, 0))
    assert (c["total_real"], c["decided_real"], c["inconclusive_real"], c["observed_fp_count"]) \
        == (31, 28, 3, 2)
    assert c["real_coverage"] == 28 / 31 and c["empirical_fpr_on_decided"] == 2 / 28


def test_ai_census_coverage_tpr_and_recall():
    c = pr.census(per_case(0, 0, 0, 11, 3, 15))
    assert (c["total_ai"], c["decided_ai"], c["inconclusive_ai"], c["tp"]) == (29, 14, 15, 11)
    assert c["ai_coverage"] == 14 / 29
    assert c["decided_ai_tpr"] == 11 / 14 and c["end_to_end_ai_recall"] == 11 / 29


def test_empty_denominators_are_none_not_zero():
    c = pr.census(per_case(0, 0, 4, 0, 0, 5))
    assert c["real_coverage"] == 0.0 and c["empirical_fpr_on_decided"] is None
    assert c["decided_ai_tpr"] is None and c["end_to_end_ai_recall"] == 0.0


def test_census_must_match_frozen_metrics():
    e = entry("C2", per_case(0, 28, 3, 0, 14, 15))
    e["metrics"]["observed_fp_count"] = 1
    with pytest.raises(pr.IntegrityError, match="observed_fp_count"):
        pr.candidate_census("X", e)


def trace(counts, baseline=0.0):
    return pr.gate_trace("X", "C", pr.census(per_case(*counts)), baseline)


def test_g1_passes_at_zero_fp_and_fails_on_any_fp():
    assert trace((0, 28, 3, 0, 14, 15))["G1_safety_coverage_aware"] is True
    assert trace((1, 27, 3, 5, 9, 15))["G1_safety_coverage_aware"] is False


def test_g1_is_not_evaluable_when_no_real_was_decided():
    t = trace((0, 0, 31, 3, 11, 15))  # abstains on every REAL, detects AI
    assert t["G1_status"] == "NOT_EVALUABLE" and t["G1_safety_coverage_aware"] is False
    assert t["G2_positive_detection"] and t["G3_baseline_superiority"] and not t["eligible"]
    assert trace((0, 1, 30, 3, 11, 15))["G1_status"] == "PASS"  # no coverage minimum


def test_g2_fails_at_zero_tp_and_passes_with_positive_recall_and_tpr():
    assert trace((0, 28, 3, 0, 14, 15))["G2_positive_detection"] is False
    assert trace((0, 28, 3, 0, 0, 29))["G2_positive_detection"] is False  # nothing decided
    assert trace((0, 28, 3, 3, 11, 15))["G2_positive_detection"] is True


def test_g3_is_strict_against_the_baseline():
    assert trace((0, 28, 3, 0, 14, 15))["G3_baseline_superiority"] is False  # 0.0 > 0.0
    assert trace((0, 28, 3, 3, 11, 15))["G3_baseline_superiority"] is True
    assert trace((0, 28, 3, 3, 11, 15), baseline=3 / 29)["G3_baseline_superiority"] is False


def test_eligibility_requires_all_three():
    assert trace((0, 28, 3, 3, 11, 15))["eligible"] is True
    assert trace((1, 27, 3, 3, 11, 15))["eligible"] is False


def test_gate_output_changes_mechanically_with_the_evidence(inputs):
    paths, _ = inputs
    ev = json.loads(paths["r18_t5_val_evaluation"].read_text())
    reg = json.loads(paths["r18_t5_candidate_registry"].read_text())
    assert pr.evaluate_gate(ev, reg)["gate_status"] == pr.FAILED
    ev2 = copy.deepcopy(ev)
    ev2["val"][WINNER] = entry("C2", per_case(0, 28, 3, 2, 12, 15))
    g = pr.evaluate_gate(ev2, reg)
    assert (g["gate_status"], g["eligible_candidate_ids"]) == (pr.PASSED, [WINNER])
    with pytest.raises(pr.Refusal, match="admitted"):
        pr.build_decision({"r18_t5_challenger_spec": {"winner": {"candidate_id": WINNER}}},
                          {}, g, {})


# --- the frozen T5 evidence -------------------------------------------------------------------

def test_frozen_t5_gate_evaluates_15_and_admits_none():
    _, g = real_gate()
    assert g["total_candidates_evaluated"] == 15 and g["eligible_candidates_count"] == 0
    assert (g["gate_status"], g["gate_reason"]) == ("FAILED", "NO_VIABLE_CHALLENGER_ADMITTED")


def test_frozen_t5_traces_are_read_from_the_evaluation():
    ev, g = real_gate()
    for t in g["gate_traces"]:
        m = ev["val"][t["candidate_id"]]["metrics"]
        assert all(t["census"][k] == m[k] for k in pr.CENSUS_KEYS + pr.RATIO_KEYS)
    by = {t["candidate_id"]: t for t in g["gate_traces"]}
    w = by["C2_B7_P90_RAW_TAU1"]
    assert (w["G1_safety_coverage_aware"], w["G2_positive_detection"],
            w["G3_baseline_superiority"]) == (True, False, False)
    assert (w["census"]["decided_real"], w["census"]["tp"], w["census"]["total_ai"]) == (28, 0, 29)
    assert (by["C1_B7_MEAN_PLATT_05"]["census"]["tp"],
            by["C1_B7_MEAN_PLATT_05"]["census"]["observed_fp_count"]) == (11, 7)
    assert (by["C1_B7_MEAN_ISOTONIC_05"]["census"]["tp"],
            by["C1_B7_MEAN_ISOTONIC_05"]["census"]["observed_fp_count"]) == (12, 12)
    zero_fp = [t for t in g["gate_traces"] if t["G1_safety_coverage_aware"]]
    assert len(zero_fp) == 6 and all(t["census"]["tp"] == 0 for t in zero_fp)


# --- decision, determinism, LOCKED_TEST ---------------------------------------------------------

def test_decision_record(cli, tmp_path):
    pr.cmd_decide(cli)
    d = json.loads((tmp_path / "decision.json").read_text())
    assert d["$schema"] == pr.SCHEMA_DECISION and d["decision_timestamp"] == "2026-10-26T12:00:00Z"
    assert d["promotion_eligibility_gate"]["gate_status"] == "FAILED"
    assert d["promotion_eligibility_gate"]["gate_reason"] == "NO_VIABLE_CHALLENGER_ADMITTED"
    assert d["promotion_eligibility_gate"]["eligible_candidates_count"] == 0
    assert d["promotion_decision"] == {"verdict": "NO_PROMOTION",
                                       "action": "RETAIN_PRODUCTION_UNMODIFIED",
                                       "ruleset_in_force": "r9-v5.0.0"}
    assert d["production_status"]["production_thresholds_modified"] is False
    assert d["locked_test_status"] == {"state": "SEALED_UNSCORED", "wording": pr.LOCKED_TEST_WORDING,
                                       "cases_preserved": 4, "clusters_preserved": 3}
    assert d["mechanical_winner"]["candidate_id"] == WINNER
    assert len(d["promotion_eligibility_gate"]["gate_traces"]) == len(CANDIDATES)
    assert set(d["input_verifications"]) == {f"{n}_sha256" for n in pr.INPUTS}


def test_decision_is_byte_identical_on_rerun(cli, tmp_path):
    pr.cmd_decide(cli)
    first = (tmp_path / "decision.json").read_bytes()
    pr.cmd_decide(cli)
    assert (tmp_path / "decision.json").read_bytes() == first


def test_failed_verification_writes_nothing(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "EXPECTED_DIGESTS", dict(pr.EXPECTED_DIGESTS, r18_t3_freeze="0" * 64))
    with pytest.raises(pr.IntegrityError):
        pr.cmd_all(cli)
    assert not (tmp_path / "decision.json").exists() and not (tmp_path / "report.md").exists()


def test_all_never_loads_a_partition_and_leaves_inputs_unchanged(cli, inputs, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("load_partition called by R18-T6")
    monkeypatch.setattr(t3, "load_partition", refuse)
    monkeypatch.setattr(t5, "load_partition", refuse)
    before = {n: Path(p).read_bytes() for n, p in inputs[0].items()}
    pr.cmd_all(cli)
    assert {n: Path(p).read_bytes() for n, p in inputs[0].items()} == before


def test_no_locked_test_scoring_path_in_source():
    tree = ast.parse(Path(pr.__file__).read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
        {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"load_partition", "score_val", "assemble_val", "evaluate", "decide",
                        "calibration", "introspect_anchors_container"}
    imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in n.names}
    assert not any(m.startswith(("app", "apps", "subprocess", "requests", "docker"))
                   for m in imported)


# --- report and CLI ---------------------------------------------------------------------------

def test_report_renders_the_decision(cli, tmp_path):
    pr.cmd_all(cli)
    text = (tmp_path / "report.md").read_text()
    for s in ("NO_PROMOTION", "r9-v5.0.0", "SEALED_UNSCORED", pr.LOCKED_TEST_WORDING,
              "NO_VIABLE_CHALLENGER_ADMITTED", f"`{WINNER}`", "Phase rule compliance"):
        assert s in text
    assert text.count("| `C") >= len(CANDIDATES)


@pytest.mark.parametrize("cmd,func", [("verify-inputs", pr.cmd_verify_inputs),
                                      ("evaluate-gate", pr.cmd_evaluate_gate),
                                      ("decide", pr.cmd_decide), ("report", pr.cmd_report),
                                      ("all", pr.cmd_all)])
def test_cli_routes_subcommands(cmd, func):
    args = pr.build_parser().parse_args([cmd])
    assert args.func is func and Path(args.out) == pr.DECISION


def test_cli_main_runs_end_to_end(cli, tmp_path, capsys):
    argv = [a if not isinstance(a, Path) else str(a) for a in [
        "all", "--freeze", cli.freeze, "--registry", cli.registry, "--policy", cli.policy,
        "--evaluation", cli.evaluation, "--spec", cli.spec, "--out", cli.out,
        "--decision", cli.decision, "--report-out", cli.report_out]]
    pr.main(argv)
    out = capsys.readouterr().out
    assert "FAILED NO_VIABLE_CHALLENGER_ADMITTED" in out and "NO_PROMOTION" in out

"""R18-T5 calibration challengers: partition guard, aggregation math, Platt/isotonic, coverage accounting, Clopper-Pearson, status-only C4, sealed VAL boundary, mechanical selection, determinism."""

import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from eval import r18_t3_freeze_split as t3
from eval import r18_t5_calibrate as cb

FACE, LIP = cb.FACE, cb.LIP


def sha(tag):
    return hashlib.sha256(str(tag).encode()).hexdigest()


def face(probs, status="SUCCESS"):
    if status != "SUCCESS":
        return {"status": status, "score": None}
    return {"status": "SUCCESS", "score": float(np.mean(probs)),
            "evidence": {"frame_probabilities": list(probs), "frames_scored": len(probs)}}


def lip(logits, status="SUCCESS"):
    if status != "SUCCESS":
        return {"status": status, "score": None}
    return {"status": "SUCCESS", "score": float(cb.sigmoid(np.mean(logits))),
            "evidence": {"window_logits": list(logits), "windows_scored": len(logits)}}


def case(i, gt, f, lp=None):
    return {"sha256": sha(i), "ground_truth": gt, "source_cluster_id": f"cl{i}",
            "detectors": {FACE: f, LIP: lp if lp is not None else lip(None, "ABSTAINED")}}


def synthetic_dev():
    """A small DEV-like cohort where B7 and Lip separate imperfectly."""
    rng = np.random.default_rng(7)
    cases = []
    for i in range(40):
        ai = i % 2 == 0
        p = np.clip(rng.normal(0.65 if ai else 0.5, 0.12, size=6), 0.01, 0.99)
        z = rng.normal(1.0 if ai else -1.0, 1.0, size=3)
        cases.append(case(i, cb.AI if ai else cb.REAL, face(p.tolist()),
                          lip(z.tolist()) if i % 3 else None))
    return cases


@pytest.fixture(scope="module")
def registry():
    cal = cb.calibration(synthetic_dev())
    return cb.candidate_registry(cal, "c" * 64, "d" * 64, {"DEV": {}})


# --- partitions -------------------------------------------------------------------------------

@pytest.mark.parametrize("split", ["LOCKED_TEST", "TEST", "dev", "val"])
def test_load_partition_refuses_before_opening_the_freeze(split, monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(t3, "load_partition", lambda *a, **k: called.append(a) or [])
    with pytest.raises(cb.PartitionViolationError):
        cb.load_partition(split, tmp_path / "never_opened.json")
    assert called == []


def test_partition_counts_are_read_from_the_freeze():
    meta = cb.partition_metadata()
    got = {s: (meta[s]["total_cases"], meta[s]["total_clusters"], meta[s]["ai_cases"],
               meta[s]["real_cases"]) for s in t3.SPLITS}
    assert got == {"DEV": (155, 114, 72, 83), "VAL": (60, 54, 29, 31),
                   "LOCKED_TEST": (91, 74, 44, 47)}


@pytest.mark.parametrize("split", ["DEV", "VAL"])
def test_load_partition_returns_only_that_split(split):
    records = cb.load_partition(split)
    assert {r["split"] for r in records} == {split}
    assert len(records) == cb.partition_metadata()[split]["total_cases"]


def test_module_never_names_a_locked_test_load():
    src = open(cb.__file__).read()
    assert 'load_partition(t3.LOCKED_TEST' not in src and '"LOCKED_TEST")' not in src


# --- aggregation math -------------------------------------------------------------------------

def test_b7_aggregations_on_a_known_vector():
    p = [0.1, 0.9, 0.2, 0.8, 0.85, 0.3, 0.4, 0.5]
    a = cb.B7_AGGREGATIONS
    assert a["mean"](p) == pytest.approx(np.mean(p))
    assert a["median"](p) == pytest.approx(0.45)
    assert a["max"](p) == 0.9
    assert a["top_k_mean_k2"](p) == pytest.approx((0.9 + 0.85) / 2)
    assert a["top_k_mean_k3"](p) == pytest.approx((0.9 + 0.85 + 0.8) / 3)
    assert a["top_k_mean_top25pct"](p) == pytest.approx((0.9 + 0.85) / 2)  # ceil(0.25*8) = 2
    assert a["p90"](p) == pytest.approx(np.percentile(p, 90))
    assert a["consecutive_high_m2"](p) == pytest.approx(0.8)  # min(0.8, 0.85)


def test_top_k_and_fraction_handle_short_vectors():
    assert cb.top_k_mean([0.4], 3) == 0.4
    assert cb.top_k_mean([0.4, 0.6], 3) == pytest.approx(0.5)
    assert cb.top_fraction_mean([0.1, 0.2, 0.3, 0.4, 0.5], 0.25) == pytest.approx(0.45)  # ceil(1.25)=2
    assert cb.top_fraction_mean([0.7], 0.25) == 0.7
    assert cb.top_fraction_mean([0.1, 0.2, 0.3, 0.9], 0.25) == 0.9  # exactly 1, not 2


def test_consecutive_high_is_temporal_not_sorted():
    assert cb.consecutive_high([0.9, 0.1, 0.9, 0.1]) == pytest.approx(0.1)
    assert cb.consecutive_high([0.1, 0.9, 0.9, 0.1]) == pytest.approx(0.9)
    assert cb.consecutive_high([0.7]) == 0.7


def test_lip_logit_versus_sigmoid_aggregations():
    z = [4.0, -4.0, 0.0]
    a = cb.LIP_AGGREGATIONS
    assert a["sigmoid_mean_logit"](z) == pytest.approx(0.5)
    assert a["mean_sigmoid"](z) == pytest.approx(np.mean(1 / (1 + np.exp(-np.array(z)))))
    assert a["max_sigmoid"](z) == pytest.approx(1 / (1 + math.exp(-4)))
    assert a["top_k_mean_sigmoid_k2"](z) == pytest.approx((1 / (1 + math.exp(-4)) + 0.5) / 2)
    assert a["sigmoid_mean_logit"]([2.0, 2.0]) == pytest.approx(a["mean_sigmoid"]([2.0, 2.0]))


def test_production_aggregations_reproduce_the_reported_scores():
    e = face([0.2, 0.4, 0.9])
    assert cb.aggregated_score(e, FACE, "mean") == e["score"]
    e = lip([0.3, -1.2, 2.0])
    assert cb.aggregated_score(e, LIP, "sigmoid_mean_logit") == pytest.approx(e["score"], abs=1e-12)


@pytest.mark.parametrize("status", ["ABSTAINED", "FAILED", "TIMEOUT", "NOT_ATTEMPTED"])
def test_non_success_never_yields_a_score(status):
    assert cb.aggregated_score({"status": status, "score": None}, FACE, "max") is None
    assert cb.aggregated_score(None, LIP, "max_sigmoid") is None


def test_truncated_or_missing_evidence_is_refused():
    e = face([0.5, 0.6])
    e["evidence"]["frames_scored"] = 70
    with pytest.raises(cb.Refusal):
        cb.aggregated_score(e, FACE, "mean")
    with pytest.raises(cb.Refusal):
        cb.aggregated_score({"status": "SUCCESS", "score": 0.5, "evidence": {}}, FACE, "mean")


# --- calibration ------------------------------------------------------------------------------

def test_platt_is_monotone_increasing_and_converges():
    s = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    y = [0, 0, 1, 0, 1, 0, 1, 1]
    p = cb.fit_platt(s, y)
    assert p["converged"] and p["A"] < 0
    preds = [cb.predict_platt(p, v) for v in np.linspace(0, 1, 50)]
    assert all(b > a for a, b in zip(preds, preds[1:]))


def test_platt_survives_perfect_separation():
    p = cb.fit_platt([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert math.isfinite(p["A"]) and math.isfinite(p["B"])
    assert p["converged"] and abs(p["A"]) < 100  # smoothed targets keep the slope bounded
    assert 0.5 < cb.predict_platt(p, 0.9) < 1 and 0 < cb.predict_platt(p, 0.1) < 0.5


def test_isotonic_is_monotone_and_pools_violations():
    iso = cb.fit_isotonic([0.1, 0.2, 0.3, 0.4, 0.5], [0, 1, 0, 1, 1])
    values = [b["value"] for b in iso["blocks"]]
    assert all(b > a for a, b in zip(values, values[1:]))
    assert values == [0.0, 0.5, 1.0]  # (0.2, 0.3) pooled to 0.5
    assert sum(b["count"] for b in iso["blocks"]) == 5


def test_isotonic_plateaus_and_ties():
    iso = cb.fit_isotonic([0.3, 0.3, 0.5, 0.6], [0, 1, 1, 0])
    assert iso["blocks"] == [{"lower": 0.3, "upper": 0.6, "value": 0.5, "count": 4}]
    iso = cb.fit_isotonic([0.2, 0.4, 0.6], [0, 1, 1])  # equal adjacent means merge
    assert [b["value"] for b in iso["blocks"]] == [0.0, 1.0]


def test_isotonic_step_prediction_rule():
    iso = cb.fit_isotonic([0.1, 0.2, 0.7, 0.8], [0, 0, 1, 1])
    assert cb.predict_isotonic(iso, 0.0) == 0.0          # below the first block
    assert cb.predict_isotonic(iso, 0.5) == 0.0          # in the gap: the left block
    assert cb.predict_isotonic(iso, 0.7) == 1.0          # right-continuous at a lower bound
    assert cb.predict_isotonic(iso, 5.0) == 1.0


@pytest.mark.parametrize("method", ["PLATT", "ISOTONIC"])
def test_equivalent_raw_threshold_matches_the_calibrated_decision(method):
    rng = np.random.default_rng(3)
    s = rng.uniform(0, 1, 60)
    y = (s + rng.normal(0, 0.25, 60) > 0.55).astype(int)
    params = cb.fit_platt(s, y) if method == "PLATT" else cb.fit_isotonic(s, y)
    cut = cb.equivalent_raw_threshold(method, params, 0.5)
    for v in np.linspace(0, 1, 401):
        assert (cb.calibrate(method, params, v) >= 0.5) == (v >= cut - 1e-12)


def test_brier_and_ece_on_known_values():
    assert cb.brier([0.0, 1.0, 0.5], [0, 1, 1]) == pytest.approx(0.25 / 3)
    assert cb.ece([0.05, 0.05, 0.95, 0.95], [0, 0, 1, 1]) == pytest.approx(0.05)
    assert cb.ece([1.0], [1]) == 0.0  # p = 1 falls in the last bin
    assert cb.brier([], []) is None and cb.ece([], []) is None


# --- coverage accounting and CIs --------------------------------------------------------------

def test_clopper_pearson_small_sample():
    lo, hi = cb.clopper_pearson(0, 31)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 31))
    assert round(100 * hi, 1) == 11.2
    lo, hi = cb.clopper_pearson(31, 31)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 31))
    lo, hi = cb.clopper_pearson(1, 31)
    assert 0 < lo < 1 / 31 < hi
    assert cb.clopper_pearson(0, 0) is None


def test_coverage_accounting_with_abstentions():
    F, N, I = cb.FLAG, cb.NO_SIGNAL, cb.INCONCLUSIVE
    m = cb.coverage_metrics([(0, N, .1), (0, F, .9), (0, I, None), (0, I, None),
                             (1, F, .8), (1, N, .3), (1, I, None), (1, I, None), (1, F, .7)])
    assert (m["total_real"], m["decided_real"], m["inconclusive_real"]) == (4, 2, 2)
    assert m["real_coverage"] == 0.5 and m["observed_fp_count"] == 1
    assert m["empirical_fpr_on_decided"] == 0.5
    assert (m["total_ai"], m["decided_ai"], m["inconclusive_ai"], m["tp"]) == (5, 3, 2, 2)
    assert m["ai_coverage"] == 0.6
    assert m["decided_ai_tpr"] == pytest.approx(2 / 3)
    assert m["end_to_end_ai_recall"] == pytest.approx(2 / 5)
    assert m["probability_population"] == 5


def test_coverage_accounting_with_nothing_decided():
    m = cb.coverage_metrics([(0, cb.INCONCLUSIVE, None), (1, cb.INCONCLUSIVE, None)])
    assert m["observed_fp_count"] == 0 and m["empirical_fpr_on_decided"] is None
    assert m["decided_ai_tpr"] is None and m["end_to_end_ai_recall"] == 0.0
    assert m["fpr_exact_binomial_95_ci"] is None


# --- status-only runtime decisions ------------------------------------------------------------

def _c4(registry):
    by_id = {c["candidate_id"]: c for c in registry["candidates"]}
    return by_id["C4_B7_MEAN_LIP_OR"], by_id


def test_c4_status_logic(registry):
    c4, by_id = _c4(registry)
    tb = by_id["C1_B7_MEAN_RAW_TAU1"]["exact_threshold"]
    tl = by_id["C3_LIP_SIGMEAN_RAW_TAU1"]["exact_threshold"]
    hi_f, lo_f = face([min(tb + 0.01, 1.0)]), face([tb - 0.2])
    z_hi = math.log(tl / (1 - tl)) + 0.5 if tl < 1 else 50.0
    hi_l, lo_l = lip([z_hi]), lip([-20.0])
    no = {"status": "ABSTAINED", "score": None}
    assert cb.decide(c4, {FACE: lo_f, LIP: hi_l}, by_id)[0] == cb.FLAG
    assert cb.decide(c4, {FACE: lo_f, LIP: lo_l}, by_id)[0] == cb.NO_SIGNAL
    assert cb.decide(c4, {FACE: hi_f, LIP: no}, by_id)[0] == cb.FLAG
    assert cb.decide(c4, {FACE: lo_f, LIP: no}, by_id)[0] == cb.NO_SIGNAL
    assert cb.decide(c4, {FACE: no, LIP: lo_l}, by_id)[0] == cb.NO_SIGNAL
    failed = {"status": "FAILED", "score": None}
    assert cb.decide(c4, {FACE: no, LIP: failed}, by_id) == (cb.INCONCLUSIVE, None)
    assert cb.decide(c4, {}, by_id) == (cb.INCONCLUSIVE, None)


def test_abstention_is_never_a_negative_clearance(registry):
    by_id = {c["candidate_id"]: c for c in registry["candidates"]}
    for c in registry["candidates"]:
        for status in ("ABSTAINED", "FAILED", "TIMEOUT", "NOT_ATTEMPTED"):
            dets = {FACE: {"status": status, "score": None}, LIP: {"status": status, "score": None}}
            assert cb.decide(c, dets, by_id) == (cb.INCONCLUSIVE, None)


def test_decisions_never_read_annotations(registry):
    base = synthetic_dev()
    stripped = [{"sha256": c["sha256"], "ground_truth": c["ground_truth"],
                 "detectors": c["detectors"]} for c in base]
    lying = [{**c, "face_present": not (i % 2), "speech_talking_head": "YES"}
             for i, c in enumerate(base)]
    a, b = cb.evaluate(registry, stripped), cb.evaluate(registry, lying)
    assert {k: v["per_case"] for k, v in a.items()} == {k: v["per_case"] for k, v in b.items()}


# --- registry, policy and seals ---------------------------------------------------------------

def test_registry_holds_the_fifteen_parameterised_candidates(registry):
    ids = [c["candidate_id"] for c in registry["candidates"]]
    assert ids == ["C1_B7_MEAN_RAW_TAU1", "C1_B7_MEAN_PLATT_05", "C1_B7_MEAN_ISOTONIC_05",
                   "C2_B7_TOP2_RAW_TAU1", "C2_B7_TOP3_RAW_TAU1", "C2_B7_TOP25PCT_RAW_TAU1",
                   "C2_B7_MAX_RAW_TAU1", "C2_B7_P90_RAW_TAU1", "C2_B7_CONSEC2_RAW_TAU1",
                   "C3_LIP_SIGMEAN_RAW_TAU1", "C3_LIP_MEANSIG_RAW_TAU1",
                   "C3_LIP_MAXSIG_RAW_TAU1", "C3_LIP_TOP2_RAW_TAU1",
                   "C4_B7_MEAN_LIP_OR", "C4_B7_TOP3_LIP_OR"]
    assert cb.validate_registry(registry) == []
    for c in registry["candidates"]:
        assert all(f in c for f in cb.REQUIRED_FIELDS)
        assert set(c["detectors"]) <= {FACE, LIP}  # no SVD anywhere
    by_id = {c["candidate_id"]: c for c in registry["candidates"]}
    assert by_id["C1_B7_MEAN_PLATT_05"]["calibration_parameters"]["A"] < 0
    assert by_id["C1_B7_MEAN_ISOTONIC_05"]["calibration_parameters"]["blocks"]
    assert all(by_id[k]["status_note"] == cb.LOW_SUPPORT for k in ids if k.startswith("C3"))
    assert by_id["C4_B7_TOP3_LIP_OR"]["component_candidate_ids"] == [
        "C2_B7_TOP3_RAW_TAU1", "C3_LIP_SIGMEAN_RAW_TAU1"]


def test_registry_validation_catches_defects(registry):
    bad = json.loads(json.dumps(registry))
    del bad["candidates"][0]["score_comparator"]
    bad["candidates"][3]["exact_threshold"] = float("nan")
    bad["candidates"][13]["exact_threshold"]["C1_B7_MEAN_RAW_TAU1"] = 0.123
    bad["candidates"][9].pop("status_note")
    bad["candidates"][4]["detectors"] = ["synthetic_video"]
    problems = " ".join(cb.validate_registry(bad))
    for frag in ("missing ['score_comparator']", "not a finite", "differ from its components",
                 "EXPLORATORY_LOW_SUPPORT", "outside B7"):
        assert frag in problems


def test_seal_detects_any_change(registry):
    assert cb.verify_seal(registry, "registry") == registry["seal"]["sha256"]
    tampered = json.loads(json.dumps(registry))
    tampered["candidates"][0]["exact_threshold"] += 1e-9
    with pytest.raises(cb.Refusal):
        cb.verify_seal(tampered, "registry")


def test_policy_is_the_preregistered_hierarchy():
    p = cb.selection_policy()
    assert [s["criterion"] for s in p["ranking_hierarchy"]] == [
        "observed_val_fp_count", "inconclusive_real", "end_to_end_ai_recall", "decided_ai_tpr",
        "val_brier_score", "simplicity_tie_break"]
    assert p["frozen_before_eval"] is True
    cb.verify_seal(p, "policy")


def test_sealed_specs_cannot_change_after_the_val_boundary(tmp_path):
    out, work, val = tmp_path / "policy.json", tmp_path / "work", tmp_path / "val.json"
    work.mkdir()
    assert not cb.val_evidence_exists(work, val)
    with pytest.raises(cb.Refusal):  # S4: VAL evidence but nothing sealed before it
        (work / "face_manipulation.jsonl").write_text("")
        cb.write_frozen(out, cb.selection_policy(), cb.val_evidence_exists(work, val))
    (work / "face_manipulation.jsonl").unlink()
    cb.write_frozen(out, cb.selection_policy(), cb.val_evidence_exists(work, val))
    val.write_text("{}")
    assert cb.val_evidence_exists(work, val)
    cb.write_frozen(out, cb.selection_policy(), True)  # identical rewrite is allowed
    changed = cb.seal({**cb.selection_policy(), "policy_name": "moved_goalposts"})
    with pytest.raises(cb.Refusal):
        cb.write_frozen(out, changed, True)


def test_score_val_refuses_to_open_val_without_seals(monkeypatch, tmp_path):
    opened = []
    monkeypatch.setattr(cb, "load_partition", lambda *a, **k: opened.append(a) or [])
    args = SimpleNamespace(policy=str(tmp_path / "missing_policy.json"),
                           registry=str(tmp_path / "missing_registry.json"),
                           work=str(tmp_path / "w"), corpus=str(tmp_path), freeze=str(cb.FREEZE),
                           out=str(tmp_path / "val.json"), lip_shards=1, assemble_only=True)
    with pytest.raises(cb.Refusal):
        cb.cmd_score_val(args)
    assert opened == []


def test_registry_is_byte_identical_on_rebuild():
    a = cb.dumps(cb.candidate_registry(cb.calibration(synthetic_dev()), "c" * 64, "d" * 64, {}))
    b = cb.dumps(cb.candidate_registry(cb.calibration(synthetic_dev()), "c" * 64, "d" * 64, {}))
    assert a == b


# --- mechanical selection ---------------------------------------------------------------------

def metrics(fp=0, inc_real=0, tp=0, total_ai=10, decided_ai=10, brier=0.2, ece=0.1):
    return {"metrics": {"observed_fp_count": fp, "inconclusive_real": inc_real,
                        "end_to_end_ai_recall": tp / total_ai,
                        "decided_ai_tpr": tp / decided_ai if decided_ai else None,
                        "brier": brier, "ece": ece}}


def select(registry, ev):
    return cb.select(cb.selection_policy(), registry, ev)


def test_selection_fp_then_coverage_beats_recall(registry):
    ids = [c["candidate_id"] for c in registry["candidates"]]
    ev = {k: metrics(fp=1, tp=9) for k in ids}
    ev["C2_B7_MAX_RAW_TAU1"] = metrics(fp=0, inc_real=20, tp=8)    # tiny decided subset
    ev["C2_B7_P90_RAW_TAU1"] = metrics(fp=0, inc_real=5, tp=1)
    winner, trace, ranking = select(registry, ev)
    assert winner == "C2_B7_P90_RAW_TAU1"
    assert trace[0]["kept"] == ["C2_B7_MAX_RAW_TAU1", "C2_B7_P90_RAW_TAU1"]
    assert trace[1]["kept"] == ["C2_B7_P90_RAW_TAU1"]
    assert ranking[:2] == ["C2_B7_P90_RAW_TAU1", "C2_B7_MAX_RAW_TAU1"]


def test_selection_recall_tpr_brier_then_simplicity(registry):
    ids = [c["candidate_id"] for c in registry["candidates"]]
    ev = {k: metrics(tp=2) for k in ids}
    ev["C3_LIP_TOP2_RAW_TAU1"] = metrics(tp=3, decided_ai=5)
    ev["C4_B7_TOP3_LIP_OR"] = metrics(tp=3, decided_ai=4, brier=None, ece=None)
    assert select(registry, ev)[0] == "C4_B7_TOP3_LIP_OR"           # step 4: higher TPR
    ev["C4_B7_TOP3_LIP_OR"] = metrics(tp=3, decided_ai=5, brier=None, ece=None)
    assert select(registry, ev)[0] == "C3_LIP_TOP2_RAW_TAU1"        # step 5: None ranks last
    ev = {k: metrics(tp=2) for k in ids}
    winner, trace, _ = select(registry, ev)
    assert winner == "C1_B7_MEAN_RAW_TAU1" and trace[-1]["criterion"] == "simplicity_tie_break"
    ev = {k: metrics(tp=2) for k in ids if not k.startswith("C1_B7_MEAN_RAW")}
    assert select(registry, ev)[0] == "C1_B7_MEAN_PLATT_05"          # IDENTITY > PLATT > ISO


def test_selection_is_deterministic(registry):
    ids = [c["candidate_id"] for c in registry["candidates"]]
    rng = np.random.default_rng(11)
    ev = {k: metrics(fp=int(rng.integers(0, 2)), inc_real=int(rng.integers(0, 3)),
                     tp=int(rng.integers(0, 5))) for k in ids}
    first = select(registry, ev)
    shuffled = dict(sorted(ev.items(), reverse=True))
    assert select(registry, shuffled) == first

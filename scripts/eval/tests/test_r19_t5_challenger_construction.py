"""R19-T5: digest and DEV-only guards, exact evaluate_v5 reference parity, preregistration order,
blind-to-AI quality floors, Option A missing-signal semantics, gates G_DEV_1-5, coverage-aware
accounting, lineage, top-3 family-diverse selection and original-first sealing."""

import copy
import json

import numpy as np
import pytest

from eval import r19_t2_integrate as t2
from eval import r19_t5_challenger_construction as m

FAKE_HOME, FAKE_REPO = "/home/tester", "/home/tester/src/deepguard"


@pytest.fixture(scope="module")
def cases():
    return m.load_cases()


@pytest.fixture(scope="module")
def engine():
    re_mod = m.load_engine()
    m.check_engine(re_mod)
    return re_mod


def case(sha="a" * 64, truth=m.REAL, units=(0.0,) * 8, cohort=m.R18_DEV, domain=m.R18_DEV,
         cluster="c1", b7=None, lip=None, parent=None):
    return {"sha256": sha, "split": m.DEV, "cohort": cohort, "domain": domain, "truth": truth,
            "is_derivative": parent is not None, "parent_sha256": parent,
            "lineage_root_sha256": parent or sha, "source_cluster_id": cluster,
            "partition_unit_id": cluster, "clip": {"status": m.SUCCESS, "units": list(units),
                                                   "score": float(np.mean(units))},
            "svd": {"status": m.NOT_SCORED}, "b7": b7 or {"status": m.NOT_SCORED},
            "lip": lip or {"status": m.NOT_SCORED}}


# --- Step 0: digests and the DEV-only guard -----------------------------------------------------------

def test_all_ten_upstream_digests_verify():
    out = m.verify_upstream()
    assert len(out) == 10 == len(m.UPSTREAM)
    assert out[m.RISK_ENGINE]["file_sha256"].startswith("ec37f878")


@pytest.mark.parametrize("i", range(10))
def test_any_digest_mismatch_fails_closed(i):
    table = list(m.UPSTREAM)
    p, k, _, pub = table[i]
    table[i] = (p, k, "0" * 64, pub)
    with pytest.raises(m.Refusal):
        m.verify_upstream(table=table)


@pytest.mark.parametrize("split", ["VAL", "TEST", "LOCKED_TEST", None])
def test_non_dev_records_are_refused(split):
    with pytest.raises(m.Refusal):
        m.require_dev([{"sha256": "a" * 64, "split": m.DEV}, {"sha256": "b" * 64, "split": split}])


def test_loaded_cases_are_exactly_the_dev_partition(cases):
    assert len(cases) == 894 and {c["split"] for c in cases} == {m.DEV}
    sizes = {k: (sum(c["truth"] == m.AI for c in v), sum(c["truth"] == m.REAL for c in v))
             for k, v in m.views(cases).items()}
    assert sizes == m.EXPECTED_SIZES
    r18 = [c for c in cases if c["cohort"] == m.R18_DEV]
    assert len({c["source_cluster_id"] for c in r18}) == 114
    fp = [(c["face_present"], c["truth"]) for c in r18]
    assert (fp.count((True, m.AI)), fp.count((True, m.REAL))) == (16, 56)
    assert (fp.count((False, m.AI)), fp.count((False, m.REAL))) == (56, 27)


def test_quality_container_is_isolated_and_never_mounts_sealed_media():
    cmd = m.quality_command(0, 6, "t")
    assert ("--network", "none") in set(zip(cmd, cmd[1:]))
    mounts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-v"]
    assert mounts and all(v.endswith(":ro") for v in mounts)
    assert not any("sealed-media" in a for a in cmd)


# --- Rev 2 Correction 1: exact evaluate_v5 references ---------------------------------------------------

def _ref_census(cases, engine, ref):
    rows = [(c, m.decide_reference(engine, ref, c)) for c in cases if c["cohort"] == m.R18_DEV]
    return m.view_metrics([(c, o) for c, (o, _) in rows]), rows


def test_observed_reference_matches_evaluate_v5(cases, engine):
    mm, rows = _ref_census(cases, engine, m.REF_OBS)
    assert (mm["decided_real"], mm["total_real"] - mm["decided_real"], mm["observed_fp"]) == (2, 81, 0)
    assert (mm["decided_ai"], mm["total_ai"] - mm["decided_ai"], mm["observed_tp"]) == (2, 70, 2)
    assert mm["unconditional_end_to_end_ai_recall"] == 2 / 72
    assert {r for c, (o, r) in rows if c["truth"] == m.REAL and o in m.DECIDED} == {"R9-200"}
    assert {r for c, (o, r) in rows if c["truth"] == m.AI and o in m.DECIDED} == {"R9-101"}
    assert {r for _, (o, r) in rows if o not in m.DECIDED} == {"R9-300", "R9-301"}


def test_counterfactual_reference_is_inconclusive_everywhere(cases, engine):
    mm, rows = _ref_census(cases, engine, m.REF_CF)
    assert all(o == m.ABSTAIN_U for _, (o, _) in rows) and len(rows) == 155
    assert mm["decided_real"] == 0 and mm["conditional_fpr_on_decided_real"] is None
    assert mm["fpr_status"] == m.NOT_EVALUABLE and mm["tpr_status"] == m.NOT_EVALUABLE
    assert mm["observed_tp"] == 0 and mm["unconditional_end_to_end_ai_recall"] == 0.0


def test_reference_parity_census_is_checked(cases, engine):
    dec = {r: {c["sha256"]: m.decide_reference(engine, r, c) for c in cases}
           for r in m.REFERENCES}
    assert m.check_reference_parity(cases, dec)
    sha = next(c["sha256"] for c in cases if dec[m.REF_OBS][c["sha256"]][1] == "R9-200")
    dec[m.REF_OBS][sha] = (m.ABSTAIN_U, "R9-300")
    with pytest.raises(m.Refusal):
        m.check_reference_parity(cases, dec)


def test_references_on_r19_cohorts_have_no_specialist_readings(cases, engine):
    for c in cases:
        if c["cohort"] != m.R18_DEV:
            assert m.decide_reference(engine, m.REF_OBS, c) == (m.ABSTAIN_U, "R9-301")


# --- Fix 5: preregistration before evaluation ------------------------------------------------------------

def test_repository_spec_is_sealed_and_matches_the_code():
    assert m.verify_spec() == json.loads(m.SPEC.read_text())["spec_sha256"]
    spec = json.loads(m.SPEC.read_text())
    assert [c["id"] for c in spec["candidates"]] == [c["id"] for c in m.CANDIDATES]
    assert len(spec["candidates"]) == 12 and spec["label"] == m.EXPL


def test_evaluation_refuses_without_a_sealed_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "SPEC", tmp_path / "missing.json")
    with pytest.raises(m.Refusal, match="not sealed"):
        m.evaluate(work=tmp_path, seals=tmp_path / "s", out_dir=tmp_path)
    with pytest.raises(m.Refusal, match="not sealed"):
        m.measure_quality(work=tmp_path, launch_fn=None, image_check=None)


def test_a_modified_spec_is_refused_and_never_overwritten(tmp_path, monkeypatch):
    p = tmp_path / "spec.json"
    monkeypatch.setattr(m, "SPEC", p)
    m.freeze_spec()
    spec = json.loads(p.read_text())
    spec["gates"]["G_DEV_5"] = "relaxed"
    spec["spec_sha256"] = t2.canonical_sha256(spec, key="spec_sha256")
    p.write_text(json.dumps(spec))
    with pytest.raises(m.Refusal):
        m.verify_spec()
    with pytest.raises(m.Refusal):
        m.freeze_spec()


# --- pooling and blind-to-AI quality floors -------------------------------------------------------------

def test_pooling_operators():
    u = [0.0, 7.0, 1.0, 6.0, 2.0, 5.0, 3.0, 4.0]
    assert m.pool(m.POOL_MEAN, u) == 3.5
    assert m.pool(m.POOL_TRIM1, u) == 3.0
    assert m.pool(m.POOL_ORD6, u) == 5.0
    assert m.pool(m.POOL_MED, u) == 3.5
    with pytest.raises(m.Refusal):
        m.pool(m.POOL_MEAN, u[:7])


def _quality(cases, sharp=100.0, bpp=0.1):
    return {c["sha256"]: {"sharpness_lap_var": sharp + i, "bpp": bpp + i / 1e4, "error": None}
            for i, c in enumerate(cases)}


def test_quality_floors_are_blind_to_ai(cases):
    q = _quality(cases)
    floors = m.quality_floors(cases, q)
    q2 = copy.deepcopy(q)
    for c in cases:
        if c["truth"] == m.AI or c["cohort"] != m.R18_DEV:
            q2[c["sha256"]] = {"sharpness_lap_var": -1e9, "bpp": None, "error": "x"}
    assert m.quality_floors(cases, q2) == floors
    real = [c["sha256"] for c in cases if c["cohort"] == m.R18_DEV and c["truth"] == m.REAL]
    want = float(np.percentile([q[s]["sharpness_lap_var"] for s in real], 5, method="linear"))
    assert floors[m.QG_BLUR] == {"q_sharp": want, "q_bpp": 0.0}
    q2[real[0]]["sharpness_lap_var"] = 1e9  # the REAL minimum moves to the top: P5 shifts
    assert m.quality_floors(cases, q2) != floors
    assert floors["derivation"]["ai_measurements_read"] == 0


def test_unmeasurable_media_fails_every_gate():
    f = {m.QG_BLUR: {"q_sharp": 1.0, "q_bpp": 0.0}, m.QG_JOINT: {"q_sharp": 1.0, "q_bpp": 0.1}}
    assert m.quality_pass(None, None, f)
    assert not m.quality_pass(m.QG_BLUR, {"sharpness_lap_var": None, "bpp": 1.0}, f)
    assert not m.quality_pass(m.QG_JOINT, {"sharpness_lap_var": 5.0, "bpp": None}, f)
    assert m.quality_pass(m.QG_BLUR, {"sharpness_lap_var": 5.0, "bpp": None}, f)
    assert not m.quality_pass(m.QG_JOINT, {"sharpness_lap_var": 5.0, "bpp": 0.05}, f)


def test_zero_fp_threshold_is_the_next_float_above_the_max():
    assert m.zero_fp_tau([0.1, 0.7775131724774837]) == 0.7775131724774839
    with pytest.raises(m.Refusal):
        m.zero_fp_tau([])


def test_thresholds_follow_the_preregistered_rules(cases):
    q = _quality(cases)
    floors = m.quality_floors(cases, q)
    params, spec_tau, hinge = m.derive_thresholds(cases, q, floors)
    assert params["C_R19_01_CLIPDET_MEAN_R18_0FP"]["tau_clip"] == 0.7775131724774839
    assert spec_tau == {"B7": 0.8487463196118674, "LIP": 0.6395109295845033}
    assert hinge["b7_p90"] == m.B7_P90_REAL_PLAN
    assert all(p["label"] == m.EXPL for p in params.values())
    # every derivation population has 0 FP by construction (in-sample, exploratory)
    for c in m.CANDIDATES:
        pop = m.tau_population(cases, c["tau_rule"])
        assert all(r["truth"] == m.REAL for r in pop)


# --- D_T5_4 Option A: missing specialists ----------------------------------------------------------------

def test_r19_t4_cohorts_carry_unavailable_not_scored_specialists(cases):
    for c in cases:
        if c["cohort"] != m.R18_DEV:
            assert c["b7"] == c["lip"] == c["svd"] == {"status": m.NOT_SCORED}


def _params():
    return {"tau_clip": 1.0, "tau_b7": 0.8, "tau_lip": 0.6,
            "hinge": {"z_mean": 0.0, "z_std": 1.0, "b7_p90": 0.5, "b7_sigma": 0.1, "weight": 0.5}}


FLOORS = {m.QG_BLUR: {"q_sharp": 10.0, "q_bpp": 0.0}, m.QG_JOINT: {"q_sharp": 10.0, "q_bpp": 0.1}}


def test_missing_specialist_never_clears_a_low_quality_clip():
    c11 = m.CAND_BY_ID["C_R19_11_OR_CLIPDET_TRIM1_QJOINT_B7_LIP_0FP"]
    c = case()
    blurry = {c["sha256"]: {"sharpness_lap_var": 1.0, "bpp": 1.0}}
    assert m.decide(c11, c, _params(), blurry, FLOORS) == (m.ABSTAIN_Q,
                                                           "ABSTAIN_LOW_QUALITY_BLUR_OR_BPP")
    quiet = case(b7={"status": m.SUCCESS, "score": 0.1}, lip={"status": m.SUCCESS, "score": 0.1})
    assert m.decide(c11, quiet, _params(), {quiet["sha256"]: blurry[c["sha256"]]},
                    FLOORS)[0] == m.ABSTAIN_Q
    hit = case(b7={"status": m.SUCCESS, "score": 0.9})
    assert m.decide(c11, hit, _params(), {hit["sha256"]: blurry[c["sha256"]]},
                    FLOORS) == (m.DETECTED, "B7")


def test_or_rule_never_averages_and_needs_no_specialist():
    c10 = m.CAND_BY_ID["C_R19_10_OR_CLIPDET_TRIM1_B7_MEAN_R18_0FP"]
    assert m.decide(c10, case(), _params(), {}, FLOORS) == (m.NEGATIVE, "BELOW_ALL_THRESHOLDS")
    both = case(units=(2.0,) * 8, b7={"status": m.SUCCESS, "score": 0.95})
    assert m.decide(c10, both, _params(), {}, FLOORS) == (m.DETECTED, f"{m.CLIPDET}+B7")
    abstained = case(b7={"status": "ABSTAINED", "score": None})
    assert m.decide(c10, abstained, _params(), {}, FLOORS)[0] == m.NEGATIVE


def test_hinge_boost_is_non_negative_and_zero_when_unscored():
    h = _params()["hinge"]
    base = case(units=(0.3,) * 8)
    assert m.hinge_score(base, h) == pytest.approx(0.3)
    low = case(units=(0.3,) * 8, b7={"status": m.SUCCESS, "score": 0.1})
    assert m.hinge_score(low, h) == m.hinge_score(base, h)
    high = case(units=(0.3,) * 8, b7={"status": m.SUCCESS, "score": 0.7})
    assert m.hinge_score(high, h) == pytest.approx(0.3 + 0.5 * 2.0)


def test_clipdet_failure_is_detector_unavailable():
    c = case()
    c["clip"]["status"] = "FAILED"
    assert m.decide(m.CANDIDATES[0], c, _params(), {}, FLOORS)[0] == m.ABSTAIN_U


# --- coverage-aware accounting ---------------------------------------------------------------------------

def test_view_metrics_accounting():
    rows = ([(case(f"r{i}", m.REAL, cluster=f"r{i}"), m.NEGATIVE) for i in range(7)] +
            [(case("rf", m.REAL), m.DETECTED), (case("rq", m.REAL), m.ABSTAIN_Q),
             (case("ru", m.REAL), m.ABSTAIN_U)] +
            [(case(f"a{i}", m.AI, cluster=f"a{i % 3}"), o) for i, o in enumerate(
                [m.DETECTED] * 4 + [m.NEGATIVE] * 2 + [m.ABSTAIN_Q] * 3 + [m.ABSTAIN_U])])
    x = m.view_metrics(rows)
    assert x["decided_real"] + x["abstained_real_low_quality"] + \
        x["abstained_real_detector_unavailable"] == x["total_real"] == 10
    assert x["decided_ai"] + x["abstained_ai_low_quality"] + \
        x["abstained_ai_detector_unavailable"] == x["total_ai"] == 10
    assert x["observed_fp"] == 1 and x["conditional_fpr_on_decided_real"] == 1 / 8
    assert x["unconditional_fp_rate"] == 1 / 10
    assert x["observed_tp"] == 4 and x["conditional_tpr_on_decided_ai"] == 4 / 6
    assert x["unconditional_end_to_end_ai_recall"] == 4 / 10
    assert x["fpr_cp95"] == m.r18t5.clopper_pearson(1, 8)
    assert x["unconditional_recall_cp95"] == m.r18t5.clopper_pearson(4, 10)
    assert x["label"] == m.EXPL
    assert x["unconditional_recall_cluster_bootstrap95"]["valid_replicates"] == m.N_BOOTSTRAP


def test_zero_decided_is_not_evaluable():
    x = m.view_metrics([(case("r", m.REAL), m.ABSTAIN_U), (case("a", m.AI), m.ABSTAIN_Q)])
    assert x["conditional_fpr_on_decided_real"] is None and x["fpr_status"] == m.NOT_EVALUABLE
    assert x["fpr_cp95"] is None and x["tpr_status"] == m.NOT_EVALUABLE
    assert x["unconditional_end_to_end_ai_recall"] == 0.0


def test_bootstrap_resamples_whole_clusters():
    # one cluster all detected, one all missed: every replicate draws whole clusters, so
    # unconditional recall can only be 0, 1/3 (1 of 3 rows), 2/3 or 1 with these sizes.
    rows = [(case(f"a{i}", m.AI, cluster="A"), m.DETECTED) for i in range(1)] + \
           [(case(f"b{i}", m.AI, cluster="B"), m.NEGATIVE) for i in range(2)]
    unc, _ = m.ai_bootstrap(rows)
    lo, hi = unc["ci"]
    assert lo == 0.0 and hi == 1.0


# --- lineage ---------------------------------------------------------------------------------------------

def test_derivatives_keep_their_parent_lineage(cases):
    by = {c["sha256"]: c for c in cases}
    der = [c for c in cases if c["is_derivative"]]
    assert len(der) == 696
    for c in der:
        p = by[c["parent_sha256"]]
        assert c["lineage_root_sha256"] == p["sha256"] and p["cohort"] == m.R18_DEV
        assert (c["source_cluster_id"], c["partition_unit_id"]) == (
            p["source_cluster_id"], p["partition_unit_id"])
    ext = [c for c in cases if c["cohort"] == m.EXT]
    assert all(c["lineage_root_sha256"] == c["sha256"] for c in ext)
    assert len({c["source_cluster_id"] for c in ext}) == 3


def test_lineage_break_is_refused():
    p = case("p" * 64, cluster="c1")
    d = case("d" * 64, cohort=m.HN, domain=m.HN_LOWLIGHT, cluster="c2", parent=p["sha256"])
    with pytest.raises(m.Refusal):
        m.check_lineage([p, d])
    d["source_cluster_id"] = d["partition_unit_id"] = "c1"
    assert m.check_lineage([p, d])


def test_derivatives_are_never_pooled_into_r18_dev(cases):
    v = m.views(cases)
    assert all(not c["is_derivative"] for c in v[m.R18_DEV])
    assert all(c["cohort"] == m.R18_DEV for c in v[m.EXT] if c["truth"] == m.REAL)


# --- gates -----------------------------------------------------------------------------------------------

def _view(tr=0, dr=0, fp=0, ta=0, da=0, tp=0):
    return {"total_real": tr, "decided_real": dr, "observed_fp": fp, "total_ai": ta,
            "decided_ai": da, "observed_tp": tp,
            "conditional_fpr_on_decided_real": fp / dr if dr else None,
            "unconditional_end_to_end_ai_recall": tp / ta if ta else None,
            "real_decision_coverage": dr / tr if tr else None}


def passing():
    return {m.R18_DEV: _view(83, 83, 0, 72, 72, 30), m.HN_PRIMARY_ROLLUP: _view(251, 251, 0),
            m.HN_CLEAN: _view(126, 126), m.HN_LOWLIGHT: _view(61, 61), m.HN_CRF34: _view(65, 65),
            m.HN_BEAUTY: _view(51, 51), m.EXT: _view(83, 83, 0, 43, 43, 10),
            "M1": _view(59, 59, 0, 56, 56, 20), "M2": _view(59, 59, 0, 55, 55, 20),
            "M3": _view(60, 60, 0, 55, 55, 20)}


def test_a_passing_profile_passes_every_gate():
    assert all(g["pass"] for g in m.gates(passing()).values())


def test_g_dev_1_not_evaluable_and_fp():
    x = passing()
    x[m.R18_DEV] = _view(83, 0, 0, 72, 72, 30)
    g = m.gates(x)["G_DEV_1"]
    assert g == {"pass": False, "status": m.NOT_EVALUABLE, "label": m.EXPL}
    x[m.R18_DEV] = _view(83, 83, 1, 72, 72, 30)
    assert not m.gates(x)["G_DEV_1"]["pass"]


def test_g_dev_2_coverage_boundaries():
    x = passing()
    x[m.R18_DEV] = _view(83, 71, 0, 72, 62, 30)
    x[m.HN_PRIMARY_ROLLUP] = _view(251, 164)
    x[m.HN_CLEAN] = _view(126, 108)
    x[m.EXT] = _view(83, 83, 0, 43, 35, 10)
    assert m.gates(x)["G_DEV_2"]["pass"]
    for view, bad in ((m.R18_DEV, _view(83, 70, 0, 72, 72, 30)),
                      (m.R18_DEV, _view(83, 83, 0, 72, 61, 30)),
                      (m.HN_PRIMARY_ROLLUP, _view(251, 163)), (m.HN_CLEAN, _view(126, 107)),
                      (m.EXT, _view(83, 83, 0, 43, 34, 10))):
        y = dict(x, **{view: bad})
        assert not m.gates(y)["G_DEV_2"]["pass"], view


def test_g_dev_3_count_and_rate_are_independent():
    x = passing()
    x[m.HN_PRIMARY_ROLLUP] = _view(251, 150, 4)  # count <= 4 but rate 0.0267 > 0.020
    g = m.gates(x)["G_DEV_3"]
    assert not g["pass"] and g["checks"]["rollup_fp_le_4"] and not g["checks"]["rollup_fpr_le_0.020"]
    x[m.HN_PRIMARY_ROLLUP] = _view(251, 250, 5)  # rate 0.020 but count 5 > 4
    g = m.gates(x)["G_DEV_3"]
    assert not g["pass"] and g["checks"]["rollup_fpr_le_0.020"] and not g["checks"]["rollup_fp_le_4"]
    x[m.HN_PRIMARY_ROLLUP] = _view(251, 200, 4)  # 4 / 200 == 0.020 exactly: passes
    assert m.gates(x)["G_DEV_3"]["pass"]


@pytest.mark.parametrize("view", [m.HN_PRIMARY_ROLLUP, m.HN_LOWLIGHT, m.HN_CRF34, m.HN_BEAUTY])
def test_g_dev_3_not_evaluable_fails(view):
    x = passing()
    x[view] = _view(x[view]["total_real"], 0, 0)
    g = m.gates(x)["G_DEV_3"]
    assert g["status"] == m.NOT_EVALUABLE and not g["pass"] and view in g["not_evaluable"]


@pytest.mark.parametrize("view", [m.HN_LOWLIGHT, m.HN_CRF34, m.HN_BEAUTY])
def test_g_dev_3_requires_zero_fp_on_named_domains(view):
    x = passing()
    x[view] = _view(x[view]["total_real"], x[view]["total_real"], 1)
    assert not m.gates(x)["G_DEV_3"]["pass"]


def test_g_dev_4_format_invariance():
    x = passing()
    x["M2"] = _view(59, 59, 1, 55, 55, 17)  # 1 FP of 59 is allowed; 17/55 >= 0.30
    assert m.gates(x)["G_DEV_4"]["pass"]
    x["M2"] = _view(59, 58, 1, 55, 55, 17)  # 1/58 > 1/59
    assert not m.gates(x)["G_DEV_4"]["pass"]
    x["M2"] = _view(59, 59, 0, 55, 55, 16)  # 16/55 < 0.30
    assert not m.gates(x)["G_DEV_4"]["pass"]
    x["M2"] = _view(59, 0, 0, 55, 55, 30)
    g = m.gates(x)["G_DEV_4"]
    assert not g["pass"] and g["status"] == m.NOT_EVALUABLE


@pytest.mark.parametrize("r18_tp,ext_tp,ok", [(18, 3, True), (17, 43, False), (72, 2, False)])
def test_g_dev_5_exact_minimums(r18_tp, ext_tp, ok):
    x = passing()
    x[m.R18_DEV] = _view(83, 83, 0, 72, 72, r18_tp)
    x[m.EXT] = _view(83, 83, 0, 43, 43, ext_tp)
    assert m.gates(x)["G_DEV_5"]["pass"] is ok


# --- ranking and the top-3 family-diverse cap --------------------------------------------------------------

def _metrics_for(recalls):
    out = {}
    for cid, r in recalls.items():
        x = passing()
        x[m.R18_DEV] = _view(83, 83, 0, 72, 72, r)
        out[cid] = x
    return out


def _all_pass(ids, fail=()):
    return {cid: {"G": {"pass": cid not in fail}} for cid in ids}


def test_top3_prefers_family_diversity_then_rank():
    ids = [c["id"] for c in m.CANDIDATES]
    recalls = {cid: 20 + i for i, cid in enumerate(ids)}  # higher number ranks higher
    s = m.select(_all_pass(ids), _metrics_for(recalls))
    fams = [m.CAND_BY_ID[c]["family"] for c in s["forwarded_challengers"]]
    assert len(s["forwarded_challengers"]) == 3 and len(set(fams)) == 3
    assert s["forwarded_challengers"][0] == ids[-1]  # family E, best recall
    assert s["verdict"] == "FORWARDED"


def test_fill_by_rank_when_fewer_than_three_families():
    ids = [c["id"] for c in m.CANDIDATES]
    b = [c["id"] for c in m.CANDIDATES if c["family"] == "B"]
    s = m.select(_all_pass(ids, fail=set(ids) - set(b)),
                 _metrics_for({cid: 20 + i for i, cid in enumerate(ids)}))
    assert len(s["forwarded_challengers"]) == 3
    assert {m.CAND_BY_ID[c]["family"] for c in s["forwarded_challengers"]} == {"B"}


def test_no_qualifier_is_no_viable_challenger():
    ids = [c["id"] for c in m.CANDIDATES]
    s = m.select(_all_pass(ids, fail=set(ids)), _metrics_for({cid: 20 for cid in ids}))
    assert s["forwarded_challengers"] == [] and s["verdict"] == "NO_VIABLE_CHALLENGER"


def test_ties_break_by_family_then_number():
    ids = [c["id"] for c in m.CANDIDATES]
    s = m.select(_all_pass(ids), _metrics_for({cid: 20 for cid in ids}))
    assert [r["id"] for r in s["ranking"]] == ids


# --- end to end on the sealed DEV data with synthetic quality (no media, no container) ----------------------

def test_evaluate_end_to_end_seals_then_publishes(cases, tmp_path, monkeypatch):
    monkeypatch.setattr(m, "check_disk", lambda: 999.0)  # host disk gate, not under test here
    q = _quality(cases)
    (tmp_path / "quality.json").write_text(json.dumps(
        {"image": "img", "image_id": "id", "runs": [], "quality": q}))
    reg, met, checks = m.evaluate(work=tmp_path, seals=tmp_path / "seals", out_dir=tmp_path)
    assert reg["spec_sha256"] == m.verify_spec() == met["spec_sha256"]
    assert len(reg["candidates"]) == 12 and len(reg["selection"]["forwarded_challengers"]) <= 3
    assert set(met["metrics"]) == set(m.REFERENCES) | set(m.CAND_BY_ID)
    for name in (m.REGISTRY_NAME, m.METRICS_NAME):
        assert checks[name]["lossless"] and checks[name]["residual_sensitive"] == 0
        text = (tmp_path / name).read_text()
        assert "/Users/" not in text and not m.t3c.EMAIL.search(text)
        assert oct((tmp_path / "seals" / name).stat().st_mode)[-3:] == "600"
    assert oct((tmp_path / "seals").stat().st_mode)[-3:] == "700"
    sums = m.t3c.read_sums(tmp_path / "seals")
    assert set(sums) == {m.REGISTRY_NAME, m.METRICS_NAME}
    for c in reg["candidates"]:
        assert c["ELIGIBLE_FOR_R19_T6_VAL_GATE"] == (c["id"] in
                                                    reg["selection"]["forwarded_challengers"])
    for row in met["case_outcomes"]:
        for o, _ in row["outcomes"].values():
            assert o in (m.DETECTED, m.NEGATIVE, m.ABSTAIN_Q, m.ABSTAIN_U)


# --- original-first sealing and redaction ----------------------------------------------------------------

def test_publish_seals_the_original_first_then_redacts(tmp_path):
    payload = {"schema": "x", "note": f"{FAKE_REPO}/a and {FAKE_HOME}/b at 192.168.1.4"}
    payload["registry_sha256"] = t2.canonical_sha256(payload, key="registry_sha256")
    out = tmp_path / "pub.json"
    check = m.publish(m.REGISTRY_NAME, payload, tmp_path / "seals", out, FAKE_HOME, FAKE_REPO)
    _, orig = m.load_sealed(m.REGISTRY_NAME, tmp_path / "seals")
    text = out.read_text()
    assert orig == payload and check["lossless"]
    assert FAKE_HOME not in text and "192.168.1.4" not in text


def test_a_tampered_sealed_original_is_refused(tmp_path):
    payload = {"schema": "x"}
    payload["metrics_sha256"] = t2.canonical_sha256(payload, key="metrics_sha256")
    m.publish(m.METRICS_NAME, payload, tmp_path, tmp_path / "pub.json", FAKE_HOME, FAKE_REPO)
    p = tmp_path / m.METRICS_NAME
    p.write_text(p.read_text().replace('"x"', '"y"'))
    with pytest.raises(m.Refusal):
        m.load_sealed(m.METRICS_NAME, tmp_path)

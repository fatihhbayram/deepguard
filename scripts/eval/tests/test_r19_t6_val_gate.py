"""R19-T6: 11 upstream digests, VAL-only guard, seal-before-open ordering, VAL-only staging, CLIPDET
smoke bit-identity, frozen challenger replay, counterfactual reference parity (Fix 2), prior VAL
evidence disclosure (Fix 3), gates G_VAL_1-5 (G_VAL_5 Option B, Fix 1), Holm and CP arithmetic,
single-winner selection, original-first sealing and redaction."""

import copy
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import pytest

from eval import r19_t1_admit as t1
from eval import r19_t2_integrate as t2
from eval import r19_t3_characterize as t3c
from eval import r19_t6_val_gate as m

FAKE_HOME, FAKE_REPO = "/home/tester", "/home/tester/src/deepguard"
STOP = t1.Refusal


@pytest.fixture(scope="module")
def engine():
    re_mod = m.t5.load_engine()
    m.t5.check_engine(re_mod)
    return re_mod


@pytest.fixture(scope="module")
def r18_t5_rows():
    return json.loads((m.REPO / m.R18_T5_SCORES).read_text())["cases"]


@pytest.fixture
def sealed_spec(tmp_path):
    p = tmp_path / "spec.json"
    p.write_text(t1.dumps(m.build_spec()))
    return p


def fake_scores(ai_units, real_units, ext_units=None, clip_status=t2.SUCCESS):
    """A scores payload over the real 73 VAL records with synthetic CLIPDET unit scores."""
    cases = []
    for cohort, recs in ((m.R18_VAL, m.r18_val_records()), (m.EXT, m.ext_val_records())):
        for r in recs:
            u = (ext_units if cohort == m.EXT and ext_units is not None else
                 ai_units if r["ground_truth"] == m.AI else real_units)
            units = [{"ai_positive_score": float(x)} for x in u]
            cases.append(dict({k: r.get(k) for k in m.R18_KEYS}, cohort=cohort, detectors={
                m.CLIPDET: {"status": clip_status, "score": sum(u) / 8, "unit_scores": units}}))
    return {"cases": cases, "scores_sha256": "0" * 64}


def run(scores, rows, engine):
    return m.evaluate_payloads(scores, rows, "spec", {}, engine)


# --- Step 0: digests, registry, VAL-only guard --------------------------------------------------------

def test_all_eleven_upstream_artifacts_verify():
    out = m.verify_upstream()
    assert len(m.UPSTREAM) == 13 and len(out) == 11
    assert set(out[m.R18_FREEZE]) == {"manifest_sha256", "file_sha256"}
    assert set(out[m.T5_SPEC]) == {"spec_sha256", "file_sha256"}
    assert out[m.R18_T5_SCORES]["file_sha256"].startswith("a04f78d3")


@pytest.mark.parametrize("i", range(13))
def test_any_digest_mismatch_fails_closed(i):
    table = list(m.UPSTREAM)
    p, k, _, pub = table[i]
    table[i] = (p, k, "0" * 64, pub)
    with pytest.raises(STOP):
        m.verify_upstream(table=table)


@pytest.mark.parametrize("split", ["DEV", "TEST", "LOCKED_TEST", None])
def test_non_val_records_are_refused(split):
    with pytest.raises(STOP):
        m.require_val([{"sha256": "a" * 64, "split": "VAL"}, {"sha256": "b" * 64, "split": split}])


def test_frozen_challengers_replay_the_registry_bit_for_bit(tmp_path):
    assert m.check_registry()
    reg = json.loads((m.REPO / m.T5_REGISTRY).read_text())
    got = {c["id"]: c["parameters"] for c in reg["candidates"] if c["id"] in m.CHALLENGERS}
    assert json.dumps(got, sort_keys=True) == json.dumps(m.FROZEN_PARAMS, sort_keys=True)
    for c in reg["candidates"]:
        if c["id"] == m.C05:
            c["parameters"]["tau_clip"] = m.PLAN_STATED[m.C05]["tau_clip"]
    (tmp_path / m.T5_REGISTRY).parent.mkdir(parents=True)
    (tmp_path / m.T5_REGISTRY).write_text(json.dumps(reg))
    with pytest.raises(STOP):
        m.check_registry(tmp_path)


def test_val_census_and_allowlist():
    r18, ext = m.r18_val_records(), m.ext_val_records()
    assert len(r18) == 60 and len(ext) == 13
    ai = [r for r in r18 if r["ground_truth"] == m.AI]
    assert {f: sum(r["generator_family"] == f for r in ai) for f in m.GENERATOR_FAMILIES} == \
        m.GENERATOR_FAMILIES
    assert sum(r["face_present"] for r in ai) == 6
    assert sum(r["face_present"] for r in r18 if r["ground_truth"] == m.REAL) == 22
    assert len({r["source_cluster_id"] for r in r18}) == 54
    allow = m.staged_allowlist()
    assert len(allow) == 73
    assert set(allow.values()) == {r["sha256"] for r in r18 + ext}
    assert all(k.startswith((m.R18_DIR + "/", m.EXT_DIR + "/")) for k in allow)


# --- seal-before-open ordering ------------------------------------------------------------------------

def test_repository_gate_spec_is_sealed_and_matches_the_code():
    assert m.verify_spec() == json.loads(m.SPEC.read_text())["gate_spec_sha256"]


def test_spec_carries_fixes_1_to_3():
    s = m.build_spec()
    assert [c["id"] for c in s["challengers"]] == list(m.CHALLENGERS)
    assert all(c["parameters"] == m.FROZEN_PARAMS[c["id"]] for c in s["challengers"])
    assert s["reference"]["id"] == "REF_R9_V5_0_0_VAL_NO_SVD"
    assert "counterfactual" in s["reference"]["comparison_interpretation"]
    assert "COUNTERFACTUAL" in s["reference"]["label"]
    d = s["prior_val_evidence_disclosure"]
    assert d["clipdet_val_scores_status"] == "NEWLY_SCORED_UNSEEN_IN_R19_T6"
    assert d["b7_r18_val_scores_status"] == "PRIOR_R18_T5_VAL_EVIDENCE_REUSED_READ_ONLY"
    assert d["c10_prior_b7_real_fp_known_before_r19_t6"] is True
    assert d["c10_prior_b7_real_fp"]["max_b7_on_r18_val_real"] == 0.9034184888005257
    assert "LIMITED_EXTERNAL_VALIDATION" in s["gates"]["G_VAL_5"]
    assert s["external_validation"]["label"] == m.LIMITED
    assert s["plan_text_discrepancy"][m.C05]["plan_stated_tau_clip"] == 0.8848195140415435


def test_missing_or_modified_spec_is_refused(tmp_path, sealed_spec):
    with pytest.raises(STOP):
        m.verify_spec(tmp_path / "absent.json")
    bad = json.loads(sealed_spec.read_text())
    bad["gates"]["G_VAL_3"] = "relaxed"
    sealed_spec.write_text(json.dumps(bad))
    with pytest.raises(STOP):
        m.verify_spec(sealed_spec)


def test_freeze_refuses_after_val_media_or_scores_exist(tmp_path):
    corpus, seals = tmp_path / "corpus", tmp_path / "seals"
    pub = tmp_path / "scores.json"
    kw = dict(path=tmp_path / "s.json", corpus=corpus, seals=seals, scores_pub=pub)
    assert m.freeze_spec(**kw) == m.build_spec()["gate_spec_sha256"]
    (corpus / m.R18_DIR).mkdir(parents=True)
    (corpus / m.R18_DIR / "x.mp4").write_bytes(b"x")
    with pytest.raises(STOP):
        m.freeze_spec(**kw)
    (corpus / m.R18_DIR / "x.mp4").unlink()
    pub.write_text("{}")
    with pytest.raises(STOP):
        m.freeze_spec(**kw)


def test_freeze_never_overwrites_a_different_spec(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{}")
    with pytest.raises(STOP):
        m.freeze_spec(p, tmp_path / "c", tmp_path / "s", tmp_path / "x.json")
    assert p.read_text() == "{}"


def test_staging_smoke_and_scoring_refuse_without_a_sealed_spec(tmp_path):
    absent = tmp_path / "absent.json"
    with pytest.raises(STOP, match="not sealed"):
        m.stage_val_media(corpus=tmp_path / "c", spec_path=absent)
    with pytest.raises(STOP, match="not sealed"):
        m.smoke_preflight(spec_path=absent)
    with pytest.raises(STOP, match="not sealed"):
        m.score_val(spec_path=absent)


def test_scoring_refuses_without_a_passed_smoke_preflight(tmp_path, sealed_spec, monkeypatch):
    monkeypatch.setattr(m, "check_disk", lambda: 999.0)
    with pytest.raises(STOP, match="SMOKE_PREFLIGHT_MISMATCH"):
        m.score_val(work=tmp_path, preflight={"verdict": "SMOKE_PREFLIGHT_MISMATCH: x"},
                    spec_path=sealed_spec)


# --- VAL-only staging -----------------------------------------------------------------------------------

def _fake_partition(tmp_path, monkeypatch):
    blobs = {"a/val.mp4": b"val-clip", "a/test.mp4": b"locked-test-clip", "e/val.mp4": b"ext-val"}
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    monkeypatch.setattr(m, "r18_val_records", lambda repo=None: [
        {"canonical_path": "a/val.mp4", "sha256": sha["a/val.mp4"], "split": "VAL"}])
    monkeypatch.setattr(m, "ext_val_records", lambda repo=None: [
        {"canonical_path": "e/val.mp4", "sha256": sha["e/val.mp4"], "split": "VAL"}])
    monkeypatch.setattr(m, "staged_allowlist", lambda repo=None: {
        f"{m.R18_DIR}/a/val.mp4": sha["a/val.mp4"], f"{m.EXT_DIR}/e/val.mp4": sha["e/val.mp4"]})
    monkeypatch.setattr(m, "dev_allowlist", lambda repo=None: set())
    tar_path = tmp_path / "backup.tar"
    with tarfile.open(tar_path, "w") as tar:
        for rel in ("a/test.mp4", "a/val.mp4"):
            info = tarfile.TarInfo(t3c.ARCHIVE_CORPUS + rel)
            info.size = len(blobs[rel])
            tar.addfile(info, io.BytesIO(blobs[rel]))
    sealed = tmp_path / "sealed"
    (sealed / "e").mkdir(parents=True)
    (sealed / "e/val.mp4").write_bytes(blobs["e/val.mp4"])
    (sealed / "e/test.mp4").write_bytes(b"ext-test-clip")
    return tar_path, sealed


def test_staging_extracts_and_copies_only_val(tmp_path, sealed_spec, monkeypatch):
    tar_path, sealed = _fake_partition(tmp_path, monkeypatch)
    corpus = tmp_path / "val"
    out = m.stage_val_media(corpus=corpus, tar_path=tar_path, sealed_media=sealed,
                            dev_corpus=tmp_path / "dev", spec_path=sealed_spec)
    assert m.files_under(corpus) == {f"{m.R18_DIR}/a/val.mp4", f"{m.EXT_DIR}/e/val.mp4"}
    assert out["counts"] == {"r18_val_written": 1, "ext_val_written": 1}
    assert out["locked_test_files"] == 0 and out["r19_ext_ai_test_files"] == 0


def test_staging_refuses_a_foreign_file_and_a_pin_mismatch(tmp_path, sealed_spec, monkeypatch):
    tar_path, sealed = _fake_partition(tmp_path, monkeypatch)
    corpus = tmp_path / "val"
    (corpus / m.R18_DIR / "a").mkdir(parents=True)
    (corpus / m.R18_DIR / "a/test.mp4").write_bytes(b"locked-test-clip")
    with pytest.raises(STOP, match="non-allowlisted"):
        m.stage_val_media(corpus=corpus, tar_path=tar_path, sealed_media=sealed,
                          dev_corpus=tmp_path / "dev", spec_path=sealed_spec)
    (corpus / m.R18_DIR / "a/test.mp4").unlink()
    (sealed / "e/val.mp4").write_bytes(b"tampered")
    with pytest.raises(STOP, match="sha256"):
        m.stage_val_media(corpus=corpus, tar_path=tar_path, sealed_media=sealed,
                          dev_corpus=tmp_path / "dev", spec_path=sealed_spec)


def test_scoring_command_is_isolated_clipdet_only_and_never_mounts_sealed_media():
    cmd = m.command([{"canonical_path": "r18_val/x.mp4", "sha256": "a" * 64, "role": "R18-VAL"}],
                    "r19t6-test", m.VAL_CORPUS)
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--cpus") + 1] == "8.0" and cmd[cmd.index("--memory") + 1] == "6g"
    assert f"{m.VAL_CORPUS.resolve()}:{t2.CONTAINER_CORPUS}:ro" in cmd
    assert cmd[cmd.index("--candidate") + 1] == m.CLIPDET
    assert not any("sealed-media" in a for a in cmd)
    with pytest.raises(STOP):
        m.command([], "x", m.SEALED_MEDIA)


# --- CLIPDET smoke bit-identity ----------------------------------------------------------------------------

def _smoke(tmp_path, monkeypatch, perturb):
    clips, rows = [], []
    for i in range(3):
        p = tmp_path / f"c{i}.mp4"
        p.write_bytes(f"clip{i}".encode())
        sha = t2.sha256_file(p)
        clips.append({"canonical_path": p.name, "sha256": sha, "role": f"R{i}"})
        rows.append({"sha256": sha, "role": f"R{i}", "status": t2.SUCCESS, "video_score": 0.25 * i,
                     "unit_scores": [{"index": 0, "frame_or_window_span": [0, 1],
                                      "raw_score": 0.1 * i, "ai_positive_score": 0.1 * i}]})
    monkeypatch.setattr(m.t3c, "smoke_clips", lambda: clips)
    got = copy.deepcopy(rows)
    if perturb:
        got[1]["unit_scores"][0]["ai_positive_score"] += 1e-12
    launch = lambda cmd, name, t: ({"candidate_status": {"status": "RUNNABLE"},
                                    "memory": {"peak_rss_mb": 3000.0}, "results": got,
                                    "isolation": {}, "environment": {}}, None, 1.0)
    return dict(launch=launch, corpus=tmp_path, work=tmp_path / "w",
                image_check=lambda ref: t3c.MAC_IMAGE_ID, refs={"source": "fake", "rows": rows})


def test_smoke_preflight_passes_only_when_bit_identical(tmp_path, sealed_spec, monkeypatch):
    rec = m.smoke_preflight(spec_path=sealed_spec, **_smoke(tmp_path, monkeypatch, False))
    assert rec["verdict"] == "PASS" and rec["comparison"]["max_abs_diff"] == 0.0


def test_smoke_preflight_mismatch_fails_closed(tmp_path, sealed_spec, monkeypatch):
    kw = _smoke(tmp_path, monkeypatch, True)
    with pytest.raises(STOP, match="SMOKE_PREFLIGHT_MISMATCH"):
        m.smoke_preflight(spec_path=sealed_spec, **kw)
    rec = json.loads((tmp_path / "w/smoke_preflight.json").read_text())
    assert rec["verdict"].startswith("SMOKE_PREFLIGHT_MISMATCH")


# --- reference (Fix 2), prior evidence (Fix 3), full evaluation ------------------------------------------

def test_reference_is_inconclusive_on_all_60_r18_val(engine, r18_t5_rows):
    metrics, _ = run(fake_scores([-3.0] * 8, [-3.0] * 8), r18_t5_rows, engine)
    ref = metrics["metrics"][m.REF][m.R18_VAL]
    assert (ref["decided_real"], ref["decided_ai"], ref["observed_tp"]) == (0, 0, 0)
    assert ref["fpr_status"] == m.NOT_EVALUABLE and ref["conditional_fpr_on_decided_real"] is None
    assert ref["unconditional_end_to_end_ai_recall"] == 0.0
    assert metrics["reference"]["comparison_interpretation"] == m.COMPARISON_INTERPRETATION
    assert all(c["outcomes"][m.REF][0] == m.ABSTAIN_U for c in metrics["case_outcomes"])


def test_prior_b7_real_fp_is_disclosed_and_drives_c10(engine, r18_t5_rows):
    metrics, decision = run(fake_scores([-3.0] * 8, [-3.0] * 8), r18_t5_rows, engine)
    c10 = metrics["metrics"][m.C10][m.R18_VAL]
    assert c10["observed_fp"] == 1 and c10["fp_trigger"] == {"B7_ONLY_PRIOR_KNOWN": 1}
    assert c10["fp_cases"][0]["b7"] == m.PRIOR_B7_REAL_MAX
    d = decision["prior_val_evidence_disclosure"]
    assert d["verified"]["real_clips_at_or_above_tau_b7"] == 1
    assert d["b7_r19_ext_ai_val_status"] == m.NOT_SCORED
    assert decision["selection"]["verdict"] == m.NO_VIABLE
    assert decision["selection"]["selected_for_r19_t7_locked_test"] is None
    assert decision["locked_test_opened"] is False and decision["r19_ext_ai_test_opened"] is False


def test_strong_clipdet_selects_one_primary_with_c05_first(engine, r18_t5_rows):
    metrics, decision = run(fake_scores([3.0] * 8, [-3.0] * 8), r18_t5_rows, engine)
    g = {c["id"]: c["gates"] for c in decision["challengers"]}
    assert not g[m.C10]["G_VAL_1"]["pass"]  # the prior-known B7 REAL FP
    assert all(x["pass"] for x in g[m.C05].values()) and all(x["pass"] for x in g[m.C12].values())
    sel = decision["selection"]
    assert sel["selected_for_r19_t7_locked_test"] == m.C05  # tie broken by family B first
    assert [r["designation"] for r in sel["ranking"]] == [m.PRIMARY, m.BACKUP]
    assert g[m.C05]["G_VAL_5"]["label"] == m.LIMITED
    p = metrics["paired_vs_reference"][m.C05]
    assert (p["n10_challenger_only"], p["n01_reference_only"]) == (29, 0)
    assert metrics["metrics"][m.C05][m.R18_VAL]["generator_families_with_tp_ge_1"] == 7
    assert metrics["discrimination"][m.C05][m.R18_VAL]["auroc"] == 1.0


def test_clipdet_failure_abstains_and_fails_coverage(engine, r18_t5_rows):
    _, decision = run(fake_scores([3.0] * 8, [-3.0] * 8, clip_status=t2.FAILED), r18_t5_rows,
                      engine)
    c05 = next(c for c in decision["challengers"] if c["id"] == m.C05)
    assert c05["gates"]["G_VAL_1"]["status"] == m.NOT_EVALUABLE
    assert not c05["gates"]["G_VAL_2"]["pass"]


def test_external_option_b_requires_a_true_positive(engine, r18_t5_rows):
    _, decision = run(fake_scores([3.0] * 8, [-3.0] * 8, ext_units=[-3.0] * 8), r18_t5_rows,
                      engine)
    for c in decision["challengers"]:
        g5 = c["gates"]["G_VAL_5"]
        assert g5["checks"] == {"ext_ai_decided_ge_12_of_13": True, "ext_tp_ge_1_of_13": False}
    assert decision["selection"]["verdict"] == m.NO_VIABLE


def test_hinge_boost_trigger_attribution():
    h = m.FROZEN_PARAMS[m.C12]["hinge"]
    tau = m.FROZEN_PARAMS[m.C12]["tau_clip"]
    trim = h["z_mean"] + (tau - 0.1) * h["z_std"]  # z just below tau
    c = {"clip": {"status": t2.SUCCESS, "units": [trim] * 8},
         "b7": {"status": t2.SUCCESS, "score": 0.99}}
    assert m.t5.hinge_score(c, h) >= tau
    assert m.trigger(m.C12, c, m.CLIPDET) == "HINGE_BOOSTED"
    assert m.trigger(m.C10, c, f"{m.CLIPDET}+B7") == "BOTH_CLIPDET_AND_B7"
    assert m.trigger(m.C10, c, "B7") == "B7_ONLY_PRIOR_KNOWN"


# --- statistics ----------------------------------------------------------------------------------------------

def test_clopper_pearson_bounds_quoted_in_the_plan():
    assert m.clopper_pearson(0, 31)[1] == pytest.approx(0.1122, abs=1e-4)
    assert m.one_sided_upper(0, 31) == pytest.approx(0.0921, abs=1e-4)
    assert m.clopper_pearson(0, 29)[1] == pytest.approx(0.1194, abs=1e-4)
    assert m.clopper_pearson(8, 29)[0] == pytest.approx(0.1273, abs=1e-4)
    assert m.one_sided_upper(3, 3) == 1.0 and m.one_sided_upper(0, 0) is None


def test_sign_test_and_holm():
    assert m.binomtest(8, 8, 0.5).pvalue == 2 * 0.5 ** 8
    assert m.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx(
        {"a": 0.03, "c": 0.06, "b": 0.06})
    assert m.holm({"a": 0.5, "b": 0.5, "c": 0.9}) == {"a": 1.0, "b": 1.0, "c": 1.0}


def metrics_of(dr=31, fp=0, da=29, tp=8, fam=4, ext_da=13, ext_tp=1):
    return {m.R18_VAL: {"decided_real": dr, "total_real": 31, "observed_fp": fp,
                        "decided_ai": da, "total_ai": 29, "observed_tp": tp,
                        "generator_families_with_tp_ge_1": fam,
                        "unconditional_end_to_end_ai_recall": tp / 29,
                        "real_decision_coverage": dr / 31},
            m.EXT: {"decided_ai": ext_da, "total_ai": 13, "observed_tp": ext_tp,
                    "unconditional_end_to_end_ai_recall": ext_tp / 13}}


PAIRED_OK = {"p_holm": 0.0234375, "delta_recall_cluster_bootstrap95": [0.1, 0.4]}


@pytest.mark.parametrize("kw,gate,ok", [
    ({}, None, True),
    ({"dr": 0, "fp": 0}, "G_VAL_1", False), ({"fp": 1}, "G_VAL_1", False),
    ({"dr": 28}, "G_VAL_2", True), ({"dr": 27}, "G_VAL_2", False),
    ({"da": 27, "tp": 8}, "G_VAL_2", True), ({"da": 26}, "G_VAL_2", False),
    ({"ext_da": 12}, "G_VAL_2", True), ({"ext_da": 11}, "G_VAL_2", False),
    ({"tp": 7}, "G_VAL_3", False), ({"fam": 3}, "G_VAL_4", False),
    ({"ext_tp": 0}, "G_VAL_5", False), ({"ext_da": 11}, "G_VAL_5", False)])
def test_gate_boundaries(kw, gate, ok):
    g = m.gates(metrics_of(**kw), PAIRED_OK)
    if gate is None:
        assert all(x["pass"] for x in g.values())
    else:
        assert g[gate]["pass"] is ok
    if kw.get("dr") == 0:
        assert g["G_VAL_1"]["status"] == m.NOT_EVALUABLE


@pytest.mark.parametrize("paired", [{"p_holm": 0.05, "delta_recall_cluster_bootstrap95": [0.1, 1]},
                                    {"p_holm": 0.01, "delta_recall_cluster_bootstrap95": [0.0, 1]},
                                    {"p_holm": 0.01, "delta_recall_cluster_bootstrap95": None}])
def test_g_val_3_needs_holm_and_bootstrap(paired):
    assert not m.gates(metrics_of(), paired)["G_VAL_3"]["pass"]


def test_selection_hierarchy_and_fail_closed():
    ok = {g: {"pass": True} for g in m.GATES}
    met = {m.C10: metrics_of(tp=9), m.C12: metrics_of(tp=9), m.C05: metrics_of(tp=8)}
    sel = m.select({c: ok for c in m.CHALLENGERS}, met)
    assert [r["id"] for r in sel["ranking"]] == [m.C10, m.C12, m.C05]  # recall first, then D < E
    met[m.C05] = metrics_of(tp=9)
    assert m.select({c: ok for c in m.CHALLENGERS}, met)["selected_for_r19_t7_locked_test"] == m.C05
    bad = {**ok, "G_VAL_5": {"pass": False}}
    sel = m.select({c: bad for c in m.CHALLENGERS}, met)
    assert sel == {"qualified": [], "ranking": [], "selected_for_r19_t7_locked_test": None,
                   "verdict": m.NO_VIABLE}


# --- sealing and redaction ----------------------------------------------------------------------------------

def test_publish_seals_the_original_first_then_redacts(tmp_path):
    payload = {"x": f"{FAKE_HOME}/deepguard-r19-t6-val-corpus/r18_val/a.mp4", "ip": "10.1.2.3"}
    payload["metrics_sha256"] = t2.canonical_sha256(payload, key="metrics_sha256")
    seals, out = tmp_path / "seals", tmp_path / "pub.json"
    m.publish(m.METRICS_NAME, payload, seals, out, home=FAKE_HOME, repo=FAKE_REPO)
    assert (seals.stat().st_mode & 0o777) == 0o700
    assert ((seals / m.METRICS_NAME).stat().st_mode & 0o777) == 0o600
    assert m.METRICS_NAME in t3c.read_sums(seals)
    text = out.read_text()
    assert FAKE_HOME not in text and "10.1.2.3" not in text
    raw, _ = m.load_sealed(m.METRICS_NAME, seals)
    assert json.loads(text)["publication"]["original_file_sha256"] == t1.sha256_bytes(raw)
    (seals / m.METRICS_NAME).write_bytes(raw.replace(b"r18_val", b"tampered"))
    with pytest.raises(STOP):
        m.load_sealed(m.METRICS_NAME, seals)


# --- the published artifacts (present once evaluate-val has run) --------------------------------------------

PUBS = [m.PUBLISHED[n] for n in (m.SCORES_NAME, m.METRICS_NAME, m.DECISION_NAME)]


@pytest.mark.skipif(not all(p.exists() for p in PUBS), reason="VAL gate not evaluated yet")
def test_published_decision_reproduces_from_published_scores(engine, r18_t5_rows):
    scores, metrics, decision = (json.loads(p.read_text()) for p in PUBS)
    for p, key in zip((scores, metrics, decision), m.SEAL_KEY.values()):
        assert m.mp.seal_ok(p, key)
    assert scores["gate_spec_sha256"] == decision["gate_spec_sha256"] == m.verify_spec()
    assert scores["scored_splits"] == ["VAL"] and scores["detectors_run"] == [m.CLIPDET]
    assert scores["smoke_preflight"]["comparison"]["max_abs_diff"] == 0.0
    assert scores["execution"]["within_ceiling"]
    re_metrics, re_decision = m.evaluate_payloads(scores, r18_t5_rows, decision["gate_spec_sha256"],
                                                  metrics["upstream_verified"], engine)
    # Gates and selection must reproduce exactly. The seals are bit-exact only on the host that
    # produced them: linux/arm64 scipy beta.ppf can differ in the last ulp (seen on one CP bound).
    for k in ("challengers", "selection", "prior_val_evidence_disclosure", "reference"):
        assert re_decision[k] == decision[k]
    skip = {"publication", "publication_sha256", "metrics_sha256"}

    def close(a, b):
        if isinstance(a, dict):
            assert set(a) - skip == set(b) - skip
            for k in set(a) - skip:
                close(a[k], b[k])
        elif isinstance(a, list):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                close(x, y)
        elif isinstance(a, float):
            assert a == pytest.approx(b, rel=1e-12, abs=1e-15)
        else:
            assert a == b
    close(re_metrics, metrics)


@pytest.mark.skipif(not all(p.exists() for p in PUBS), reason="VAL gate not evaluated yet")
def test_publications_carry_no_private_strings():
    for p in PUBS + [m.SPEC]:
        text = Path(p).read_text()
        assert "/Users/" not in text
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
        assert not m.mp.PRIVATE_IPV4.search(text)


def test_hinge_attribution_lists_only_b7_boosted_detections():
    h, tau = m.FROZEN_PARAMS[m.C12]["hinge"], m.FROZEN_PARAMS[m.C12]["tau_clip"]
    base = {"cohort": m.R18_VAL, "truth": m.AI, "generator_family": "Kling"}
    boosted = dict(base, sha256="a" * 64, b7={"status": t2.SUCCESS, "score": 0.99},
                   clip={"status": t2.SUCCESS, "units": [h["z_mean"] + (tau - 0.1) * h["z_std"]] * 8})
    clip_only = dict(base, sha256="b" * 64, b7={"status": m.NOT_SCORED},
                     clip={"status": t2.SUCCESS, "units": [h["z_mean"] + (tau + 1) * h["z_std"]] * 8})
    out = m.hinge_attribution([boosted, clip_only])
    assert [b["sha256"] for b in out] == ["a" * 64] and out[0]["margin"] >= 0

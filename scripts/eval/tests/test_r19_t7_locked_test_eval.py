"""R19-T7: 13 upstream digests, seal-before-open ordering, the dedicated R19-T7 LOCKED_TEST loader
(Change 3), TEST-only staging with separate partitions, CLIPDET smoke bit-identity, exclusive
C_R19_12 evaluation (Change 1), C12_FALLBACK_ONLY_EVALUATION semantics (Change 2), counterfactual
reference parity, gates G_TEST_1-5, original-first sealing and redaction."""

import copy
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import r19_t1_admit as t1
from eval import r19_t2_integrate as t2
from eval import r19_t3_characterize as t3c
from eval import r19_t7_locked_test_eval as m

FAKE_HOME, FAKE_REPO = "/home/tester", "/home/tester/src/deepguard"
STOP = t1.Refusal


@pytest.fixture(scope="module")
def engine():
    re_mod = m.t5.load_engine()
    m.t5.check_engine(re_mod)
    return re_mod


@pytest.fixture
def sealed_spec(tmp_path):
    p = tmp_path / "spec.json"
    p.write_text(t1.dumps(m.build_spec()))
    return p


def fake_scores(ai_units, real_units, ext_units=None, clip_status=t2.SUCCESS):
    """A scores payload over the real 121 TEST records with synthetic CLIPDET unit scores."""
    cases = []
    for cohort, _, r in m.test_records():
        u = (ext_units if cohort == m.EXT and ext_units is not None else
             ai_units if r["ground_truth"] == m.AI else real_units)
        cases.append(dict({k: r.get(k) for k in m.CASE_KEYS}, cohort=cohort, detectors={
            m.CLIPDET: {"status": clip_status, "score": sum(u) / 8,
                        "unit_scores": [{"ai_positive_score": float(x)} for x in u]}}))
    return {"cases": cases, "scores_sha256": "0" * 64}


def run(scores, engine):
    return m.evaluate_payloads(scores, "spec", {}, engine)


# --- Step 0: the 13 upstream inputs -------------------------------------------------------------------

def test_all_thirteen_upstream_artifacts_verify():
    out = m.verify_upstream()
    assert len(m.UPSTREAM) == 19 and len(out) == 13
    assert set(out[m.T6_DECISION]) == {"decision_sha256", "publication_sha256", "file_sha256"}
    assert set(out[m.R18_FREEZE]) == {"manifest_sha256", "file_sha256"}


@pytest.mark.parametrize("i", range(19))
def test_any_digest_mismatch_fails_closed(i):
    table = list(m.UPSTREAM)
    p, k, _, pub = table[i]
    table[i] = (p, k, "0" * 64, pub)
    with pytest.raises(STOP):
        m.verify_upstream(table=table)


def test_c12_parameters_replay_the_registry():
    assert m.check_registry()
    h = m.PARAMS["hinge"]
    assert h["z_mean"] + m.PARAMS["tau_clip"] * h["z_std"] == pytest.approx(m.TAU_TRIM_EQUIV,
                                                                             abs=1e-15)


def test_ai_shared_accepts_only_the_disk_gate_deviation(monkeypatch):
    monkeypatch.setattr(m, "check_disk", lambda: 166.6)
    out = lambda text, rc: (lambda cmd: SimpleNamespace(stdout=text, returncode=rc))
    ok = "OK    a\n" * 30
    assert m.verify_ai_shared(out(ok + "OK    disk\nAI_SHARED_VERIFY: PASS\n", 0))["result"] == \
        "PASS"
    dev = m.verify_ai_shared(out(ok + "FAIL  disk gate: 166.59 GiB < 170 GiB\n"
                                      "AI_SHARED_VERIFY: FAIL\n", 1))
    assert dev["result"] == "ACCEPTED_OPERATIONAL_DEVIATION_DISK_GATE" and dev["ok"] == 30
    with pytest.raises(STOP):
        m.verify_ai_shared(out(ok + "FAIL  pinned sha256 mismatch\nAI_SHARED_VERIFY: FAIL\n", 1))
    monkeypatch.setattr(m, "check_disk", lambda: (_ for _ in ()).throw(STOP("< 160")))
    with pytest.raises(STOP):
        m.verify_ai_shared(out(ok + "FAIL  disk gate: 150.00 GiB < 170 GiB\n", 1))


# --- the R19-T7 LOCKED_TEST loader (Change 3) -----------------------------------------------------------

@pytest.mark.parametrize("purpose", ["R18-T6", "R19-T6", None, ""])
def test_loader_rejects_any_purpose_but_r19_t7(purpose):
    with pytest.raises(m.PartitionAuthorizationError):
        m.load_r18_locked_test_for_r19_t7(purpose=purpose)


def test_loader_never_uses_the_r18_t6_load_partition(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("load_partition must not be called")
    monkeypatch.setattr(m.t3, "load_partition", boom)
    recs = m.load_r18_locked_test_for_r19_t7(purpose="R19-T7")
    ai = [r for r in recs if r["ground_truth"] == m.AI]
    real = [r for r in recs if r["ground_truth"] == m.REAL]
    assert (len(recs), len(ai), len(real)) == (91, 44, 47)
    assert len({r["source_cluster_id"] for r in recs}) == 74
    assert (len({r["source_cluster_id"] for r in ai}),
            len({r["source_cluster_id"] for r in real})) == (31, 43)
    assert {r["split"] for r in recs} == {"LOCKED_TEST"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in recs)
    assert {f: sum(r["generator_family"] == f for r in ai) for f in m.GENERATOR_FAMILIES} == \
        m.GENERATOR_FAMILIES
    assert (sum(r["face_present"] for r in ai), sum(r["face_present"] for r in real)) == (10, 32)


def test_loader_refuses_tampered_freeze_and_decision(tmp_path):
    freeze = (m.REPO / m.R18_FREEZE).read_bytes()
    dec = json.loads((m.REPO / m.T6_DECISION).read_text())
    (tmp_path / "f.json").write_bytes(freeze + b"\n")
    with pytest.raises(STOP, match="file_sha256"):
        m.load_r18_locked_test_for_r19_t7(tmp_path / "f.json")
    dec["selection"]["selected_for_r19_t7_locked_test"] = m.C05
    (tmp_path / "d.json").write_text(t1.dumps(dec))
    with pytest.raises(m.PartitionAuthorizationError):
        m.load_r18_locked_test_for_r19_t7(t6_decision_path=tmp_path / "d.json")


def test_ext_test_records_and_separate_allowlist():
    ext = m.ext_test_records()
    assert len(ext) == 30 and {r["split"] for r in ext} == {"TEST"}
    allow = m.staged_allowlist()
    assert len(allow) == 121
    assert sum(k.startswith(m.R18_DIR + "/") for k in allow) == 91
    assert sum(k.startswith(m.EXT_DIR + "/") for k in allow) == 30
    assert not set(allow.values()) & m.non_test_shas()


# --- seal-before-open ordering ------------------------------------------------------------------------

def test_spec_carries_changes_1_to_3():
    s = m.build_spec()
    assert s["challenger"]["id"] == m.C12 and s["challenger"]["parameters"] == m.PARAMS
    assert s["not_evaluated"] == {"id": m.C05, "status": m.BACKUP,
                                  "c05_evaluated_on_locked_test": False,
                                  "statement": s["not_evaluated"]["statement"]}
    d = s["c12_fallback_only_disclosure"]
    assert d["evaluation_mode"] == "C12_FALLBACK_ONLY_EVALUATION"
    assert d["b7_test_status"] == "UNAVAILABLE_NOT_SCORED"
    assert d["b7_hinge_contribution_tested_on_locked_test"] is False
    assert d["full_c12_promotion_eligibility_claim_permitted"] is False
    assert s["reference"]["id"] == "REF_R9_V5_0_0_TEST_NO_SVD_NO_B7"
    assert "COUNTERFACTUAL" in s["reference"]["label"]
    assert set(s["gates"]) == {f"G_TEST_{i}" for i in range(1, 6)}
    assert "LIMITED_EXTERNAL_VALIDATION" in s["gates"]["G_TEST_5"]
    assert all(o["full_c12_promotion_eligibility_established"] is False and
               o["production_modified"] is False for o in s["decision_outcomes"].values())
    assert len(s["architect_review_caveats"]) == 5
    assert "load_partition" in s["partitions"][m.R18]["loader"]


def test_missing_or_modified_spec_is_refused(tmp_path, sealed_spec):
    with pytest.raises(STOP):
        m.verify_spec(tmp_path / "absent.json")
    bad = json.loads(sealed_spec.read_text())
    bad["gates"]["G_TEST_3"] = "relaxed"
    sealed_spec.write_text(json.dumps(bad))
    with pytest.raises(STOP):
        m.verify_spec(sealed_spec)


def test_freeze_refuses_after_test_media_or_scores_exist(tmp_path):
    corpus, seals = tmp_path / "corpus", tmp_path / "seals"
    pub = tmp_path / "scores.json"
    kw = dict(path=tmp_path / "s.json", corpus=corpus, seals=seals, scores_pub=pub)
    assert m.freeze_spec(**kw) == m.build_spec()["test_gate_spec_sha256"]
    (corpus / m.R18_DIR).mkdir(parents=True)
    (corpus / m.R18_DIR / "x.mp4").write_bytes(b"x")
    with pytest.raises(STOP):
        m.freeze_spec(**kw)
    (corpus / m.R18_DIR / "x.mp4").unlink()
    seals.mkdir()
    (seals / m.SCORES_NAME).write_text("{}")
    with pytest.raises(STOP):
        m.freeze_spec(**kw)
    (seals / m.SCORES_NAME).unlink()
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
        m.stage_test_media(corpus=tmp_path / "c", spec_path=absent)
    with pytest.raises(STOP, match="not sealed"):
        m.smoke_preflight(spec_path=absent)
    with pytest.raises(STOP, match="not sealed"):
        m.score_test(spec_path=absent)


def test_scoring_refuses_without_a_passed_smoke_preflight(tmp_path, sealed_spec):
    with pytest.raises(STOP, match="SMOKE_PREFLIGHT_MISMATCH"):
        m.score_test(work=tmp_path, preflight={"verdict": "SMOKE_PREFLIGHT_MISMATCH: x"},
                     spec_path=sealed_spec)


# --- TEST-only staging ------------------------------------------------------------------------------------

def _fake_partition(tmp_path):
    blobs = {"a/test.mp4": b"locked-test-clip", "a/val.mp4": b"val-clip", "e/test.mp4": b"ext"}
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    tar_path = tmp_path / "backup.tar"
    with tarfile.open(tar_path, "w") as tar:
        for rel in ("a/val.mp4", "a/test.mp4"):
            info = tarfile.TarInfo(t3c.ARCHIVE_CORPUS + rel)
            info.size = len(blobs[rel])
            tar.addfile(info, io.BytesIO(blobs[rel]))
    sealed = tmp_path / "sealed"
    (sealed / "e").mkdir(parents=True)
    (sealed / "e/test.mp4").write_bytes(blobs["e/test.mp4"])
    (sealed / "e/val.mp4").write_bytes(b"ext-val")
    kw = dict(tar_path=tar_path, sealed_media=sealed, r18={"a/test.mp4": sha["a/test.mp4"]},
              ext={"e/test.mp4": sha["e/test.mp4"]},
              allow={f"{m.R18_DIR}/a/test.mp4": sha["a/test.mp4"],
                     f"{m.EXT_DIR}/e/test.mp4": sha["e/test.mp4"]})
    return kw


def test_staging_extracts_and_copies_only_test_into_separate_partitions(tmp_path, sealed_spec):
    corpus = tmp_path / "test"
    out = m.stage_test_media(corpus=corpus, spec_path=sealed_spec, **_fake_partition(tmp_path))
    assert m.t6.files_under(corpus) == {f"{m.R18_DIR}/a/test.mp4", f"{m.EXT_DIR}/e/test.mp4"}
    assert out["counts"] == {"r18_locked_test_written": 1, "ext_test_written": 1}
    assert (out[m.R18], out[m.EXT], out["dev_or_val_files"]) == (1, 1, 0)


def test_staging_refuses_a_foreign_file_and_a_pin_mismatch(tmp_path, sealed_spec):
    kw = _fake_partition(tmp_path)
    corpus = tmp_path / "test"
    (corpus / m.R18_DIR / "a").mkdir(parents=True)
    (corpus / m.R18_DIR / "a/val.mp4").write_bytes(b"val-clip")
    with pytest.raises(STOP, match="non-allowlisted"):
        m.stage_test_media(corpus=corpus, spec_path=sealed_spec, **kw)
    (corpus / m.R18_DIR / "a/val.mp4").unlink()
    (kw["sealed_media"] / "e/test.mp4").write_bytes(b"tampered")
    with pytest.raises(STOP, match="sha256"):
        m.stage_test_media(corpus=corpus, spec_path=sealed_spec, **kw)


def test_scoring_command_is_isolated_clipdet_only_and_never_mounts_sealed_media():
    cmd = m.command([{"canonical_path": "r18_locked_test/x.mp4", "sha256": "a" * 64,
                      "role": m.R18}], "r19t7-test", m.TEST_CORPUS)
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--cpus") + 1] == "8.0" and cmd[cmd.index("--memory") + 1] == "6g"
    assert f"{m.TEST_CORPUS.resolve()}:{t2.CONTAINER_CORPUS}:ro" in cmd
    assert cmd[cmd.index("--candidate") + 1] == m.CLIPDET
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
    with pytest.raises(STOP, match="SMOKE_PREFLIGHT_MISMATCH"):
        m.smoke_preflight(spec_path=sealed_spec, **_smoke(tmp_path, monkeypatch, True))
    rec = json.loads((tmp_path / "w/smoke_preflight.json").read_text())
    assert rec["verdict"].startswith("SMOKE_PREFLIGHT_MISMATCH")


# --- evaluation: reference, exclusive C12, fallback semantics ------------------------------------------------

def test_reference_is_inconclusive_on_all_121_test_cases(engine):
    metrics, _ = run(fake_scores([-3.0] * 8, [-3.0] * 8), engine)
    ref = metrics["metrics"][m.REF][m.R18]
    assert (ref["decided_real"], ref["decided_ai"], ref["observed_tp"]) == (0, 0, 0)
    assert ref["fpr_status"] == m.NOT_EVALUABLE and ref["conditional_fpr_on_decided_real"] is None
    assert metrics["metrics"][m.REF][m.EXT]["decided_ai"] == 0
    assert all(c["outcomes"][m.REF] == [m.ABSTAIN_U, "R9-301"] for c in metrics["case_outcomes"])


def test_only_c12_is_evaluated_and_c05_appears_only_as_the_unopened_backup(engine):
    metrics, decision = run(fake_scores([3.0] * 8, [-3.0] * 8), engine)
    assert set(metrics["metrics"]) == {m.REF, m.C12}
    assert all(set(c["outcomes"]) == {m.REF, m.C12} for c in metrics["case_outcomes"])
    for payload in (metrics, decision):
        stripped = {k: v for k, v in payload.items() if k != "c12_fallback_only_disclosure"}
        assert m.C05 not in json.dumps(stripped)
        assert payload["c12_fallback_only_disclosure"]["c05_evaluated_on_locked_test"] is False
    assert decision["c05_evaluated_on_locked_test"] is False


def test_all_gates_pass_gives_fallback_only_evidence_never_full_promotion(engine):
    metrics, d = run(fake_scores([3.0] * 8, [-3.0] * 8), engine)
    assert all(g["pass"] for g in d["challenger"]["gates"].values())
    assert d["verdict"] == "FALLBACK_ONLY_EVIDENCE_FOR_ARCHITECT_REVIEW"
    assert d["action"] == "RETAIN_PRODUCTION_UNMODIFIED_SUBMIT_ARCHITECT_REVIEW_PROPOSAL"
    assert d["full_c12_promotion_eligibility_established"] is False
    assert d["c12_fallback_review_proposal_eligible"] is True
    assert d["production_modified"] is False and d["active_production_ruleset"] == "r9-v5.0.0"
    assert len(d["architect_review_proposal"]["mandatory_caveats"]) == 5
    assert d["evaluation_mode"] == "C12_FALLBACK_ONLY_EVALUATION"
    assert all(c["b7_status"] == "UNAVAILABLE_NOT_SCORED" for c in metrics["case_outcomes"])
    p = metrics["paired_vs_reference"]
    assert (p["n10_challenger_only"], p["n01_reference_only"]) == (44, 0)
    assert p["p_holm"] == p["sign_test_p"] == 2 * 0.5 ** 44
    assert metrics["discrimination"][m.R18]["auroc"] == 1.0
    assert metrics["fallback_equivalence_mismatches"] == []


def test_any_gate_failure_gives_no_promotion(engine):
    _, d = run(fake_scores([3.0] * 8, [-3.0] * 8, ext_units=[-3.0] * 8), engine)
    assert d["failed_gates"] == ["G_TEST_5"]
    assert d["verdict"] == "NO_PROMOTION" and d["action"] == "RETAIN_PRODUCTION_UNMODIFIED"
    assert d["full_c12_promotion_eligibility_established"] is False
    assert d["c12_fallback_review_proposal_eligible"] is False
    assert d["production_modified"] is False and "architect_review_proposal" not in d


def test_clipdet_failure_abstains_and_fails_g_test_1_and_2(engine):
    _, d = run(fake_scores([3.0] * 8, [-3.0] * 8, clip_status=t2.FAILED), engine)
    g = d["challenger"]["gates"]
    assert g["G_TEST_1"]["status"] == m.NOT_EVALUABLE and not g["G_TEST_2"]["pass"]
    assert d["verdict"] == "NO_PROMOTION"


def test_b7_score_is_never_used_on_test():
    h, tau = m.PARAMS["hinge"], m.PARAMS["tau_clip"]
    trim = h["z_mean"] + (tau - 0.1) * h["z_std"]  # z just below tau: only B7 could lift it
    c = {"sha256": "a" * 64, "clip": {"status": t2.SUCCESS, "units": [trim] * 8},
         "b7": {"status": m.NOT_SCORED}, "lip": {"status": m.NOT_SCORED}}
    assert m.t5.decide(m.t5.CAND_BY_ID[m.C12], c, m.PARAMS, {}, {})[0] == m.NEGATIVE
    assert m.t5.hinge_score(c, h) == pytest.approx(tau - 0.1)


def test_partitions_are_never_merged():
    cases = m.build_cases(fake_scores([3.0] * 8, [-3.0] * 8))
    v = m.views(cases)
    assert (len(v[m.R18]), len(v[m.EXT]), len(v[m.EXT_VS])) == (91, 30, 77)
    assert {c["split"] for c in v[m.R18]} == {"LOCKED_TEST"}
    assert {c["split"] for c in v[m.EXT]} == {"TEST"}
    bad = fake_scores([3.0] * 8, [-3.0] * 8)
    bad["cases"][0]["split"] = "VAL"
    with pytest.raises(STOP):
        m.build_cases(bad)


# --- gate arithmetic -----------------------------------------------------------------------------------------

def metrics_of(dr=47, fp=0, da=44, tp=11, fam=4, ext_da=30, ext_tp=2):
    return {m.R18: {"decided_real": dr, "total_real": 47, "observed_fp": fp, "decided_ai": da,
                    "total_ai": 44, "observed_tp": tp, "generator_families_with_tp_ge_1": fam},
            m.EXT: {"decided_ai": ext_da, "total_ai": 30, "observed_tp": ext_tp}}


PAIRED_OK = {"sign_test_p": 2 * 0.5 ** 11, "delta_recall_cluster_bootstrap95": [0.1, 0.4]}


@pytest.mark.parametrize("kw,gate,ok", [
    ({}, None, True),
    ({"dr": 0}, "G_TEST_1", False), ({"fp": 1}, "G_TEST_1", False),
    ({"dr": 43}, "G_TEST_2", True), ({"dr": 42}, "G_TEST_2", False),
    ({"da": 40}, "G_TEST_2", True), ({"da": 39}, "G_TEST_2", False),
    ({"ext_da": 27}, "G_TEST_2", True), ({"ext_da": 26}, "G_TEST_2", False),
    ({"tp": 10}, "G_TEST_3", False), ({"fam": 3}, "G_TEST_4", False),
    ({"ext_tp": 1}, "G_TEST_5", False), ({"ext_da": 26}, "G_TEST_5", False),
    ({"ext_da": 27, "ext_tp": 2}, "G_TEST_5", True)])
def test_gate_boundaries(kw, gate, ok):
    g = m.gates(metrics_of(**kw), PAIRED_OK)
    if gate is None:
        assert all(x["pass"] for x in g.values())
    else:
        assert g[gate]["pass"] is ok
    if kw.get("dr") == 0:
        assert g["G_TEST_1"]["status"] == m.NOT_EVALUABLE


@pytest.mark.parametrize("paired", [
    {"sign_test_p": 0.05, "delta_recall_cluster_bootstrap95": [0.1, 1]},
    {"sign_test_p": 0.01, "delta_recall_cluster_bootstrap95": [0.0, 1]},
    {"sign_test_p": 0.01, "delta_recall_cluster_bootstrap95": None}])
def test_g_test_3_needs_sign_test_and_bootstrap(paired):
    assert not m.gates(metrics_of(), paired)["G_TEST_3"]["pass"]


def test_clopper_pearson_bounds_quoted_in_the_plan():
    assert m.clopper_pearson(0, 47)[1] == pytest.approx(0.0755, abs=1e-4)
    assert m.one_sided_upper(0, 47) == pytest.approx(0.0618, abs=1e-4)
    assert m.clopper_pearson(0, 44)[1] == pytest.approx(0.0804, abs=1e-4)
    assert m.clopper_pearson(11, 44)[0] == pytest.approx(0.1319, abs=1e-4)


# --- sealing and redaction ----------------------------------------------------------------------------------

def test_publish_seals_the_original_first_then_redacts(tmp_path):
    payload = {"x": f"{FAKE_HOME}/deepguard-r19-t7-test-corpus/r18_locked_test/a.mp4",
               "ip": "10.1.2.3"}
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
    (seals / m.METRICS_NAME).write_bytes(raw.replace(b"r18_locked_test", b"tampered"))
    with pytest.raises(STOP):
        m.load_sealed(m.METRICS_NAME, seals)


# --- the published artifacts (present once evaluate-test has run) --------------------------------------------

PUBS = [m.PUBLISHED[n] for n in (m.SCORES_NAME, m.METRICS_NAME, m.DECISION_NAME)]


@pytest.mark.skipif(not m.SPEC.exists(), reason="TEST gate spec not sealed yet")
def test_repository_spec_is_sealed_and_matches_the_code():
    assert m.verify_spec() == json.loads(m.SPEC.read_text())["test_gate_spec_sha256"]


@pytest.mark.skipif(not all(p.exists() for p in PUBS), reason="TEST not evaluated yet")
def test_published_decision_reproduces_from_published_scores(engine):
    scores, metrics, decision = (json.loads(p.read_text()) for p in PUBS)
    for p, key in zip((scores, metrics, decision), m.SEAL_KEY.values()):
        assert m.mp.seal_ok(p, key)
    assert scores["test_gate_spec_sha256"] == decision["test_gate_spec_sha256"] == m.verify_spec()
    assert scores["detectors_run"] == [m.CLIPDET] and scores["b7_test_status"] == m.NOT_SCORED
    assert scores["smoke_preflight"]["comparison"]["max_abs_diff"] == 0.0
    assert scores["execution"]["within_ceiling"]
    assert decision["production_modified"] is False
    assert decision["full_c12_promotion_eligibility_established"] is False
    re_metrics, re_decision = m.evaluate_payloads(scores, decision["test_gate_spec_sha256"],
                                                  metrics["upstream_verified"], engine)
    # Decisions must reproduce exactly; floats only to rel 1e-12 (linux/arm64 scipy beta.ppf can
    # differ from the sealing host in the last ulp, so the sha256 seals are not compared here).
    skip = {"publication", "publication_sha256", "metrics_sha256", "decision_sha256"}
    for k in ("verdict", "action", "failed_gates", "c12_fallback_review_proposal_eligible"):
        assert re_decision[k] == decision[k]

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
    close(re_decision, decision)


@pytest.mark.skipif(not all(p.exists() for p in PUBS), reason="TEST not evaluated yet")
def test_publications_carry_no_private_strings():
    for p in PUBS + [m.SPEC]:
        text = Path(p).read_text()
        assert "/Users/" not in text
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
        assert not m.mp.PRIVATE_IPV4.search(text)

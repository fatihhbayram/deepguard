"""R19-T3: DEV-only partition guard, selective DEV restore, separate r19-mac-cpu-eval-v1 contract,
bit-identical 3-clip smoke gate, RSS ceilings, CORVI Option A, exploratory labels, deterministic
analysis, original-first sealing with lossless redaction, and immutability of sealed inputs."""

import copy
import hashlib
import io
import json
import math
import os
import tarfile
from pathlib import Path

import pytest

from eval import r18_t4_characterize as t4
from eval import r19_t2_integrate as t2
from eval import r19_t2_mac_pilot as mp
from eval import r19_t3_characterize as rc

SEALED_INPUTS = [t2.FREEZE, t4.SCORES, t4.METRICS, t2.SHORTLIST, t2.MANIFEST, t2.SMOKE,
                 mp.MAC_MANIFEST, mp.PARITY, mp.SUPPLEMENTAL, mp.UBUNTU_DIAG]
FAKE_HOME, FAKE_REPO = "/home/tester", "/home/tester/src/deepguard"


def sha(data):
    return hashlib.sha256(data).hexdigest()


# --- partition guard and immutability -----------------------------------------------------------

@pytest.mark.parametrize("split", ["VAL", "LOCKED_TEST", "TRAIN"])
def test_non_dev_split_is_refused_before_the_freeze_is_opened(tmp_path, split):
    with pytest.raises(t4.PartitionViolationError):
        rc.load_dev_partition(tmp_path / "does-not-exist.json", split)


def test_dev_partition_is_the_frozen_155():
    dev = rc.load_dev_partition()
    assert len(dev) == 155 and {r["split"] for r in dev} == {"DEV"}
    assert sum(r["ground_truth"] == t4.AI for r in dev) == rc.DEV_AI == 72


def test_sealed_inputs_verify_and_outputs_never_alias_them():
    before = {str(p): sha(Path(p).read_bytes()) for p in SEALED_INPUTS}
    rec = rc.verify_seals()
    assert rec["verified"] and rec["mac_parity_sha256"] == rc.MAC_PARITY_SHA256
    assert sha(t4.SCORES.read_bytes()) == rc.R18_T4_SCORES_FILE_SHA256
    assert {str(p) for p in rc.PUBLISHED.values()}.isdisjoint(before)
    assert {str(p) for p in SEALED_INPUTS} == set(before)
    assert before == {str(p): sha(Path(p).read_bytes()) for p in SEALED_INPUTS}


# --- selective DEV restore ----------------------------------------------------------------------

def make_tar(path, members):
    with tarfile.open(path, "w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def dev_rec(rel, data):
    return {"canonical_path": rel, "sha256": sha(data), "split": "DEV"}


def test_restore_extracts_only_dev_clips(tmp_path):
    dev_a, dev_b, val, lt = b"dev-a", b"dev-b", b"val", b"locked"
    tar = tmp_path / "b.tar"
    make_tar(tar, [(rc.ARCHIVE_CORPUS + "x/a.mp4", dev_a), (rc.ARCHIVE_CORPUS + "x/v.mp4", val),
                   (rc.ARCHIVE_CORPUS + "y/b.mp4", dev_b), (rc.ARCHIVE_CORPUS + "z/t.mp4", lt)])
    corpus = tmp_path / "corpus"
    dev = [dev_rec("x/a.mp4", dev_a), dev_rec("y/b.mp4", dev_b)]
    rec = rc.restore_dev(tar, corpus, dev)
    assert rec["dev_files_verified"] == 2 and rec["counts"]["written"] == 2
    assert sorted(str(p.relative_to(corpus)) for p in corpus.rglob("*") if p.is_file()) == \
        ["x/a.mp4", "y/b.mp4"]
    again = rc.restore_dev(tmp_path / "absent.tar", corpus, dev)  # idempotent, archive unread
    assert again["counts"] == {"already_present_verified": 2, "written": 0}


def test_restore_refuses_hash_mismatch(tmp_path):
    tar = tmp_path / "b.tar"
    make_tar(tar, [(rc.ARCHIVE_CORPUS + "a.mp4", b"tampered")])
    with pytest.raises(rc.Refusal, match="PIN_MISMATCH_SHA256"):
        rc.restore_dev(tar, tmp_path / "c", [dev_rec("a.mp4", b"original")])
    assert not any((tmp_path / "c").rglob("*.mp4"))


def test_restore_refuses_links_missing_and_foreign_files(tmp_path):
    tar = tmp_path / "b.tar"
    make_tar(tar, [(rc.ARCHIVE_CORPUS + "a.mp4", None)])
    with pytest.raises(rc.Refusal, match="not a regular file"):
        rc.restore_dev(tar, tmp_path / "c1", [dev_rec("a.mp4", b"x")])
    make_tar(tar, [])
    with pytest.raises(rc.Refusal, match="not found in the archive"):
        rc.restore_dev(tar, tmp_path / "c2", [dev_rec("a.mp4", b"x")])
    c3 = tmp_path / "c3"
    (c3 / "val").mkdir(parents=True)
    (c3 / "val/v.mp4").write_bytes(b"v")
    with pytest.raises(rc.Refusal, match="outside DEV"):
        rc.restore_dev(tar, c3, [dev_rec("a.mp4", b"x")])


# --- separate contract (Fix 1), RSS ceilings (D_T3_2), CORVI Option A (D_T3_3) -----------------

def test_contract_is_separate_and_claims_no_equivalence():
    assert rc.EVAL_CONTRACT_ID == "r19-mac-cpu-eval-v1"
    assert rc.PLATFORM_LINEAGE["equivalence_claimed"] is False
    assert "CROSS_PLATFORM_MISMATCH" in rc.PLATFORM_LINEAGE["cross_platform_parity"]
    assert mp.R19_T2_MANIFEST_SHA256 in rc.PLATFORM_LINEAGE["distinct_from"]
    assert rc.MAC_IMAGE_ID.endswith("a725") and rc.MAC_MANIFEST_SHA256.startswith("d14a95e3")
    assert "r19-mac-cpu-eval-v1 vs. frozen R18-T4 baseline" in rc.R18_T4_LINEAGE


def test_inference_command_mounts_shared_profile_read_only_under_sealed_limits():
    cmd = rc.command(rc.D3, [], "n", corpus="/c", cache="/profile")
    assert "/profile:/r19_cache:ro" in cmd and "/c:/r19_corpus:ro" in cmd
    flags = " ".join(cmd)
    assert "--platform linux/arm64 --network none --cpus 8.0 --memory 6g --memory-swap 6g" in flags
    assert cmd[cmd.index(rc.MAC_IMAGE) + 1:][:3] == ["-m", "scripts.eval.r19_t2_mac_pilot",
                                                    "_worker"]
    assert rc.PROFILE.name == "deepguard-r19-cache" and "ai-shared/models/profiles" in str(rc.PROFILE)


def test_rss_ceilings_are_the_approved_values():
    assert rc.RSS_CEILING_MB == {rc.D3: 4000.0, rc.CLIPDET: 5500.0}
    assert rc.CORVI not in rc.SCORED and rc.SCORED == (rc.D3, rc.CLIPDET)


@pytest.mark.parametrize("cid,peak,ok", [(rc.D3, 4000.0, True), (rc.D3, 4000.1, False),
                                         (rc.CLIPDET, 5500.0, True), (rc.CLIPDET, 5500.1, False)])
def test_rss_ceiling_enforced_per_candidate(cid, peak, ok):
    got = {"candidate_status": {"status": "RUNNABLE"}, "memory": {"peak_rss_mb": peak},
           "results": []}
    if ok:
        assert rc.check_container(cid, got, None) == peak
    else:
        with pytest.raises(rc.Refusal, match="ceiling"):
            rc.check_container(cid, got, None)


def test_container_error_and_not_runnable_stop():
    with pytest.raises(rc.Refusal, match="container error"):
        rc.check_container(rc.D3, None, "exit 137: ")
    with pytest.raises(rc.Refusal, match="NOT_RUNNABLE"):
        rc.check_container(rc.D3, {"candidate_status": {"status": "NOT_RUNNABLE"}}, None)


def test_corvi_option_a_entry_and_sealed_basis():
    assert rc.CORVI_ENTRY["status"] == "NOT_RUNNABLE" and rc.CORVI_ENTRY["score"] is None
    assert rc.CORVI_ENTRY["error_code"] == "MEMORY_CAP_OOM_EXIT_137"
    supp = json.loads(mp.SUPPLEMENTAL.read_text())
    assert mp._killed(supp["candidates"][rc.CORVI])


# --- smoke preflight gate (Fix 2) ---------------------------------------------------------------

def unit(i, raw, ai):
    return {"index": i, "frame_or_window_span": f"f{i}", "raw_score": raw, "ai_positive_score": ai}


def ref_rows(shas, n_units):
    rows = []
    for k, s in enumerate(shas):
        units = [unit(i, 0.1 * (k + 1) + i / 7, -(0.1 * (k + 1) + i / 7)) for i in range(n_units)]
        rows.append({"sha256": s, "role": f"R{k}", "status": "SUCCESS", "unit_scores": units,
                     "video_score": units[0]["ai_positive_score"] if n_units == 1 else
                     sum(u["ai_positive_score"] for u in units) / n_units})
    return rows


@pytest.fixture
def smoke_env(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    clips = []
    for k in range(3):
        data = f"clip{k}".encode()
        (corpus / f"c{k}.mp4").parent.mkdir(parents=True, exist_ok=True)
        (corpus / f"c{k}.mp4").write_bytes(data)
        clips.append({"canonical_path": f"c{k}.mp4", "sha256": sha(data), "role": f"R{k}"})
    monkeypatch.setattr(rc, "smoke_clips", lambda *a: clips)
    shas = [c["sha256"] for c in clips]
    refs = {rc.D3: {"source": "d3 ref", "rows": ref_rows(shas, 1)},
            rc.CLIPDET: {"source": "clipdet ref", "rows": ref_rows(shas, 8)}}
    return corpus, refs, tmp_path / "work"


def fake_launch(rows_by_cid, peaks=None, calls=None):
    def launch(cmd, name, timeout_s):
        cid = cmd[cmd.index("--candidate") + 1]
        if calls is not None:
            calls.append(cid)
        return ({"results": copy.deepcopy(rows_by_cid[cid]),
                 "candidate_status": {"status": "RUNNABLE"},
                 "memory": {"peak_rss_mb": (peaks or {}).get(cid, 1000.0)},
                 "isolation": {"network_isolated": True}, "environment": {},
                 "model_load_s": 1.0}, None, 1.0)
    return launch


def run_smoke(smoke_env, rows, **kw):
    corpus, refs, work = smoke_env
    return rc.smoke_preflight(fake_launch(rows, **kw), corpus, "/profile", work,
                              image_check=lambda ref: rc.MAC_IMAGE_ID, refs=refs)


def test_bit_identical_smoke_passes(smoke_env):
    _, refs, work = smoke_env
    rec = run_smoke(smoke_env, {c: refs[c]["rows"] for c in rc.SCORED})
    assert rec["verdict"] == "PASS"
    assert all(rec["candidates"][c]["comparison"]["max_abs_diff"] == 0.0 for c in rc.SCORED)
    assert json.loads((work / rc.PREFLIGHT).read_text())["verdict"] == "PASS"


@pytest.mark.parametrize("field", ["video_score", "raw_score", "ai_positive_score"])
def test_one_ulp_difference_stops_everything(smoke_env, field):
    _, refs, work = smoke_env
    rows = {c: copy.deepcopy(refs[c]["rows"]) for c in rc.SCORED}
    target = rows[rc.D3][1] if field == "video_score" else rows[rc.D3][1]["unit_scores"][0]
    target[field] = math.nextafter(target[field], math.inf)
    calls = []
    with pytest.raises(rc.Refusal, match=rc.SMOKE_MISMATCH):
        run_smoke(smoke_env, rows, calls=calls)
    assert calls == [rc.D3]  # CLIPDET never launched, no other DEV clip scored
    assert json.loads((work / rc.PREFLIGHT).read_text())["verdict"].startswith(rc.SMOKE_MISMATCH)


@pytest.mark.parametrize("mutate", [
    lambda r: r[0].update(status="FAILED"),
    lambda r: r[0]["unit_scores"][0].update(frame_or_window_span="other"),
    lambda r: r.pop(),
    lambda r: r.reverse()])
def test_smoke_status_span_count_or_order_mismatch_stops(smoke_env, mutate):
    _, refs, _ = smoke_env
    rows = {c: copy.deepcopy(refs[c]["rows"]) for c in rc.SCORED}
    mutate(rows[rc.CLIPDET])
    with pytest.raises(rc.Refusal, match=rc.SMOKE_MISMATCH):
        run_smoke(smoke_env, rows)


def test_smoke_rss_breach_stops(smoke_env):
    _, refs, _ = smoke_env
    with pytest.raises(rc.Refusal, match=rc.SMOKE_MISMATCH):
        run_smoke(smoke_env, {c: refs[c]["rows"] for c in rc.SCORED}, peaks={rc.CLIPDET: 5600.0})


def test_smoke_refuses_wrong_image(smoke_env):
    corpus, refs, work = smoke_env
    with pytest.raises(rc.Refusal, match="is not"):
        rc.smoke_preflight(fake_launch({}), corpus, "/p", work, image_check=lambda r: "sha256:x",
                           refs=refs)


# --- resumable scoring --------------------------------------------------------------------------

def scored_rows(clips, status="SUCCESS"):
    return [{"sha256": c["sha256"], "role": "DEV", "status": status, "error_code": None,
             "error_detail": None, "unit_scores": [unit(0, 0.5, 0.5)], "video_score": 0.5,
             "runtime_s": 1.0, "metadata": {}, "memory_after_clip": {"peak_rss_mb": 900.0}}
            for c in clips]


def chunk_launch(status="SUCCESS", calls=None):
    def launch(cmd, name, timeout_s):
        clips = json.loads(cmd[cmd.index("--clips") + 1])
        if calls is not None:
            calls.append(len(clips))
        rows = [r for c in clips for r in scored_rows([c], status)]
        return ({"results": rows, "candidate_status": {"status": "RUNNABLE"},
                 "memory": {"peak_rss_mb": 1000.0}, "isolation": {}, "environment": {},
                 "model_load_s": 1.0}, None, 1.0)
    return launch


def pending(n):
    return [{"canonical_path": f"p{i}.mp4", "sha256": f"{i:064x}", "role": "DEV"} for i in range(n)]


def test_scoring_chunks_and_resumes_from_jsonl(tmp_path):
    calls = []
    res, chunks = rc.score_candidate(rc.D3, pending(40), chunk_launch(calls=calls), tmp_path,
                                     "/c", "/p", 0)
    assert calls == [19, 19, 2] and len(res) == 40 and len(chunks) == 3
    calls.clear()
    res, chunks = rc.score_candidate(rc.D3, pending(40), chunk_launch(calls=calls), tmp_path,
                                     "/c", "/p", 0)
    assert calls == [] and len(res) == 40  # nothing re-scored


def test_more_than_five_percent_failed_stops(tmp_path):
    with pytest.raises(rc.Refusal, match="FAILED"):
        rc.score_candidate(rc.CLIPDET, pending(8), chunk_launch("FAILED"), tmp_path, "/c", "/p", 0)


# --- sealing and lossless publication (Fix 4) ---------------------------------------------------

def small_payload():
    p = {"schema": "x", "cases": [{"sha256": "a" * 64, "source_cluster_id": "k",
                                   "source_collection_id": "col",
                                   "detectors": {rc.D3: {"status": "SUCCESS", "video_score": 0.25,
                                                         "unit_scores": [unit(0, 0.25, 0.25)]}}}],
         "note": f"mounted {FAKE_REPO}/scripts and {FAKE_HOME}/deepguard-corpus at 10.0.0.7"}
    p["scores_sha256"] = t2.canonical_sha256(p, key="scores_sha256")
    return p


def test_original_sealed_before_publication_and_copy_is_lossless(tmp_path):
    seals, out = tmp_path / "seals", tmp_path / "pub.json"
    check = rc.publish(rc.SCORES_NAME, small_payload(), seals, out, FAKE_HOME, FAKE_REPO)
    assert oct(os.stat(seals).st_mode & 0o777) == "0o700"
    assert oct(os.stat(seals / rc.SCORES_NAME).st_mode & 0o777) == "0o600"
    raw = (seals / rc.SCORES_NAME).read_bytes()
    assert rc.read_sums(seals)[rc.SCORES_NAME] == sha(raw)
    pub = json.loads(out.read_text())
    assert check["lossless"] and check["residual_sensitive"] == 0 and check["cases_checked"] == 1
    assert pub["scores_sha256"] == json.loads(raw)["scores_sha256"]
    assert pub["publication"]["original_file_sha256"] == sha(raw)
    assert FAKE_HOME not in out.read_text() and "10.0.0.7" not in out.read_text()


def test_tampered_or_leaky_publication_is_refused(tmp_path):
    seals = tmp_path / "seals"
    rc.publish(rc.SCORES_NAME, small_payload(), seals, tmp_path / "p.json", FAKE_HOME, FAKE_REPO)
    raw = (seals / rc.SCORES_NAME).read_bytes()
    pub = json.loads((tmp_path / "p.json").read_text())
    bad = copy.deepcopy(pub)
    bad["cases"][0]["detectors"][rc.D3]["video_score"] = 0.2500001
    bad["publication_sha256"] = t2.canonical_sha256(bad, key="publication_sha256")
    with pytest.raises(rc.Refusal, match="differs"):
        rc.verify_publication(raw, bad, "scores_sha256", FAKE_HOME, FAKE_REPO)
    leak = copy.deepcopy(pub)
    leak["contact"] = "someone@example.com"
    leak["publication_sha256"] = t2.canonical_sha256(leak, key="publication_sha256")
    with pytest.raises(rc.Refusal, match="residual sensitive"):
        rc.verify_publication(raw, leak, "scores_sha256", FAKE_HOME, FAKE_REPO)


def test_sealed_original_is_never_overwritten_with_different_content(tmp_path):
    rc.seal_original(rc.SCORES_NAME, small_payload(), tmp_path)
    other = small_payload()
    other["schema"] = "y"
    with pytest.raises(rc.Refusal, match="refusing to overwrite"):
        rc.seal_original(rc.SCORES_NAME, other, tmp_path)


# --- deterministic exploratory analysis (Fix 3) -------------------------------------------------

def synthetic_scores(dev):
    cases = []
    for r in sorted(dev, key=lambda r: r["sha256"]):
        h = int(r["sha256"][:8], 16) / 0xFFFFFFFF
        ai = r["ground_truth"] == t4.AI
        units = [unit(i, 0, h + (0.6 if ai else 0.0) + i / 100) for i in range(8)]
        d3 = {"status": "SUCCESS", "score": h + (0.4 if ai else 0), "video_score":
              h + (0.4 if ai else 0), "unit_scores": [unit(0, 0, h + (0.4 if ai else 0))],
              "runtime_s": 2.0}
        cd = {"status": "SUCCESS", "score": None, "unit_scores": units, "runtime_s": 9.0}
        cd["score"] = cd["video_score"] = rc.pool(units, "mean")
        cases.append(dict({k: r[k] for k in rc.CASE_KEYS}, detectors={
            rc.D3: d3, rc.CLIPDET: cd, rc.CORVI: dict(rc.CORVI_ENTRY)},
            media_metadata={"width": 1280, "height": 720, "fps": 24.0, "duration_s": 5.0}))
    ex = {cid: {"peak_rss_mb": 1000.0, "rss_ceiling_mb": rc.RSS_CEILING_MB[cid],
                "within_ceiling": True, "containers": 9} for cid in rc.SCORED}
    p = {"schema": rc.SCHEMA_SCORES, "partition": "DEV", "eval_contract_id": rc.EVAL_CONTRACT_ID,
         "freeze": t4.freeze_identity(), "execution": ex, "cases": cases}
    p["scores_sha256"] = t2.canonical_sha256(p, key="scores_sha256")
    return p


@pytest.fixture(scope="module")
def analyzed():
    dev = rc.load_dev_partition()
    s = synthetic_scores(dev)
    raw = json.dumps(s).encode()
    r18 = json.loads(t4.SCORES.read_text())
    return rc.analyze(s, dev, r18, raw), (s, dev, r18, raw)


def test_metrics_carry_exploratory_labels_and_caveats(analyzed):
    m, _ = analyzed
    assert m["evaluation_stage"] == rc.EXPLORATORY and "NOT calibrated production" in \
        m["threshold_governance_notice"]
    ids = {c["id"] for c in m["dataset_governance_caveats"]}
    assert ids == {"AI_SINGLE_PUBLISHER_CONCENTRATION", "REAL_COLLECTION_CONCENTRATION",
                   "NO_HARD_NEGATIVES", "PARTITION_ISOLATION"}
    assert "72 DEV AI cases come from Rapidata" in m["dataset_governance_caveats"][0]["detail"]
    assert m["platform_lineage"]["equivalence_claimed"] is False
    for cid in rc.SCORED:
        ops = m["candidates"][cid]["fixed_fpr_operating_points"]
        assert [p["target_fpr"] for p in ops] == [0.0, 0.01, 0.05]
        assert all(p["label"] == rc.EXPLORATORY and p["end_to_end_ai_denominator"] == 72
                   for p in ops)
    assert m["val_loaded"] is False and m["locked_test_loaded"] is False


def test_corvi_is_not_evaluable(analyzed):
    m, _ = analyzed
    c = m["candidates"][rc.CORVI]
    assert c["status"] == rc.NOT_EVALUABLE and c["census"]["status_counts"] == {"NOT_RUNNABLE": 155}
    assert "discrimination" not in c


def test_cross_artifact_is_lineage_annotated(analyzed):
    m, _ = analyzed
    ca = m["cross_artifact_r18_t4"]
    assert "r19-mac-cpu-eval-v1 vs. frozen R18-T4 baseline" in ca["lineage_annotation"]
    assert ca["coverage_and_recall"][t4.FACE]["lineage"].startswith("B7")
    assert set(m["cohort"]["face_present"].values()) and m["cohort"]["cases"] == 155
    assert m["clipdet_frame_pooling"]["mean_equals_video_score"] is True


def test_analysis_is_deterministic(analyzed):
    m, args = analyzed
    assert rc.analyze(*args)["metrics_sha256"] == m["metrics_sha256"]


def test_analysis_refuses_wrong_contract_or_partition(analyzed):
    _, (s, dev, r18, raw) = analyzed
    for mutate in (lambda p: p.update(eval_contract_id="ubuntu-cuda"),
                   lambda p: p["cases"].pop()):
        bad = copy.deepcopy(s)
        mutate(bad)
        with pytest.raises(rc.Refusal):
            rc.analyze(bad, dev, r18, raw)

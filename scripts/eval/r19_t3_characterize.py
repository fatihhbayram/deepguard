"""R19-T3: exploratory DEV characterization of the R19 candidates under `r19-mac-cpu-eval-v1`.

    python3 -m scripts.eval.r19_t3_characterize verify-preflight  # seals + ai-shared + image IDs
    python3 -m scripts.eval.r19_t3_characterize restore-dev       # the 155 frozen DEV clips only
    python3 -m scripts.eval.r19_t3_characterize smoke-preflight   # 3-clip bit-identical gate (Fix 2)
    python3 -m scripts.eval.r19_t3_characterize score             # gate, then the other 152 clips
    python3 -m scripts.eval.r19_t3_characterize analyze           # pure metrics from sealed scores
    python3 -m scripts.eval.r19_t3_characterize report            # docs/ai report (untracked)
    python3 -m scripts.eval.r19_t3_characterize all               # the six above, in order

Applies `r19_t3_implementation_plan.md` (Rev 2, Architect D_T3_1-D_T3_3, Fixes 1-4) and decides
nothing beyond it.

**Separate contract (D_T3_1, Fix 1).** Scores come from the sealed R19-T2-MAC CPU worker
(`r19_t2_mac_pilot._worker`, unchanged) in `deepguard-r19-eval-mac-cpu:local` under
`--platform linux/arm64 --network none --cpus 8.0 --memory 6g --memory-swap 6g`. They are
`r19-mac-cpu-eval-v1` scores, NOT Ubuntu CUDA R19-T2 scores, and no equivalence is claimed.

**Memory (D_T3_2) and CORVI (D_T3_3, Option A).** D3 peak RSS <= 4000 MB, CLIPDET <= 5500 MB; a
breach stops the run. CORVI is never launched: its 155 DEV cases are NOT_RUNNABLE
(MEMORY_CAP_OOM_EXIT_137, carried from the sealed supplemental exit-137 evidence) and NOT_EVALUABLE.

**Smoke gate (Fix 2).** Before any other DEV clip, the 3 sealed smoke clips must reproduce the
sealed Mac Run-1 unit and video scores bit for bit (IEEE-754 `.hex()` equality); otherwise
SMOKE_PREFLIGHT_MISMATCH and nothing else is scored.

**Exploratory only (Fix 3).** Every DEV metric and fixed-FPR point is
EXPLORATORY_DEV_CHARACTERIZATION: not a production threshold, not general-population FPR evidence.
Only DEV is loaded; VAL and LOCKED_TEST are refused before the freeze is opened.

**Seal first, then publish (Fix 4).** The unredacted originals are sealed outside Git
(`~/deepguard-private-archive/r19-t3-original-seals/`, 0700/0600, SHA256SUMS) before redacted
publication copies are written to `scripts/eval/baselines/` and verified lossless.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t3_characterize` from the repo root
    sys.path.insert(0, str(_SCRIPTS))

from eval import r18_t3_freeze_split as t3  # noqa: E402
from eval import r18_t4_characterize as t4  # noqa: E402
from eval import r19_t1_admit as t1  # noqa: E402
from eval import r19_t2_integrate as t2  # noqa: E402
from eval import r19_t2_mac_pilot as mp  # noqa: E402

REPO = t2.REPO
TASK_ID = "R19-T3"
AUTHORITY = "r19_t3_implementation_plan.md (Rev 2, Architect D_T3_1-D_T3_3, Fixes 1-4)"
SCHEMA_SCORES = "r19-t3-dev-detector-scores-1"
SCHEMA_METRICS = "r19-t3-dev-characterization-metrics-1"

EVAL_CONTRACT_ID = "r19-mac-cpu-eval-v1"
MAC_IMAGE = mp.MAC_IMAGE
MAC_IMAGE_ID = "sha256:6baae5a5086d5b887f3f66a35d4a91b76498475063870e48171aec581392a725"
TEST_IMAGE = "deepguard-r19-eval-mac-cpu-test:local"
TEST_IMAGE_ID = "sha256:5b5e4c64430bec66aedf99a34d6376953c5fde7163488f7dc879f7f42706ba55"
MAC_MANIFEST_SHA256 = mp.SEALED_MAC_MANIFEST_SHA256
MAC_PARITY_SHA256 = mp.SEALED_PARITY_SHA256
SUPPLEMENTAL_SHA256 = "7480be2df41cd3696c41c4ad8391431f78c5c6a339258ada4e2a4956990aac3e"
DIAGNOSTIC_SHA256 = "052dafdc"  # prefix as given in the task packet
R18_T4_SCORES_FILE_SHA256 = "fa762dc3378cc9a3a3513a962bbb6b8f795edca4e84892fd6a12f37b93b675c1"
R18_T4_METRICS_FILE_SHA256 = "01711defed586bf94e36f61c4aa3107884d6740220264b3abe19a8d69ebb6e31"

D3, CLIPDET, CORVI = t2.D3, t2.CLIPDET, t2.CORVI
SCORED = (D3, CLIPDET)  # run order: D3 then CLIPDET; CORVI is never launched (Option A)
RSS_CEILING_MB = {D3: 4000.0, CLIPDET: 5500.0}
CORVI_CODE = "MEMORY_CAP_OOM_EXIT_137"
FAILED_LIMIT = 7  # > 5% of 155 unexpected FAILED stops the run
CHUNK = 19  # 152 = 8 chunks of 19 clips; one container per chunk, model loaded once per chunk
CONTAINER_TIMEOUT_S = 2 * 3600
DEV_AI, DEV_REAL = 72, 83

AI_SHARED = REPO.parent / "ai-shared"
AI_SHARED_VERIFY = AI_SHARED / "bin/ai-shared-verify.sh"
PROFILE = AI_SHARED / "models/profiles/deepguard-r19-cache"
CORPUS = Path.home() / "deepguard-corpus"
WORK = Path.home() / "deepguard-r19-t3-work"
SEALS = Path.home() / "deepguard-private-archive/r19-t3-original-seals"
BACKUP_TAR = mp.BACKUP_TAR
ARCHIVE_CORPUS = mp.ARCHIVE_HOME + "deepguard-corpus/"
SCORES_NAME = "r19_t3_dev_detector_scores.json"
METRICS_NAME = "r19_t3_dev_characterization_metrics.json"
SEAL_KEY = {SCORES_NAME: "scores_sha256", METRICS_NAME: "metrics_sha256"}
PUBLISHED = {SCORES_NAME: t2.BASELINES / SCORES_NAME, METRICS_NAME: t2.BASELINES / METRICS_NAME}
REPORT = REPO / "docs/ai/r19_t3_dev_characterization_report.md"
PREFLIGHT = "smoke_preflight.json"
PROBE_MARK = mp.RESULT_MARK  # so mp.run_container parses the probe output too

FACE, LIP = t4.FACE, t4.LIP  # frozen R18-T4 B7 and LipForensics
BASELINE_LABEL = {FACE: "B7 (face_manipulation, R18-T4)", LIP: "LipForensics (lip_forensics, R18-T4)"}
EXPLORATORY = "EXPLORATORY_DEV_CHARACTERIZATION"
NOT_EVALUABLE = "NOT_EVALUABLE"
SMOKE_MISMATCH = "SMOKE_PREFLIGHT_MISMATCH"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

THRESHOLD_NOTICE = (
    "All empirical fixed-FPR thresholds and TPR readings in R19-T3 are exploratory in-sample DEV "
    "characterization measurements. They are NOT calibrated production thresholds, must NOT be "
    "copied into production rulesets, and do NOT establish general-population FPR safety.")
PLATFORM_LINEAGE = {
    "eval_contract_id": EVAL_CONTRACT_ID,
    "runtime": "linux/arm64 CPU, ffmpeg 7.1.5, torch 2.13.0+cpu fp32 "
               f"({MAC_IMAGE} {MAC_IMAGE_ID}; r19_t2_mac_cpu_manifest.json {MAC_MANIFEST_SHA256})",
    "distinct_from": "the retired Ubuntu linux/amd64 CUDA R19-T2 runtime (torch 2.13.0+cu126; "
                     f"r19-t2-integration-manifest-1 {mp.R19_T2_MANIFEST_SHA256})",
    "cross_platform_parity": "R19-T2-MAC G_MAC_4_reference_parity is a recorded FAIL "
                             "(CROSS_PLATFORM_MISMATCH); preserved, not reinterpreted",
    "equivalence_claimed": False,
    "statement": "Cross-platform numerical equivalence between Ubuntu CUDA and Mac CPU is neither "
                 "assumed nor claimed; these are r19-mac-cpu-eval-v1 scores only.",
}
R18_T4_LINEAGE = (
    "cross-artifact DEV comparison (r19-mac-cpu-eval-v1 vs. frozen R18-T4 baseline): B7 and "
    "LipForensics scores are read from r18_t4_detector_scores.json (file sha256 "
    f"{R18_T4_SCORES_FILE_SHA256}), produced by the production api-worker detectors in R18-T4 on a "
    "different runtime; they were not re-run here and no platform equivalence is implied")
DATASET_CAVEATS = [
    {"id": "AI_SINGLE_PUBLISHER_CONCENTRATION",
     "detail": "All 72 DEV AI cases come from Rapidata preference collections (60 "
               "Rapidata/text-2-video-human-preferences-moonvalley-marey, 12 "
               "Rapidata/image-to-video-human-preference-seedance-1-pro). Strong DEV separation "
               "could partly reflect publisher/encoding-pipeline traits rather than generator "
               "detection in general."},
    {"id": "REAL_COLLECTION_CONCENTRATION",
     "detail": "The 83 DEV REAL cases are microsoft/VCD 37 (44.6%, video-only webcam), "
               "google/youtube-ugc 26 (31.3%), nasa/artemis-ii-r17-frozen 10 and "
               "r16-owner-pilot-2026-10-07 10."},
    {"id": "NO_HARD_NEGATIVES",
     "detail": "Targeted real-world hard negatives (social-media recompression, beauty/background "
               "filters, low light, motion blur, screen capture, VFX/CGI in real footage) are not "
               "represented; they belong to R19-T4."},
    {"id": "PARTITION_ISOLATION",
     "detail": "Only the 155 frozen DEV clips were restored, loaded and scored. VAL (60) and "
               "LOCKED_TEST (91, SEALED_UNSCORED) were never extracted, loaded or inspected."},
]
CASE_KEYS = ("sha256", "canonical_path", "split", "ground_truth", "generator_family",
             "generator_model", "source_cluster_id", "source_collection_id", "capture_domain",
             "face_present", "speech_talking_head")


class Refusal(mp.Refusal):
    """A stop condition: nothing further runs."""


# --- partition ----------------------------------------------------------------------------------

def load_dev_partition(freeze_path=t4.FREEZE, split=t3.DEV):
    """DEV records only; any other split is refused before the freeze is opened."""
    if split != t3.DEV:
        raise t4.PartitionViolationError(f"R19-T3 may load only DEV; {split!r} is refused")
    return t4.load_dev_partition(freeze_path, t3.DEV)


def smoke_clips(manifest_path=t2.MANIFEST):
    return json.loads(Path(manifest_path).read_text())["smoke_selection"]["clips"]


# --- verify-preflight ---------------------------------------------------------------------------

def file_sha(path):
    return t2.sha256_file(path)


def verify_seals():
    """Every R18 / R19-T1 / R19-T2 / R19-T2-MAC seal this task depends on, read only."""
    refs = mp.verify_references()
    _, par, original = mp.verify_original_pilot()
    supp = json.loads(mp.SUPPLEMENTAL.read_text())
    if not mp.seal_ok(supp, "supplemental_sha256") or supp["supplemental_sha256"] != \
            SUPPLEMENTAL_SHA256:
        raise Refusal("R19-T2-MAC supplemental results do not verify")
    diag = json.loads(mp.UBUNTU_DIAG.read_text())
    if not mp.seal_ok(diag, "diagnostic_sha256") or not diag["diagnostic_sha256"].startswith(
            DIAGNOSTIC_SHA256):
        raise Refusal("R19-T2-MAC Ubuntu frame-hash diagnostic does not verify")
    files = {t4.SCORES: R18_T4_SCORES_FILE_SHA256, t4.METRICS: R18_T4_METRICS_FILE_SHA256}
    for p, want in files.items():
        if file_sha(p) != want:
            raise Refusal(f"{Path(p).name} file sha256 differs from the task packet")
    if not mp._killed(supp["candidates"][CORVI]):
        raise Refusal("sealed CORVI evidence is not an exit-137 kill; Option A has no basis")
    return {"r18_r19_t2": refs, "mac_manifest_sha256": MAC_MANIFEST_SHA256,
            "mac_parity_sha256": par["mac_parity_sha256"],
            "mac_supplemental_sha256": SUPPLEMENTAL_SHA256,
            "mac_ubuntu_diagnostic_sha256": diag["diagnostic_sha256"],
            "r18_t4_detector_scores_file_sha256": R18_T4_SCORES_FILE_SHA256,
            "r18_t4_characterization_metrics_file_sha256": R18_T4_METRICS_FILE_SHA256,
            "original_pilot": original, "verified": True}


def verify_images(image_check=mp.image_id_of):
    got = {MAC_IMAGE: image_check(MAC_IMAGE), TEST_IMAGE: image_check(TEST_IMAGE)}
    want = {MAC_IMAGE: MAC_IMAGE_ID, TEST_IMAGE: TEST_IMAGE_ID}
    if got != want:
        raise Refusal(f"image IDs differ from the sealed contract: {got}")
    return got


def verify_ai_shared(run=mp._run):
    r = run([str(AI_SHARED_VERIFY)])
    lines = r.stdout.splitlines()
    ok = sum(ln.startswith("OK") for ln in lines)
    fail = sum(ln.startswith("FAIL") for ln in lines)
    if r.returncode or fail or not any("AI_SHARED_VERIFY: PASS" in ln for ln in lines):
        raise Refusal(f"ai-shared-verify.sh failed ({ok} OK / {fail} FAIL, exit {r.returncode})")
    return {"ok": ok, "fail": fail, "result": "PASS"}


def verify_preflight(run=mp._run, image_check=mp.image_id_of):
    return {"ai_shared_verify": verify_ai_shared(run), "seals": verify_seals(),
            "images": verify_images(image_check)}


# --- restore-dev --------------------------------------------------------------------------------

def restore_dev(tar_path=BACKUP_TAR, corpus=CORPUS, dev=None):
    """Stream only the frozen DEV clips out of the backup tar. Headers of other members are read
    by name only to skip them; their content is never extracted or opened."""
    dev = dev if dev is not None else load_dev_partition()
    pinned = {r["canonical_path"]: r["sha256"] for r in dev}
    if len(pinned) != len(dev) or any(r["split"] != t3.DEV for r in dev):
        raise Refusal("the restore allowlist is not exactly the DEV partition")
    corpus, tar_path = Path(corpus), Path(tar_path)
    corpus.mkdir(parents=True, exist_ok=True)
    foreign = [p for p in corpus.rglob("*") if p.is_file() and
               str(p.relative_to(corpus)) not in pinned]
    if foreign:
        raise Refusal(f"corpus holds files outside DEV: {[str(p) for p in foreign[:3]]}")
    todo = {rel for rel, sha in pinned.items() if not ((corpus / rel).is_file() and
                                                       file_sha(corpus / rel) == sha)}
    counts = {"already_present_verified": len(pinned) - len(todo), "written": 0}
    if todo:
        if not tar_path.is_file():
            raise Refusal(f"backup archive {tar_path} not found")
        with tarfile.open(tar_path, mode="r:") as tar:
            for m in tar:
                rel = m.name[len(ARCHIVE_CORPUS):] if m.name.startswith(ARCHIVE_CORPUS) else None
                if rel not in todo:
                    continue
                if not m.isreg():
                    raise Refusal(f"DEV member {m.name} is not a regular file")
                dest = mp.safe_destination(corpus, rel)
                if dest.exists():
                    raise Refusal(f"{dest} exists with different bytes; refusing to overwrite")
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_name(dest.name + ".r19t3.part")
                h = hashlib.sha256()
                with tar.extractfile(m) as src, open(part, "wb") as f:
                    for block in iter(lambda: src.read(1 << 22), b""):
                        h.update(block)
                        f.write(block)
                if h.hexdigest() != pinned[rel]:
                    part.unlink()
                    raise Refusal(f"PIN_MISMATCH_SHA256: {rel}")
                os.chmod(part, 0o644)
                part.replace(dest)
                todo.discard(rel)
                counts["written"] += 1
                if not todo:
                    break  # every DEV clip found: stop reading the archive
        if todo:
            raise Refusal(f"{len(todo)} DEV clips not found in the archive: {sorted(todo)[:3]}")
    return verify_corpus(corpus, pinned, counts)


def verify_corpus(corpus, pinned, counts=None):
    """All DEV files present with their frozen sha256 and nothing else in the corpus root."""
    corpus = Path(corpus)
    bad = [rel for rel, sha in sorted(pinned.items())
           if not (corpus / rel).is_file() or file_sha(corpus / rel) != sha]
    if bad:
        raise Refusal(f"{len(bad)} DEV files missing or failing sha256: {bad[:3]}")
    files = [str(p.relative_to(corpus)) for p in corpus.rglob("*") if p.is_file()]
    extra = sorted(set(files) - set(pinned))
    if extra:
        raise Refusal(f"corpus holds non-DEV files: {extra[:3]}")
    return {"dev_files_verified": len(pinned), "non_dev_files": 0, "counts": counts or {},
            "val_extracted": False, "locked_test_extracted": False}


# --- bit-identical smoke gate (Fix 2) -----------------------------------------------------------

def bit_identical(rows, ref_rows):
    """Per clip: SUCCESS, same units (index, span), and .hex()-equal raw / ai_positive / video."""
    ref = {r["sha256"]: r for r in ref_rows}
    out, worst, problems = [], 0.0, []
    if [r["sha256"] for r in rows] != [r["sha256"] for r in ref_rows]:
        problems.append("clip set or order differs from the reference")
    for m in rows:
        u, bad, diffs = ref.get(m["sha256"]), [], []
        if u is None:
            bad.append("clip absent from the reference")
        elif m["status"] != t2.SUCCESS or u["status"] != t2.SUCCESS:
            bad.append(f"status {m['status']} / reference {u['status']}")
        else:
            if len(m["unit_scores"]) != len(u["unit_scores"]):
                bad.append(f"{len(m['unit_scores'])} units vs {len(u['unit_scores'])}")
            for a, b in zip(m["unit_scores"], u["unit_scores"]):
                if (a["index"], a["frame_or_window_span"]) != (b["index"], b["frame_or_window_span"]):
                    bad.append(f"unit {b['index']} index/span differs")
                for k in ("raw_score", "ai_positive_score"):
                    diffs.append(abs(a[k] - b[k]))
                    if float(a[k]).hex() != float(b[k]).hex():
                        bad.append(f"unit {b['index']} {k} {a[k]!r} != {b[k]!r}")
            diffs.append(abs(m["video_score"] - u["video_score"]))
            if float(m["video_score"]).hex() != float(u["video_score"]).hex():
                bad.append(f"video_score {m['video_score']!r} != {u['video_score']!r}")
        d = max(diffs) if diffs else None
        worst = max(worst, d) if d is not None else worst
        out.append({"sha256": m["sha256"], "role": m.get("role"), "max_abs_diff": d,
                    "video_score": m.get("video_score"),
                    "reference_video_score": u.get("video_score") if u else None,
                    "bit_identical": not bad, "mismatches": bad})
        problems += [f"{m['sha256'][:12]}: {b}" for b in bad]
    ok = not problems and len(rows) == 3 and all(r["max_abs_diff"] == 0.0 for r in out)
    return {"clips": out, "max_abs_diff": worst, "bit_identical": ok, "mismatches": problems}


def sealed_references():
    par = json.loads(mp.PARITY.read_text())
    supp = json.loads(mp.SUPPLEMENTAL.read_text())
    return {D3: {"source": f"r19_t2_mac_smoke_parity.json run 1 ({MAC_PARITY_SHA256})",
                 "rows": par["candidates"][D3]["runs"]["1"]},
            CLIPDET: {"source": f"r19_t2_mac_supplemental_results.json run 1 "
                                f"({SUPPLEMENTAL_SHA256})",
                      "rows": supp["candidates"][CLIPDET]["runs"]["1"]}}


def command(cid, clips, name, corpus=CORPUS, cache=PROFILE):
    """The sealed Mac worker, unchanged, with the shared read-only profile as its cache."""
    return mp.docker_command(cid, 1, json.dumps(clips), name, corpus=corpus, cache=cache)


def command_prefix(cmd):
    return " ".join(cmd[:cmd.index(MAC_IMAGE) + 1])


def check_container(cid, got, err):
    """Stop on container error, non-runnable worker or RSS ceiling breach."""
    if got is None:
        raise Refusal(f"{cid}: container error ({err}); stopping")
    st = got.get("candidate_status") or {}
    if st.get("status") != "RUNNABLE":
        raise Refusal(f"{cid}: worker NOT_RUNNABLE {st.get('error_code')}: {st.get('error_detail')}")
    peak = (got.get("memory") or {}).get("peak_rss_mb")
    if peak is None or peak > RSS_CEILING_MB[cid]:
        raise Refusal(f"{cid}: peak RSS {peak} MB exceeds the {RSS_CEILING_MB[cid]} MB ceiling")
    if any(r["status"] == t2.NOT_RUNNABLE for r in got["results"]):
        raise Refusal(f"{cid}: NOT_RUNNABLE clip result")
    return peak


def write_private(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(t1.dumps(payload))
    return path


def smoke_preflight(launch=mp.run_container, corpus=CORPUS, cache=PROFILE, work=WORK,
                    image_check=mp.image_id_of, refs=None):
    """Fix 2: the 3 smoke clips per candidate must equal the sealed Mac Run 1 bit for bit."""
    if image_check(MAC_IMAGE) != MAC_IMAGE_ID:
        raise Refusal(f"{MAC_IMAGE} is not {MAC_IMAGE_ID}")
    clips = smoke_clips()
    for c in clips:
        if file_sha(Path(corpus) / c["canonical_path"]) != c["sha256"]:
            raise Refusal(f"smoke clip {c['sha256'][:12]} fails its sha256")
    refs = refs or sealed_references()
    record = {"gate": "R19-T3 Fix 2 smoke preflight", "eval_contract_id": EVAL_CONTRACT_ID,
              "image_id": MAC_IMAGE_ID, "clips": clips, "candidates": {}, "verdict": None}
    for cid in SCORED:
        name = f"r19t3-{cid.lower().replace('_', '-')}-smoke"
        cmd = command(cid, clips, name, corpus, cache)
        got, err, wall = launch(cmd, name, CONTAINER_TIMEOUT_S)
        entry = {"reference": refs[cid]["source"], "docker_command_prefix": command_prefix(cmd),
                 "container_wall_s": wall, "rss_ceiling_mb": RSS_CEILING_MB[cid]}
        record["candidates"][cid] = entry
        try:
            entry["peak_rss_mb"] = check_container(cid, got, err)
            cmp = bit_identical(got["results"], refs[cid]["rows"])
            entry.update(comparison=cmp, results=got["results"], isolation=got["isolation"],
                         environment=got["environment"], model_load_s=got["model_load_s"],
                         memory=got["memory"])
            if not cmp["bit_identical"]:
                raise Refusal(f"{cid}: {cmp['mismatches'][:3]} (max_abs_diff {cmp['max_abs_diff']})")
        except Refusal as e:
            record["verdict"] = f"{SMOKE_MISMATCH}: {e}"
            write_private(Path(work) / PREFLIGHT, record)
            raise Refusal(f"{SMOKE_MISMATCH}: {e}") from None
    record["verdict"] = "PASS"
    write_private(Path(work) / PREFLIGHT, record)
    return record


# --- score --------------------------------------------------------------------------------------

def read_jsonl(path):
    p = Path(path)
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def append_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def score_candidate(cid, pending, launch, work, corpus, cache, prior_failed):
    """Resumable: chunks of pending clips, one container each, append-only JSONL per candidate."""
    log = Path(work) / f"{cid}.jsonl"
    done = {r["sha256"] for r in read_jsonl(log) if r["kind"] == "result"}
    todo = [c for c in pending if c["sha256"] not in done]
    chunk_no = 1 + sum(r["kind"] == "chunk" for r in read_jsonl(log))
    failed = prior_failed + sum(r["kind"] == "result" and r["status"] == t2.FAILED
                                for r in read_jsonl(log))
    for i in range(0, len(todo), CHUNK):
        part = todo[i:i + CHUNK]
        name = f"r19t3-{cid.lower().replace('_', '-')}-c{chunk_no}"
        cmd = command(cid, part, name, corpus, cache)
        got, err, wall = launch(cmd, name, CONTAINER_TIMEOUT_S)
        info = {"kind": "chunk", "chunk": chunk_no, "clips": [c["sha256"] for c in part],
                "container_wall_s": wall, "docker_command_prefix": command_prefix(cmd),
                "error": err}
        try:
            info["peak_rss_mb"] = check_container(cid, got, err)
        except Refusal:
            append_jsonl(log, [info])
            raise
        info.update(isolation=got["isolation"], environment=got["environment"],
                    model_load_s=got["model_load_s"], memory=got["memory"])
        rows = [dict(r, kind="result", chunk=chunk_no) for r in got["results"]]
        append_jsonl(log, rows + [info])
        failed += sum(r["status"] == t2.FAILED for r in rows)
        if failed > FAILED_LIMIT:
            raise Refusal(f"{cid}: {failed} FAILED clips > {FAILED_LIMIT} (5%); stopping")
        chunk_no += 1
    entries = read_jsonl(log)
    return ([r for r in entries if r["kind"] == "result"],
            [r for r in entries if r["kind"] == "chunk"])


def probe_worker(clips, corpus_root=None):
    """In-container, model-free: ffprobe stream metadata for the strata breakdown."""
    corpus_root = Path(corpus_root or os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS))
    out = {"isolation": mp.check_mac_network_isolation(), "media": {},
           "ffprobe": mp._run(["ffprobe", "-version"]).stdout.splitlines()[0]}
    for c in clips:
        r = mp._run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=codec_name,width,height,avg_frame_rate:format=duration", "-of",
                     "json", str(corpus_root / c["canonical_path"])])
        j = json.loads(r.stdout or "{}")
        s = (j.get("streams") or [{}])[0]
        num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
        out["media"][c["sha256"]] = {
            "codec": s.get("codec_name"), "width": s.get("width"), "height": s.get("height"),
            "fps": round(int(num) / int(den), 3) if den and int(den) else None,
            "duration_s": float(j["format"]["duration"]) if j.get("format", {}).get("duration")
            else None}
    return out


def probe_media(dev, launch, corpus=CORPUS, cache=PROFILE):
    clips = [{"canonical_path": r["canonical_path"], "sha256": r["sha256"]} for r in dev]
    name = "r19t3-media-probe"
    cmd = mp.isolated_prefix(name, corpus=corpus, cache=cache) + [
        "-m", "scripts.eval.r19_t3_characterize", "_probe", "--clips", json.dumps(clips)]
    mp.assert_mac_isolated_command(cmd)
    got, err, _ = launch(cmd, name, CONTAINER_TIMEOUT_S)
    if got is None or set(got["media"]) != {r["sha256"] for r in dev}:
        raise Refusal(f"media probe failed: {err}")
    return got


def detector_entry(r, source):
    return {"status": r["status"], "error_code": r["error_code"], "error_detail": r["error_detail"],
            "score": r["video_score"], "video_score": r["video_score"],
            "unit_scores": r["unit_scores"], "runtime_s": r["runtime_s"],
            "rss_mb_after_clip": (r.get("memory_after_clip") or {}).get("peak_rss_mb"),
            "metadata": r["metadata"], "source": source}


CORVI_ENTRY = {
    "status": t2.NOT_RUNNABLE, "error_code": CORVI_CODE, "score": None, "video_score": None,
    "unit_scores": [], "runtime_s": None,
    "error_detail": "D_T3_3 Option A: not launched in R19-T3. Both sealed R19-T2-MAC supplemental "
                    "CORVI containers were killed (exit 137) under the unchanged 6 GB cap "
                    f"(r19_t2_mac_supplemental_results.json {SUPPLEMENTAL_SHA256}).",
    "source": "carried from sealed R19-T2-MAC supplemental evidence; no container launched"}


def assemble_scores(dev, preflight, results, chunks, probe, references):
    by = {cid: {r["sha256"]: r for r in results[cid]} for cid in SCORED}
    for cid in SCORED:
        for r in preflight["candidates"][cid]["results"]:
            by[cid][r["sha256"]] = dict(r, chunk="smoke_preflight")
        if set(by[cid]) != {r["sha256"] for r in dev}:
            raise Refusal(f"{cid}: scored clips are not exactly the 155 DEV clips")
    cases = []
    for rec in sorted(dev, key=lambda r: r["sha256"]):
        sha = rec["sha256"]
        dets = {cid: detector_entry(by[cid][sha], str(by[cid][sha]["chunk"])) for cid in SCORED}
        dets[CORVI] = dict(CORVI_ENTRY)
        cases.append(dict({k: rec[k] for k in CASE_KEYS}, detectors=dets,
                          media_metadata=probe["media"][sha]))
    execution = {}
    for cid in SCORED:
        pf = preflight["candidates"][cid]
        peaks = [pf["peak_rss_mb"]] + [c["peak_rss_mb"] for c in chunks[cid]]
        execution[cid] = {
            "containers": 1 + len(chunks[cid]), "peak_rss_mb": max(peaks),
            "rss_ceiling_mb": RSS_CEILING_MB[cid], "within_ceiling": max(peaks) <= RSS_CEILING_MB[cid],
            "smoke_preflight_container": {k: pf[k] for k in (
                "docker_command_prefix", "container_wall_s", "peak_rss_mb", "isolation",
                "environment", "model_load_s", "memory")},
            "chunks": chunks[cid]}
    payload = {
        "schema": SCHEMA_SCORES, "task_id": TASK_ID, "authority": AUTHORITY,
        "eval_contract_id": EVAL_CONTRACT_ID, "platform_lineage": PLATFORM_LINEAGE,
        "evaluation_stage": EXPLORATORY, "threshold_governance_notice": THRESHOLD_NOTICE,
        "eval_contract": {"image": MAC_IMAGE, "image_id": MAC_IMAGE_ID,
                          "mac_manifest_sha256": MAC_MANIFEST_SHA256,
                          "resource_flags": mp.RESOURCE_FLAGS, "worker": "r19_t2_mac_pilot._worker "
                          "(sealed, unchanged)", "cache_mount": f"{PROFILE}:{t2.CONTAINER_CACHE}:ro",
                          "rss_ceiling_mb": RSS_CEILING_MB, "failed_limit": FAILED_LIMIT,
                          "chunk_size": CHUNK},
        "partition": t3.DEV, "freeze": t4.freeze_identity(), "references": references,
        "smoke_preflight": {"verdict": preflight["verdict"], "candidates": {
            cid: {"reference": preflight["candidates"][cid]["reference"],
                  "comparison": preflight["candidates"][cid]["comparison"]} for cid in SCORED}},
        "corvi_option_a": {"candidate_id": CORVI, "decision": "D_T3_3 Option A",
                           "status": t2.NOT_RUNNABLE, "error_code": CORVI_CODE,
                           "container_launched": False, "metrics": NOT_EVALUABLE},
        "media_probe": {"ffprobe": probe["ffprobe"], "isolation": probe["isolation"]},
        "execution": execution, "cases": cases,
        "val_loaded": False, "locked_test_loaded": False,
        "production_ruleset": references["r18_r19_t2"]["production_ruleset"],
    }
    payload["scores_sha256"] = t2.canonical_sha256(payload, key="scores_sha256")
    return payload


def score(launch=mp.run_container, preflight=None, work=WORK, corpus=CORPUS, cache=PROFILE,
          seals=SEALS, references=None, out=None):
    references = references or verify_seals()
    dev = load_dev_partition()
    verify_corpus(corpus, {r["canonical_path"]: r["sha256"] for r in dev})
    preflight = preflight or smoke_preflight(launch, corpus, cache, work)
    if preflight["verdict"] != "PASS":
        raise Refusal(f"{SMOKE_MISMATCH}: preflight verdict {preflight['verdict']}")
    smoke = {c["sha256"] for c in preflight["clips"]}
    pending = [{"canonical_path": r["canonical_path"], "sha256": r["sha256"], "role": "DEV"}
               for r in sorted(dev, key=lambda r: r["sha256"]) if r["sha256"] not in smoke]
    results, chunks = {}, {}
    for cid in SCORED:
        smoke_failed = sum(r["status"] == t2.FAILED for r in preflight["candidates"][cid]["results"])
        results[cid], chunks[cid] = score_candidate(cid, pending, launch, work, corpus, cache,
                                                    smoke_failed)
    probe = probe_media(dev, launch, corpus, cache)
    payload = assemble_scores(dev, preflight, results, chunks, probe, references)
    publish(SCORES_NAME, payload, seals, out)
    return payload


# --- sealing and publication (Fix 4) ------------------------------------------------------------

def seal_original(name, payload, seals=SEALS):
    """Write the unredacted original (0600) into the 0700 archive and record it in SHA256SUMS."""
    seals = Path(seals)
    seals.mkdir(parents=True, exist_ok=True)
    os.chmod(seals, 0o700)
    raw = t1.dumps(payload).encode()
    dest = seals / name
    if dest.exists() and dest.read_bytes() != raw:
        raise Refusal(f"sealed original {name} exists with different content; refusing to overwrite")
    dest.write_bytes(raw)
    os.chmod(dest, 0o600)
    sums_path = seals / "SHA256SUMS"
    sums = read_sums(seals)
    sums[name] = t1.sha256_bytes(raw)
    sums_path.write_text("".join(f"{v}  {k}\n" for k, v in sorted(sums.items())))
    os.chmod(sums_path, 0o600)
    return raw


def read_sums(seals=SEALS):
    p = Path(seals) / "SHA256SUMS"
    return dict(reversed(ln.split()) for ln in p.read_text().splitlines() if ln.strip()) \
        if p.exists() else {}


def load_sealed(name, seals=SEALS):
    raw = (Path(seals) / name).read_bytes()
    if t1.sha256_bytes(raw) != read_sums(seals).get(name):
        raise Refusal(f"sealed original {name} differs from its SHA256SUMS entry")
    payload = json.loads(raw)
    if t2.canonical_sha256(payload, key=SEAL_KEY[name]) != payload[SEAL_KEY[name]]:
        raise Refusal(f"sealed original {name}: {SEAL_KEY[name]} does not verify")
    return raw, payload


def verify_publication(raw, pub, key, home=None, repo=None):
    """Publication seal, original provenance, 0 residual sensitive strings, lossless content."""
    orig = json.loads(raw)
    rules = mp.redaction_rules(home, repo)
    text = t1.dumps(pub)
    p = pub.get("publication") or {}
    problems = []
    if not mp.seal_ok(pub, key):
        problems.append("publication_sha256 / original seal does not verify")
    if p.get("original_file_sha256") != t1.sha256_bytes(raw) or pub.get(key) != orig[key]:
        problems.append("original hash provenance not preserved")
    left = mp.residual_sensitive(text, rules) + (["email"] if EMAIL.search(text) else []) + (
        ["/Users/ path"] if "/Users/" in text else [])
    if left:
        problems.append(f"residual sensitive strings: {left}")
    body = {k: v for k, v in pub.items() if k not in ("publication", "publication_sha256")}
    if body != mp.redact(orig, rules, {}):
        problems.append("content differs from the original beyond the redacted substrings")
    checked = 0
    for a, b in zip(orig.get("cases", []), pub.get("cases", [])):  # explicit score/join parity
        same = all(a[k] == b[k] for k in ("sha256", "source_cluster_id", "source_collection_id"))
        for cid, e in a["detectors"].items():
            f = b["detectors"][cid]
            same = same and all(e[k] == f[k] for k in ("status", "unit_scores", "video_score"))
        if not same:
            problems.append(f"case {a['sha256'][:12]} differs")
        checked += 1
    if problems:
        raise Refusal(f"publication copy failed verification: {problems}")
    return {"publication_sha256": pub["publication_sha256"], "original_seal": orig[key],
            "original_file_sha256": t1.sha256_bytes(raw), "cases_checked": checked,
            "residual_sensitive": 0, "lossless": True}


def publish(name, payload, seals=SEALS, out=None, home=None, repo=None):
    """Seal the original first, then write and verify the redacted publication copy."""
    seal_original(name, payload, seals)
    raw, _ = load_sealed(name, seals)
    pub = mp.publication_copy(raw, SEAL_KEY[name], home, repo)
    check = verify_publication(raw, pub, SEAL_KEY[name], home, repo)
    Path(out or PUBLISHED[name]).write_text(t1.dumps(pub))
    return check


# --- analyze (pure) -----------------------------------------------------------------------------

def rows_of(cases, det, keep=lambda c: True):
    return t4.usable_rows(cases, det, keep)


def census(cases, det):
    counts = Counter(c["detectors"][det]["status"] for c in cases)
    rows = rows_of(cases, det)
    ai = sum(r["y"] for r in rows)
    out = {"total_cases": len(cases), "status_counts": dict(sorted(counts.items())),
           "usable_ai": ai, "usable_real": len(rows) - ai,
           "coverage_ai": ai / DEV_AI, "coverage_real": (len(rows) - ai) / DEV_REAL,
           "non_success_reasons": [{"status": s, "error_code": e, "count": n} for (s, e), n in
                                   sorted(Counter((c["detectors"][det]["status"],
                                                   c["detectors"][det].get("error_code") or
                                                   c["detectors"][det].get("error_class"))
                                                  for c in cases if c["detectors"][det]["status"]
                                                  != t2.SUCCESS).items(), key=str)]}
    return out


def runtime_census(cases, det, execution):
    rt = [c["detectors"][det]["runtime_s"] for c in cases
          if c["detectors"][det].get("runtime_s") is not None]
    return {"clips_timed": len(rt), "total_s": round(sum(rt), 3),
            "mean_s": float(np.mean(rt)), "median_s": float(np.median(rt)),
            "p95_s": float(np.percentile(rt, 95)), "peak_rss_mb": execution["peak_rss_mb"],
            "rss_ceiling_mb": execution["rss_ceiling_mb"],
            "within_rss_ceiling": execution["within_ceiling"], "containers": execution["containers"]}


def operating_points(ai, real):
    ops = []
    for target in t4.TARGET_FPRS:
        p = t4.fixed_fpr_point(ai, real, target)
        p.update(end_to_end_ai_recall=p["true_positives"] / DEV_AI, end_to_end_ai_denominator=DEV_AI,
                 label=EXPLORATORY)
        ops.append(p)
    return ops


def thresholds_of(ops):
    return {f"fpr_{p['target_fpr']}": p["threshold"] for p in ops}


def ai_subgroups(cases, det, key, real, ths):
    groups = defaultdict(list)
    for c in cases:
        if c["ground_truth"] == t4.AI:
            groups[str(c[key])].append(c)
    out = {}
    for g, members in sorted(groups.items()):
        s = [c["detectors"][det]["score"] for c in members
             if c["detectors"][det]["status"] == t2.SUCCESS]
        out[g] = {"total": len(members), "usable": len(s),
                  "clusters": len({c["source_cluster_id"] for c in members}),
                  "distribution": t4.describe(s), "auroc_vs_all_usable_real": t4.auroc(s, real),
                  "recall_at_overall_threshold": {k: (sum(v >= t for v in s) / len(s) if s else None)
                                                  for k, t in ths.items()},
                  "end_to_end_recall_at_overall_threshold": {
                      k: sum(v >= t for v in s) / len(members) for k, t in ths.items()}}
    return out


def real_outliers(cases, det, n=10):
    real = [c for c in cases if c["ground_truth"] == t4.REAL and
            c["detectors"][det]["status"] == t2.SUCCESS]
    real.sort(key=lambda c: (-c["detectors"][det]["score"], c["sha256"]))
    return [{"sha256": c["sha256"], "score": c["detectors"][det]["score"],
             "source_collection_id": c["source_collection_id"], "capture_domain": c["capture_domain"],
             "source_cluster_id": c["source_cluster_id"], "face_present": c["face_present"]}
            for c in real[:n]]


def face_subgroups(cases, det, ths):
    out = {}
    for fv in (True, False):
        rows = rows_of(cases, det, keep=lambda c, fv=fv: c["face_present"] is fv)
        ai = [r["score"] for r in rows if r["y"] == 1]
        real = [r["score"] for r in rows if r["y"] == 0]
        e = {"usable_ai": len(ai), "usable_real": len(real)}
        if ai and real:
            e.update(distribution=t4.separation(ai, real), discrimination=t4.discrimination(rows, det),
                     subgroup_fixed_fpr_operating_points=[t4.fixed_fpr_point(ai, real, a)
                                                          for a in t4.TARGET_FPRS],
                     at_overall_thresholds={k: t4.fixed_threshold_point(ai, real, t)
                                            for k, t in ths.items()})
        out[str(fv).lower()] = e
    return out


def stratum(c, kind):
    m = c["media_metadata"]
    if kind == "resolution_short_side":
        s = min(m["width"] or 0, m["height"] or 0)
        return "<720" if s < 720 else "720-1079" if s < 1080 else ">=1080"
    if kind == "frame_rate":
        f = m["fps"] or 0
        return "<=25" if f <= 25.5 else "25.5-30.5" if f <= 30.5 else ">30.5"
    d = m["duration_s"] or 0
    return "<5s" if d < 5 else "5-10s" if d < 10 else ">=10s"


def strata(cases, det):
    out = {}
    for kind in ("resolution_short_side", "frame_rate", "duration"):
        groups = defaultdict(list)
        for c in cases:
            groups[stratum(c, kind)].append(c)
        out[kind] = {}
        for g, members in sorted(groups.items()):
            rows = rows_of(members, det)
            ai = [r["score"] for r in rows if r["y"] == 1]
            real = [r["score"] for r in rows if r["y"] == 0]
            out[kind][g] = {"total_ai": sum(c["ground_truth"] == t4.AI for c in members),
                            "total_real": sum(c["ground_truth"] == t4.REAL for c in members),
                            "usable_ai": len(ai), "usable_real": len(real),
                            "auroc": t4.auroc(ai, real), "ai_median": t4.describe(ai).get("median"),
                            "real_median": t4.describe(real).get("median")}
    return out


def candidate_metrics(cases, det, execution):
    rows = rows_of(cases, det)
    ai = [r["score"] for r in rows if r["y"] == 1]
    real = [r["score"] for r in rows if r["y"] == 0]
    out = {"census": census(cases, det), "runtime_and_memory": runtime_census(cases, det, execution)}
    if not ai or not real:
        out["status"] = "INSUFFICIENT_USABLE_SCORES"
        return out
    ops = operating_points(ai, real)
    ths = thresholds_of(ops)
    out.update(
        status="CHARACTERIZED", label=EXPLORATORY, distribution=t4.separation(ai, real),
        discrimination=t4.discrimination(rows, det), roc_curve=t4.roc_points(ai, real),
        fixed_fpr_operating_points=ops,
        subgroups={
            "generator_family": ai_subgroups(cases, det, "generator_family", real, ths),
            "ai_source_collection": ai_subgroups(cases, det, "source_collection_id", real, ths),
            "real_source_collection": t4.subgroup_real(cases, det, "source_collection_id", ai, ths),
            "real_capture_domain": t4.subgroup_real(cases, det, "capture_domain", ai, ths),
            "real_top10_outliers": real_outliers(cases, det),
            "face_present": face_subgroups(cases, det, ths),
            "media_strata": strata(cases, det)})
    return out


POOLINGS = ("mean", "median", "p90", "max", "top2_mean")


def pool(units, how):
    v = np.asarray([u["ai_positive_score"] for u in units], float)
    if how == "mean":
        return float(np.mean(v))
    if how == "median":
        return float(np.median(v))
    if how == "p90":
        return float(np.percentile(v, 90))
    if how == "max":
        return float(v.max())
    return float(np.sort(v)[-2:].mean())


def clipdet_pooling(cases):
    """Descriptive only: the frozen mean vs. exploratory poolings of the same 8 frame scores."""
    ok = [c for c in cases if c["detectors"][CLIPDET]["status"] == t2.SUCCESS]
    out = {"primary": "mean (frozen R19-T2 aggregation, = video_score)", "label": EXPLORATORY,
           "fitted_calibration": None, "frames_per_clip": sorted(
               {len(c["detectors"][CLIPDET]["unit_scores"]) for c in ok}),
           "mean_equals_video_score": all(
               pool(c["detectors"][CLIPDET]["unit_scores"], "mean") ==
               c["detectors"][CLIPDET]["video_score"] for c in ok), "poolings": {}}
    for how in POOLINGS:
        s = {c["sha256"]: (c["detectors"][CLIPDET]["video_score"] if how == "mean" else
                           pool(c["detectors"][CLIPDET]["unit_scores"], how)) for c in ok}
        ai = [s[c["sha256"]] for c in ok if c["ground_truth"] == t4.AI]
        real = [s[c["sha256"]] for c in ok if c["ground_truth"] == t4.REAL]
        out["poolings"][how] = {"auroc": t4.auroc(ai, real), "tpr_at_fpr": {
            str(a): t4.fixed_fpr_point(ai, real, a)["tpr_at_achievable_fpr"]
            for a in t4.TARGET_FPRS}}
    return out


def correlation(cases, a, b):
    from scipy.stats import pearsonr, spearmanr
    out = {}
    for name, truth in (("ai", t4.AI), ("real", t4.REAL)):
        pairs = [(c["detectors"][a]["score"], c["detectors"][b]["score"]) for c in cases
                 if c["ground_truth"] == truth and c["detectors"][a]["status"] == t2.SUCCESS and
                 c["detectors"][b]["status"] == t2.SUCCESS]
        x, y = [p[0] for p in pairs], [p[1] for p in pairs]
        ok = len(pairs) >= 3 and len(set(x)) > 1 and len(set(y)) > 1
        out[name] = {"n": len(pairs),
                     "spearman_rho": float(spearmanr(x, y)[0]) if ok else None,
                     "pearson_r": float(pearsonr(x, y)[0]) if ok else None}
    return out


def cross_artifact(cases):
    dets = (D3, CLIPDET, FACE, LIP)
    recall = {}
    for d in dets:
        rows = rows_of(cases, d)
        ai = [r["score"] for r in rows if r["y"] == 1]
        real = [r["score"] for r in rows if r["y"] == 0]
        e = {"usable_ai": len(ai), "usable_real": len(real), "coverage_ai": len(ai) / DEV_AI,
             "coverage_real": len(real) / DEV_REAL,
             "lineage": EVAL_CONTRACT_ID if d in SCORED else BASELINE_LABEL[d]}
        if ai and real:
            for a, key in ((0.0, "at_0_fp"), (0.01, "at_le_1pct_fpr")):
                p = t4.fixed_fpr_point(ai, real, a)
                e[key] = {"threshold": p["threshold"], "false_positives": p["false_positives"],
                          "true_positives": p["true_positives"],
                          "usable_ai_tpr": p["tpr_at_achievable_fpr"],
                          "end_to_end_ai_recall": p["true_positives"] / DEV_AI}
        recall[d] = e
    paired = {}
    for cid in SCORED:
        for base in (FACE, LIP):
            for scope, keep in (("all", lambda c: True), ("face_present_true",
                                                          lambda c: c["face_present"] is True),
                                ("face_present_false", lambda c: c["face_present"] is False)):
                paired[f"{cid}+{base}|{scope}"] = t4.paired_metrics(
                    [c for c in cases if keep(c)], (cid, base))
    corr = {}
    for i, a in enumerate(dets):
        for b in dets[i + 1:]:
            corr[f"{a}~{b}"] = correlation(cases, a, b)
    return {"lineage_annotation": R18_T4_LINEAGE, "label": EXPLORATORY,
            "coverage_and_recall": recall, "paired_delta_auroc": paired, "score_correlation": corr}


def join_r18_t4(cases, r18):
    """Read-only: add the frozen B7 / LipForensics entries to each case (by sha256)."""
    if r18.get("schema") != t4.SCHEMA_SCORES or r18.get("partition") != t3.DEV:
        raise Refusal("not the R18-T4 DEV scores file")
    by = {c["sha256"]: c for c in r18["cases"]}
    if set(by) != {c["sha256"] for c in cases}:
        raise Refusal("R18-T4 scores do not cover exactly the R19-T3 DEV cases")
    out = []
    for c in cases:
        dets = dict(c["detectors"])
        for d in (FACE, LIP):
            e = by[c["sha256"]]["detectors"][d]
            dets[d] = {"status": e["status"], "score": e.get("score"),
                       "error_class": e.get("error_class"), "lineage": BASELINE_LABEL[d]}
        out.append(dict(c, detectors=dets))
    return out


def analyze(scores, dev_records, r18, scores_raw):
    """Metrics as a pure function of the sealed scores, the DEV identity and frozen R18-T4."""
    if scores.get("schema") != SCHEMA_SCORES or scores.get("partition") != t3.DEV or \
            scores.get("eval_contract_id") != EVAL_CONTRACT_ID:
        raise Refusal("not an R19-T3 DEV scores file under r19-mac-cpu-eval-v1")
    frozen = {r["sha256"]: r for r in dev_records}
    if {c["sha256"] for c in scores["cases"]} != set(frozen) or len(scores["cases"]) != 155:
        raise Refusal("scores do not cover exactly the frozen DEV partition")
    for c in scores["cases"]:
        if any(c[k] != frozen[c["sha256"]][k] for k in CASE_KEYS):
            raise Refusal(f"case {c['sha256'][:12]} disagrees with the frozen DEV record")
        for d, e in c["detectors"].items():
            if (e["status"] == t2.SUCCESS) != (e.get("score") is not None):
                raise Refusal(f"{c['sha256'][:12]}/{d}: score without SUCCESS (or vice versa)")
    cases = join_r18_t4(sorted(scores["cases"], key=lambda c: c["sha256"]), r18)
    ai = [c for c in cases if c["ground_truth"] == t4.AI]
    per = {cid: candidate_metrics(cases, cid, scores["execution"][cid]) for cid in SCORED}
    per[CORVI] = {"status": NOT_EVALUABLE, "census": census(cases, CORVI),
                  "reason": f"D_T3_3 Option A: NOT_RUNNABLE ({CORVI_CODE}) on all 155 DEV cases"}
    payload = {
        "schema": SCHEMA_METRICS, "task_id": TASK_ID, "authority": AUTHORITY,
        "eval_contract_id": EVAL_CONTRACT_ID, "platform_lineage": PLATFORM_LINEAGE,
        "evaluation_stage": EXPLORATORY, "threshold_governance_notice": THRESHOLD_NOTICE,
        "dataset_governance_caveats": DATASET_CAVEATS, "partition": t3.DEV,
        "freeze": scores["freeze"],
        "inputs": {"scores_sha256": scores["scores_sha256"],
                   "scores_original_file_sha256": t1.sha256_bytes(scores_raw),
                   "r18_t4_detector_scores_file_sha256": R18_T4_SCORES_FILE_SHA256},
        "cohort": {"cases": len(cases), "ai": len(ai), "real": len(cases) - len(ai),
                   "clusters": len({c["source_cluster_id"] for c in cases}),
                   "generator_family": dict(sorted(Counter(str(c["generator_family"])
                                                           for c in ai).items())),
                   "source_collection": dict(sorted(Counter(
                       f"{c['ground_truth']}|{c['source_collection_id']}" for c in cases).items())),
                   "face_present": {f"{t}|{str(f).lower()}": n for (t, f), n in sorted(
                       Counter((c["ground_truth"], c["face_present"]) for c in cases).items())}},
        "method": {"seed": t4.SEED, "bootstrap_replicates": t4.N_BOOTSTRAP, "ci_level": t4.CI_LEVEL,
                   "bootstrap": "class-stratified source_cluster_id (r18_t4_characterize.bootstrap)",
                   "target_fprs": list(t4.TARGET_FPRS), "comparator": "score >= threshold",
                   "threshold_rule": "nextafter(sorted_desc(REAL)[k], inf), k = floor(target*N)",
                   "end_to_end_ai_recall": f"true positives / {DEV_AI} DEV AI cases",
                   "metric_population": "status == SUCCESS only", "fitted_calibration": None},
        "candidates": per, "clipdet_frame_pooling": clipdet_pooling(cases),
        "cross_artifact_r18_t4": cross_artifact(cases),
        "val_loaded": False, "locked_test_loaded": False,
    }
    payload["metrics_sha256"] = t2.canonical_sha256(payload, key="metrics_sha256")
    return payload


def run_analyze(seals=SEALS, out=None):
    raw, scores = load_sealed(SCORES_NAME, seals)
    r18_raw = t4.SCORES.read_bytes()
    if t1.sha256_bytes(r18_raw) != R18_T4_SCORES_FILE_SHA256:
        raise Refusal("R18-T4 scores file sha256 differs from the task packet")
    metrics = analyze(scores, load_dev_partition(), json.loads(r18_raw), raw)
    check = publish(METRICS_NAME, metrics, seals, out)
    return metrics, check


# --- report -------------------------------------------------------------------------------------

def _f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def _ci(d, key):
    b = (d or {}).get("bootstrap") or {}
    iv = b.get("intervals", {}).get(key)
    return f"[{_f(iv[0])}, {_f(iv[1])}]" if iv else "—"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def render_report(m, s, pub, git):
    L = []
    a = L.append
    a("# R19-T3 — DEV Detector Characterization (`r19-mac-cpu-eval-v1`)\n")
    a(f"**Evaluation stage: `{EXPLORATORY}`.** {THRESHOLD_NOTICE}\n")
    a(f"**Platform lineage (Fix 1).** {PLATFORM_LINEAGE['statement']} "
      f"{PLATFORM_LINEAGE['cross_platform_parity']}.\n")
    a(f"Git: `{git}`. Freeze manifest `{m['freeze']['manifest_sha256']}`. Production ruleset "
      f"`{s['production_ruleset']}` (unchanged).\n")
    a("## Seals\n")
    L += table(["artifact", "original seal", "original file sha256", "publication_sha256"], [
        [n, f"`{pub[n]['original_seal']}`", f"`{pub[n]['original_file_sha256']}`",
         f"`{pub[n]['publication_sha256']}`"] for n in (SCORES_NAME, METRICS_NAME)])
    a("\nOriginals sealed first in `~/deepguard-private-archive/r19-t3-original-seals/` (0700/0600, "
      "SHA256SUMS); publication copies verified lossless (all scores, sha256 joins, cluster IDs, "
      "metrics, CIs) with 0 residual local paths, private IPs or emails.\n")
    a("## Smoke preflight gate (Fix 2)\n")
    rows = []
    for cid, e in s["smoke_preflight"]["candidates"].items():
        c = e["comparison"]
        rows.append([cid, e["reference"], c["max_abs_diff"], c["bit_identical"]])
    L += table(["candidate", "sealed reference", "max_abs_diff", "bit-identical"], rows)
    a(f"\nVerdict: **{s['smoke_preflight']['verdict']}** (IEEE-754 `.hex()` equality on every unit "
      "and video score) before any of the remaining 152 DEV clips was scored.\n")
    a("## Coverage, runtime and memory (D_T3_2, D_T3_3)\n")
    rows = []
    for cid, e in m["candidates"].items():
        cen = e["census"]
        rt = e.get("runtime_and_memory") or {}
        rows.append([cid, cen["status_counts"], f"{cen['usable_ai']}/72", f"{cen['usable_real']}/83",
                     _f(rt.get("mean_s"), 2), _f(rt.get("p95_s"), 2), _f(rt.get("total_s"), 1),
                     rt.get("peak_rss_mb", "—"), rt.get("rss_ceiling_mb", "—"),
                     e["status"]])
    L += table(["candidate", "status counts", "usable AI", "usable REAL", "mean s/clip",
                "p95 s/clip", "total s", "peak RSS MB", "ceiling MB", "metrics"], rows)
    a(f"\n`{CORVI}`: {m['candidates'][CORVI]['reason']}; no container launched, memory unchanged.\n")
    a("## Overall discrimination (exploratory, SUCCESS rows)\n")
    rows = []
    for cid in SCORED:
        d = m["candidates"][cid]["discrimination"]
        dist = m["candidates"][cid]["distribution"]
        rows.append([cid, _f(d["auroc"]), _ci(d, "auroc"), _f(d["auprc"]), _ci(d, "auprc"),
                     _f(d["auprc_prevalence_baseline"]), _f(dist["cohens_d"], 2),
                     _f(dist["wasserstein_distance"])])
    L += table(["candidate", "AUROC", "95% CI", "AUPRC", "95% CI", "prevalence", "Cohen's d",
                "Wasserstein"], rows)
    a("\nCIs: class-stratified source-cluster bootstrap, 1000 replicates, seed 20261021.\n")
    a("## Score distributions\n")
    rows = []
    for cid in SCORED:
        for cls in ("ai", "real"):
            q = m["candidates"][cid]["distribution"][cls]
            rows.append([cid, cls.upper()] + [_f(q.get(k)) for k in (
                "min", "p10", "q1", "median", "q3", "p90", "max", "mean", "std", "iqr")])
    L += table(["candidate", "class", "min", "p10", "q1", "median", "q3", "p90", "max", "mean",
                "std", "iqr"], rows)
    a(f"\n## Empirical low-FPR operating points (`{EXPLORATORY}`, not production thresholds)\n")
    rows = []
    for cid in SCORED:
        for p in m["candidates"][cid]["fixed_fpr_operating_points"]:
            rows.append([cid, p["target_fpr"], f"{p['threshold']:.6g}",
                         f"{p['false_positives']}/{p['usable_real_denominator']} "
                         f"(allowed {p['allowed_false_positives']})",
                         _f(p["achievable_empirical_fpr"]), _f(p["tpr_at_achievable_fpr"]),
                         f"{p['true_positives']}/72 = {_f(p['end_to_end_ai_recall'])}",
                         _f(p["interpolated_roc_tpr"])])
    L += table(["candidate", "target FPR", "threshold", "FP observed", "achievable FPR",
                "usable-AI TPR", "end-to-end AI recall", "interp. ROC TPR"], rows)
    a("\n## Subgroups\n")
    for cid in SCORED:
        sg = m["candidates"][cid]["subgroups"]
        a(f"### {cid} — AI generator family\n")
        L += table(["family", "usable/total", "median", "iqr", "min", "max", "AUROC vs REAL",
                    "recall @0", "@0.01", "@0.05"], [
            [g, f"{e['usable']}/{e['total']}", _f(e["distribution"].get("median")),
             _f(e["distribution"].get("iqr")), _f(e["distribution"].get("min")),
             _f(e["distribution"].get("max")), _f(e["auroc_vs_all_usable_real"])] +
            [_f(e["recall_at_overall_threshold"][k]) for k in ("fpr_0.0", "fpr_0.01", "fpr_0.05")]
            for g, e in sg["generator_family"].items()])
        a(f"\n### {cid} — REAL source collection / capture domain\n")
        rows = []
        for kind in ("real_source_collection", "real_capture_domain"):
            for g, e in sg[kind].items():
                rows.append([kind.replace("real_", ""), g, f"{e['usable']}/{e['total']}",
                             _f(e["distribution"].get("median")), _f(e["distribution"].get("p90")),
                             _f(e["distribution"].get("max")),
                             e["false_positives_at"]["fpr_0.01"], e["false_positives_at"]["fpr_0.05"]])
        L += table(["by", "group", "usable/total", "median", "p90", "max", "FP @0.01", "FP @0.05"],
                   rows)
        a(f"\nTop-10 highest-scoring REAL cases ({cid}):\n")
        L += table(["sha256", "score", "collection", "capture domain", "face"], [
            [f"`{o['sha256'][:12]}`", _f(o["score"], 4), o["source_collection_id"],
             o["capture_domain"], o["face_present"]] for o in sg["real_top10_outliers"]])
        a(f"\n### {cid} — face presence (subgroup-own thresholds)\n")
        rows = []
        for fv, e in sg["face_present"].items():
            d = e.get("discrimination") or {}
            ops = e.get("subgroup_fixed_fpr_operating_points") or []
            rows.append([fv, e["usable_ai"], e["usable_real"], _f(d.get("auroc")),
                         _ci(d, "auroc"), _f(d.get("auprc")), _ci(d, "auprc")] +
                        [_f(p["tpr_at_achievable_fpr"]) for p in ops])
        L += table(["face_present", "AI", "REAL", "AUROC", "CI", "AUPRC", "CI", "TPR @0", "@0.01",
                    "@0.05"], rows)
        a(f"\n### {cid} — media strata\n")
        rows = []
        for kind, groups in sg["media_strata"].items():
            for g, e in groups.items():
                rows.append([kind, g, f"{e['usable_ai']}/{e['total_ai']}",
                             f"{e['usable_real']}/{e['total_real']}", _f(e["auroc"]),
                             _f(e["ai_median"]), _f(e["real_median"])])
        L += table(["stratum", "group", "AI usable/total", "REAL usable/total", "AUROC",
                    "AI median", "REAL median"], rows)
        a("")
    a("## CLIPDET frame pooling (descriptive, no fitted calibration)\n")
    cp = m["clipdet_frame_pooling"]
    a(f"Frames per clip: {cp['frames_per_clip']}; recomputed mean equals sealed video_score: "
      f"{cp['mean_equals_video_score']}.\n")
    L += table(["pooling", "AUROC", "TPR @0", "@0.01", "@0.05"], [
        [h, _f(e["auroc"])] + [_f(e["tpr_at_fpr"][str(a_)]) for a_ in t4.TARGET_FPRS]
        for h, e in cp["poolings"].items()])
    ca = m["cross_artifact_r18_t4"]
    a("\n## Cross-artifact comparison vs. frozen R18-T4 (B7, LipForensics)\n")
    a(f"**Lineage:** {ca['lineage_annotation']}.\n")
    rows = []
    for d, e in ca["coverage_and_recall"].items():
        z, o = e.get("at_0_fp") or {}, e.get("at_le_1pct_fpr") or {}
        rows.append([d, e["lineage"], f"{e['usable_ai']}/72", f"{e['usable_real']}/83",
                     f"{z.get('true_positives', '—')}/72", _f(z.get("end_to_end_ai_recall")),
                     f"{o.get('true_positives', '—')}/72", _f(o.get("end_to_end_ai_recall"))])
    L += table(["detector", "lineage", "usable AI", "usable REAL", "TP @0 FP", "e2e recall @0 FP",
                "TP @<=1% FPR", "e2e recall @<=1%"], rows)
    a("\nPaired ΔAUROC on common SUCCESS cases (paired cluster bootstrap):\n")
    rows = []
    for k, e in ca["paired_delta_auroc"].items():
        pair, scope = k.split("|")
        if e.get("status") != "CHARACTERIZED":
            rows.append([pair, scope, e["usable_ai"], e["usable_real"], "—", "—", "—", "—"])
            continue
        a_, b_ = e["detectors"]
        diff = e["auroc"][a_] - e["auroc"][b_]
        iv = e["bootstrap"]["intervals"].get(f"auroc_diff.{a_}-{b_}")
        rows.append([pair, scope, e["usable_ai"], e["usable_real"], _f(e["auroc"][a_]),
                     _f(e["auroc"][b_]), _f(diff), f"[{_f(iv[0])}, {_f(iv[1])}]" if iv else "—"])
    L += table(["pair", "scope", "AI", "REAL", "AUROC cand.", "AUROC base", "ΔAUROC", "95% CI"],
               rows)
    a("\nScore correlation (common SUCCESS cases):\n")
    L += table(["pair", "AI n", "AI Spearman", "AI Pearson", "REAL n", "REAL Spearman",
                "REAL Pearson"], [
        [k, e["ai"]["n"], _f(e["ai"]["spearman_rho"]), _f(e["ai"]["pearson_r"]), e["real"]["n"],
         _f(e["real"]["spearman_rho"]), _f(e["real"]["pearson_r"])]
        for k, e in ca["score_correlation"].items()])
    a("\n## Observations for the D6 review (descriptive, from the sealed metrics)\n")
    for cid in SCORED:
        ms = m["candidates"][cid]["subgroups"]["media_strata"]
        for kind, groups in ms.items():
            only = [f"{g} (AI {e['total_ai']}, REAL {e['total_real']})" for g, e in groups.items()
                    if not (e["total_ai"] and e["total_real"])]
            if only and cid == SCORED[0]:
                a(f"- **Format confound ({kind}):** single-class strata {only}. AI and REAL differ "
                  "systematically in this media property, so DEV separation may partly track "
                  "format/encoding rather than synthesis.")
    a("- Single-window D3 is near chance on DEV and has 0/72 recall at <=5% FPR; CLIPDET separates "
      "strongly but under the Rapidata single-publisher and format confounds above.")
    a("\n## Dataset governance caveats (Fix 3)\n")
    for c in m["dataset_governance_caveats"]:
        a(f"- **{c['id']}** — {c['detail']}")
    a("\n## Cohort as frozen (repository wins over the task packet)\n")
    a(f"- Generator families: {m['cohort']['generator_family']}")
    a(f"- Face presence: {m['cohort']['face_present']}")
    a("- The plan text lists Runway 12 / Kling 13 / Luma 12 / Veo 8 and face-present 33 AI / 39 "
      "REAL; the frozen DEV records above differ (totals 72 AI / 83 REAL and 72 face-present / 83 "
      "faceless agree). The frozen records were used.\n")
    a("## STOP\n")
    a("No commit, no push. Awaiting Architect FINAL PASS and the R19-T3 Go/No-Go Review (D6).")
    return "\n".join(L) + "\n"


def report(seals=SEALS, out=REPORT):
    _, m = load_sealed(METRICS_NAME, seals)
    _, s = load_sealed(SCORES_NAME, seals)
    pub = {}
    for name in (SCORES_NAME, METRICS_NAME):
        raw, _ = load_sealed(name, seals)
        pub[name] = verify_publication(raw, json.loads(PUBLISHED[name].read_text()), SEAL_KEY[name])
    git = mp._run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
    Path(out).write_text(render_report(m, s, pub, git))
    return out


# --- CLI ----------------------------------------------------------------------------------------

def cmd_verify(args):
    rec = verify_preflight()
    print(json.dumps({"ai_shared_verify": rec["ai_shared_verify"], "images": rec["images"],
                      "seals_verified": rec["seals"]["verified"]}, indent=1))
    return rec


def cmd_restore(args):
    rec = restore_dev(Path(args.archive))
    print(json.dumps(rec, indent=1))
    return rec


def cmd_smoke(args):
    rec = smoke_preflight()
    for cid, e in rec["candidates"].items():
        print(f"{cid}: max_abs_diff {e['comparison']['max_abs_diff']} bit_identical "
              f"{e['comparison']['bit_identical']} peak RSS {e['peak_rss_mb']} MB")
    print(f"smoke preflight {rec['verdict']}")
    return rec


def cmd_score(args, preflight=None):
    s = score(preflight=preflight)
    for cid, e in s["execution"].items():
        print(f"{cid}: {e['containers']} containers, peak RSS {e['peak_rss_mb']} MB "
              f"(ceiling {e['rss_ceiling_mb']})")
    print(f"scores sealed {s['scores_sha256']}")


def cmd_analyze(args):
    m, check = run_analyze()
    print(f"metrics sealed {m['metrics_sha256']}; publication {check['publication_sha256']}")


def cmd_report(args):
    print(f"wrote {Path(report()).relative_to(REPO)}")


def cmd_all(args):
    cmd_verify(args)
    cmd_restore(args)
    pre = cmd_smoke(args)
    cmd_score(args, preflight=pre)
    cmd_analyze(args)
    cmd_report(args)


def cmd_probe(args):
    print(PROBE_MARK + json.dumps(probe_worker(json.loads(args.clips)), sort_keys=True), flush=True)


def build_parser():
    p = argparse.ArgumentParser(prog="r19_t3_characterize", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("verify-preflight", cmd_verify), ("restore-dev", cmd_restore),
                     ("smoke-preflight", cmd_smoke), ("score", cmd_score),
                     ("analyze", cmd_analyze), ("report", cmd_report), ("all", cmd_all)):
        s = sub.add_parser(name)
        s.add_argument("--archive", default=str(BACKUP_TAR))
        s.set_defaults(fn=fn)
    pr = sub.add_parser("_probe")  # in-container, model-free media probe only
    pr.add_argument("--clips", required=True)
    pr.set_defaults(fn=cmd_probe)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except (t2.Refusal, t2.PartitionViolationError, t4.PartitionViolationError, t1.IntegrityError,
            t4.Refusal) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

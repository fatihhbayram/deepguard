"""R19-T1: detector landscape, reproducibility audit and deterministic admission gate.

    PYTHONPATH=scripts python3 scripts/eval/r19_t1_admit.py verify-r18-seals
    PYTHONPATH=scripts python3 scripts/eval/r19_t1_admit.py audit-candidates
    PYTHONPATH=scripts python3 scripts/eval/r19_t1_admit.py freeze-shortlist
    PYTHONPATH=scripts python3 scripts/eval/r19_t1_admit.py report
    PYTHONPATH=scripts python3 scripts/eval/r19_t1_admit.py all    # the four above, in order
    python3 -m scripts.eval.r19_t1_admit all                        # same, from the repo root

Applies `r19_t1_implementation_plan.md` (Architect R19 Structure PASS + R19-T1 Direction PASS,
rulings D1-D6) and decides nothing beyond it.

**No detector runs and no media is read.** T1 only audits published evidence (papers, pinned
repository commits, licence files and weight manifests, gathered on EVIDENCE_SURVEY_DATE and
frozen into CATALOG below). No weights are downloaded, no clip of `r18_eval_v1` is scored, and
LOCKED_TEST is never loaded: `load_partition` is never called. LOCKED_TEST counts come from the
freeze's own `split_summary`; hashing the freeze's record list is an integrity check only.

**R18 integrity first (G_T1_7).** Each frozen R18 artifact is verified twice: its file bytes
against the full SHA-256 of the blob committed at its closing commit (and at HEAD), and its
internal identity (the T3 freeze's `manifest_sha256`, the T5 registry/policy `seal.sha256`) by
R18-T6's own verifier. The two digest kinds are kept apart: `8197e024...` is the T3 freeze's
internal `manifest_sha256`, not the SHA-256 of the freeze JSON file. Any mismatch stops with an
IntegrityError and nothing is written; no frozen artifact is ever written.

**Production is read, not touched.** `RULES_VERSION_V5 == "r9-v5.0.0"` and the thresholds are
parsed from `git show HEAD:apps/api/app/risk_engine.py` with `ast` (R18-T4 introspection).

**Admission is mechanical.** G_T1_1..G_T1_5 are evaluated per candidate on its catalogued
evidence; malformed metadata is rejected, never repaired. The primary set is then chosen among
eligible candidates by a fixed, performance-blind rule (SELECTION_RULE) under the D1/D2/D3
quotas (G_T1_6). If no set satisfies every quota the outcome is ADMISSION_BLOCKED: quotas are
never relaxed and a shortlist is never forced. Admission establishes reproducibility and
eligibility only, never forensic detection performance.
"""

import argparse
import copy
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t1_admit` from the repo root
    sys.path.insert(0, str(_SCRIPTS))

from eval import r18_t4_characterize as t4  # noqa: E402
from eval import r18_t5_calibrate as t5  # noqa: E402
from eval import r18_t6_promote as t6  # noqa: E402

REPO = t4.REPO
SPECS = REPO / "scripts/eval/specs"
SHORTLIST = SPECS / "r19_t1_candidate_shortlist.json"
REPORT = REPO / "docs/ai/r19_t1_detector_landscape_report.md"
AUTHORITY = "r19_t1_implementation_plan.md (Architect R19 Structure PASS + R19-T1 Direction PASS)"
SCHEMA = "r19-t1-candidate-shortlist-1"
TASK_ID = "R19-T1"
EVIDENCE_SURVEY_DATE = "2026-11-21"  # when CATALOG's evidence was gathered; never the run clock

# --- R18 frozen evidence (G_T1_7) ---------------------------------------------------------------

# name -> (repo-relative path, full file-bytes SHA-256, closing commit that committed it).
# The digests are those of the blobs committed at the closing commits; verify_r18_seals
# re-derives them from git, so a value here cannot vouch for itself.
FROZEN = {
    "r18_t3_freeze": (
        "scripts/eval/specs/r18_t3_freeze.json",
        "7b1d7007c4892cca498269ef92eb95be7c6272f51520801df157ab846de7cd94",
        "5e755673193bfdca5734ba144a93a5b90395e46a"),
    "r18_t4_detector_scores": (
        "scripts/eval/baselines/r18_t4_detector_scores.json",
        "fa762dc3378cc9a3a3513a962bbb6b8f795edca4e84892fd6a12f37b93b675c1",
        "eb55fcb70e74b00a2dc337cc709195e5df640b34"),
    "r18_t4_characterization_metrics": (
        "scripts/eval/baselines/r18_t4_characterization_metrics.json",
        "01711defed586bf94e36f61c4aa3107884d6740220264b3abe19a8d69ebb6e31",
        "eb55fcb70e74b00a2dc337cc709195e5df640b34"),
    "r18_t5_candidate_registry": (
        "scripts/eval/specs/r18_t5_candidate_registry.json",
        "938e84c2b544b65792aa61cd952be17dcc8997ce926573fa37d176e307c97203",
        "81880af094dcee66b98e5eb7d38a93743be9ed0c"),
    "r18_t5_val_evaluation": (
        "scripts/eval/baselines/r18_t5_val_evaluation.json",
        "75c60b6621b22c58515d76448a9cbad3c2348698caf3985ed850c72d8502215d",
        "81880af094dcee66b98e5eb7d38a93743be9ed0c"),
    "r18_t6_promotion_decision": (
        "scripts/eval/specs/r18_t6_promotion_decision.json",
        "f30259fcbf4fd420e5ea2a9fe146ee4cd81ca8c1a90a7b8b1d9441bee476e753",
        "1ad6606dde8e103fd98a5482a1dc0254a447f60c"),
}
T3_MANIFEST_SHA256 = t6.EXPECTED_DIGESTS["r18_t3_freeze"]  # internal manifest_sha256 (8197e024...)
# The plan (§4.1) spells the T3 reference as this 64-hex value. Only its first 8 hex digits agree
# with the freeze's real manifest_sha256; it matches neither that nor the file bytes. It is kept
# as a recorded discrepancy, never used as a trust anchor (R18-T6 precedent: digests in PM plans
# must be checked against the committed artifact).
PLAN_T3_REFERENCE = "8197e02400bbd2fb0ebc6a62dc85be1bd0ffaa7dadbb2f2bc2e2f7f9fb89f3f8"
T6_SCHEMA = "r18-t6-promotion-decision-v1"
NO_PROMOTION = t6.NO_PROMOTION
SEALED_UNSCORED = t6.SEALED_UNSCORED
RULESET = t6.RULESET
LOCKED_TEST_CASES, LOCKED_TEST_CLUSTERS = 91, 74


class IntegrityError(t6.IntegrityError):
    """A frozen R18 artifact or the production ruleset failed verification: nothing is written."""


class Refusal(t5.Refusal):
    """A stop condition: nothing is written."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(commit, rel):
    """Raw bytes of `rel` as committed at `commit` (None when git cannot show it)."""
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def default_frozen_paths():
    return {name: REPO / rel for name, (rel, _, _) in FROZEN.items()}


def load_json_file(path, name):
    path = Path(path)
    if not path.is_file():
        raise IntegrityError(f"{name}: missing ({path})")
    raw = path.read_bytes()
    try:
        return raw, json.loads(raw)
    except ValueError as e:
        raise IntegrityError(f"{name}: not valid JSON ({e})") from None


def verify_r18_seals(paths=None, expected=None, blob=None, introspect=None):
    """The R18 baseline verification record, or IntegrityError. Reads only; writes nothing."""
    paths = {**default_frozen_paths(), **(paths or {})}
    expected = {**{n: v[1] for n, v in FROZEN.items()}, **(expected or {})}
    blob = blob or git_blob
    files, payloads = {}, {}
    for name, (rel, _, commit) in FROZEN.items():
        raw, payload = load_json_file(paths[name], name)
        got = sha256_bytes(raw)
        if got != expected[name]:
            raise IntegrityError(f"{name}: file sha256 {got} does not match the trusted {expected[name]}")
        for ref in (commit, "HEAD"):
            committed = blob(ref, rel)
            if committed is None:
                raise IntegrityError(f"{name}: cannot read the committed blob {ref}:{rel}")
            if sha256_bytes(committed) != got:
                raise IntegrityError(f"{name}: bytes differ from the blob committed at {ref}")
        files[name] = {"path": rel, "file_sha256": got, "anchor_commit": commit,
                       "matches_anchor_commit_blob": True, "matches_head_blob": True}
        payloads[name] = payload

    # Internal identities, by R18-T6's own verifier (manifest digest, seals, cross-links).
    t6_paths = {
        "r18_t3_freeze": paths["r18_t3_freeze"],
        "r18_t5_candidate_registry": paths["r18_t5_candidate_registry"],
        "r18_t5_selection_policy": t6.POLICY,
        "r18_t5_val_evaluation": paths["r18_t5_val_evaluation"],
        "r18_t5_challenger_spec": t6.SPEC,
    }
    try:
        _, internal = t6.verify_inputs(t6_paths)
    except t6.IntegrityError as e:
        raise IntegrityError(f"R18-T6 verifier: {e}") from None

    scores_sha = files["r18_t4_detector_scores"]["file_sha256"]
    links = [
        (payloads["r18_t5_candidate_registry"].get("inputs", {}).get("dev_scores_sha256"),
         "T5 registry -> T4 detector scores"),
        (payloads["r18_t4_characterization_metrics"].get("inputs", {}).get("scores_sha256"),
         "T4 metrics -> T4 detector scores"),
    ]
    for recorded, what in links:
        if recorded != scores_sha:
            raise IntegrityError(f"{what}: recorded {recorded} but the scores file is {scores_sha}")

    dec = payloads["r18_t6_promotion_decision"]
    if dec.get("$schema") != T6_SCHEMA:
        raise IntegrityError(f"r18_t6_promotion_decision: schema {dec.get('$schema')!r}")
    verdict = (dec.get("promotion_decision") or {}).get("verdict")
    if verdict != NO_PROMOTION:
        raise IntegrityError(f"r18_t6_promotion_decision: verdict {verdict!r}, not {NO_PROMOTION}")
    lt = dec.get("locked_test_status") or {}
    if lt.get("state") != SEALED_UNSCORED:
        raise IntegrityError(f"LOCKED_TEST state {lt.get('state')!r}, not {SEALED_UNSCORED}")
    if (lt.get("cases_preserved"), lt.get("clusters_preserved")) != (LOCKED_TEST_CASES,
                                                                      LOCKED_TEST_CLUSTERS):
        raise IntegrityError(f"LOCKED_TEST size {lt.get('cases_preserved')}/"
                             f"{lt.get('clusters_preserved')}, not 91/74")
    split = payloads["r18_t3_freeze"]["split_summary"]["LOCKED_TEST"]
    if (split["total_cases"], split["total_clusters"]) != (LOCKED_TEST_CASES, LOCKED_TEST_CLUSTERS):
        raise IntegrityError("freeze split_summary LOCKED_TEST size is not 91/74")
    recorded = dec.get("input_verifications") or {}
    for name, digest in t6.EXPECTED_DIGESTS.items():
        if recorded.get(f"{name}_sha256") != digest:
            raise IntegrityError(f"T6 decision recorded {name} {recorded.get(f'{name}_sha256')}, "
                                 f"expected {digest}")
    if (dec.get("promotion_decision") or {}).get("ruleset_in_force") != RULESET:
        raise IntegrityError("T6 decision ruleset_in_force is not r9-v5.0.0")

    try:
        production = t6.verify_production(introspect)
    except t6.IntegrityError as e:
        raise IntegrityError(f"production: {e}") from None
    return {
        "digest_kinds": {
            "file_sha256": "SHA-256 of the artifact's raw file bytes, equal to the blob committed "
                           "at its anchor commit and at HEAD",
            "r18_t3_manifest_sha256": "the T3 freeze's internal manifest_sha256 (records sorted by "
                                      "sha256, canonical JSON); NOT the freeze file's SHA-256",
            "r18_t5_seal_sha256": "the T5 registry/policy internal seal.sha256 (canonical JSON "
                                  "without 'seal')",
        },
        "frozen_files": files,
        "internal_digests": {
            "r18_t3_manifest_sha256": internal["r18_t3_freeze"],
            "r18_t5_candidate_registry_seal_sha256": internal["r18_t5_candidate_registry"],
            "r18_t5_selection_policy_seal_sha256": internal["r18_t5_selection_policy"],
            "r18_t5_val_evaluation_file_sha256": internal["r18_t5_val_evaluation"],
            "r18_t5_challenger_spec_file_sha256": internal["r18_t5_challenger_spec"],
        },
        "plan_reference_discrepancy": {
            "plan_section": "r19_t1_implementation_plan.md §4.1 (r18_t3_freeze.json)",
            "plan_value": PLAN_T3_REFERENCE,
            "matches_manifest_sha256": PLAN_T3_REFERENCE == internal["r18_t3_freeze"],
            "matches_file_sha256": PLAN_T3_REFERENCE == files["r18_t3_freeze"]["file_sha256"],
            "shared_prefix_with_manifest_sha256": PLAN_T3_REFERENCE[:8],
            "handling": "not used as a trust anchor; the committed artifact and the digest R18-T6 "
                        "recorded are authoritative",
        },
        "r18_t6_decision": {"verdict": verdict, "ruleset_in_force": RULESET},
        "locked_test_status": {"state": SEALED_UNSCORED, "cases_preserved": LOCKED_TEST_CASES,
                               "clusters_preserved": LOCKED_TEST_CLUSTERS,
                               "loaded_by_r19_t1": False},
        "production_status": production,
        "production_ruleset": RULESET,
        "G_T1_7_r18_frozen_evidence_integrity": True,
    }


# --- candidate taxonomy ---------------------------------------------------------------------------

FAMILIES = ("WAVELET_SPECTRAL_FORENSIC", "VIT_DINO_REPRESENTATION", "SPATIAL_FREQUENCY_DIFFUSION",
            "SPATIOTEMPORAL_VIDEO_ANOMALY", "TEMPORAL_CONSISTENCY_MOTION")
EXTERNAL_FAMILY = "EXTERNAL_REFERENCE_BASELINE"
LOCAL, CLOUD, EXTERNAL = "LOCAL_SELF_CONTAINED", "REPRODUCIBLE_CLOUD_GPU", "EXTERNAL_PROVIDER_API"
PROMOTABLE, RESEARCH, UNUSABLE = "PROMOTABLE_COMMERCIAL", "RESEARCH_EVAL_ONLY", "REJECTED_UNUSABLE"
GRANULARITIES = ("FRAME_LEVEL", "WINDOW_CLIP_LEVEL", "VIDEO_LEVEL")
DIGEST_KINDS = ("sha256", "md5", "none")
ADMITTED, SUPPLEMENTAL, REJECTED = "ADMITTED_PRIMARY", "SUPPLEMENTAL_REFERENCE", "REJECTED"
OUTCOME_ADMITTED, OUTCOME_BLOCKED = "SHORTLIST_ADMITTED", "ADMISSION_BLOCKED"
VRAM_LIMIT_MB = 5500

QUOTA_POLICY = {
    "min_admitted_primary": 2,
    "max_admitted_primary": 3,
    "max_reproducible_cloud_gpu": 1,
    "max_research_eval_only_license": 1,
    "max_external_provider_api_primary": 0,
    "min_promotable_commercial_primary": 1,
    "min_distinct_families": 2,
    "local_vram_limit_mb": VRAM_LIMIT_MB,
}
MIN_SURVEYED, MIN_SURVEYED_FAMILIES = 8, 5

GATES = ("G_T1_1_runnable_code_weights", "G_T1_2_dependency_hardware", "G_T1_3_license_policy",
         "G_T1_4_general_synthetic_relevance", "G_T1_5_deterministic_contract")
GATE_DEFINITIONS = {
    "G_T1_1_runnable_code_weights": "has_public_code AND runnable inference entrypoint AND "
        "has_downloadable_weights AND non-empty commit_or_tag AND non-empty weights_url_or_id "
        "(weights behind a manual access grant are not verifiable and fail)",
    "G_T1_2_dependency_hardware": "dependency_tier in {LOCAL_SELF_CONTAINED, REPRODUCIBLE_CLOUD_GPU};"
        " LOCAL needs estimated_vram_mb <= 5500 OR cpu_fallback_viable",
    "G_T1_3_license_policy": "license_tier in {PROMOTABLE_COMMERCIAL, RESEARCH_EVAL_ONLY}; "
        "PROMOTABLE_COMMERCIAL needs code AND weights commercially usable, each evaluated "
        "separately; RESEARCH_EVAL_ONLY is never promotion-track eligible",
    "G_T1_4_general_synthetic_relevance": "targets_general_synthetic AND supports_faceless_video "
        "(face-crop-only detectors fail)",
    "G_T1_5_deterministic_contract": "supports_deterministic_eval AND output_score_type == "
        "CONTINUOUS AND output_granularity in {FRAME_LEVEL, WINDOW_CLIP_LEVEL, VIDEO_LEVEL}",
    "G_T1_6_yagni_cap_family_diversity": "2 <= admitted primary <= 3 over >= 2 distinct families, "
        "with <= 1 REPRODUCIBLE_CLOUD_GPU, 0 EXTERNAL_PROVIDER_API, <= 1 RESEARCH_EVAL_ONLY and "
        ">= 1 PROMOTABLE_COMMERCIAL",
    "G_T1_7_r18_frozen_evidence_integrity": "every frozen R18 artifact matches its committed "
        "SHA-256 and internal digest; T6 verdict NO_PROMOTION; LOCKED_TEST SEALED_UNSCORED 91/74; "
        "production RULES_VERSION_V5 == r9-v5.0.0",
}

SELECTION_RULE = {
    "basis": "performance-blind: no detection score, AUROC or prior benchmark result enters the "
             "ranking (D4); every key is an engineering or licensing property",
    "rank_keys_in_order": [
        "K1 fits the local RTX A2000 GPU (estimated_vram_mb <= 5500) without relying on CPU "
        "fallback (D1 preference: a full DEV characterization must be runnable in T3)",
        "K2 license_tier PROMOTABLE_COMMERCIAL before RESEARCH_EVAL_ONLY (D2)",
        "K3 video-native (designed or trained on video) before image detectors applied per frame",
        "K4 weights pinned by sha256, then md5, then unpinned",
        "K5 lower estimated VRAM",
        "K6 candidate_id (lexicographic)",
    ],
    "objective": "among all 2- and 3-candidate sets of eligible candidates that satisfy every "
                 "quota, choose the one with the most distinct families, then the larger set, "
                 "then the lexicographically smallest sorted tuple of ranks",
    "reserve": "the best-ranked eligible PROMOTABLE_COMMERCIAL candidate not admitted",
}

REQUIRED = {
    "candidate_id": str, "display_name": str, "detector_family": str, "paper_reference": str,
    "paper_url": str, "source_repo_url": str, "commit_or_tag": str, "has_public_code": bool,
    "runnable_inference_entrypoint": str, "has_downloadable_weights": bool,
    "weights_availability": str, "weights_url_or_id": str, "weights_sha256_or_revision": str,
    "weights_digest_kind": str, "weights_documented_size": str, "code_license": str,
    "code_license_evidence": str, "code_commercial_use": bool, "weights_license": str,
    "weights_license_evidence": str, "weights_commercial_use": bool, "license_tier": str,
    "dependency_tier": str, "dependency_class": str, "hardware_feasibility": dict,
    "inference_contract": dict, "targets_general_synthetic": bool, "video_native": bool,
    "synthetic_video_relevance": str, "known_limitations": list, "evidence_refs": list,
    "supplemental_reference": bool,
}
REQUIRED_HW = {"estimated_vram_mb": int, "vram_estimate_basis": str, "cpu_fallback_viable": bool,
               "cpu_estimate": str}
REQUIRED_IC = {"input_requirements": str, "preprocessing": str, "output_score_type": str,
               "output_granularity": str, "score_orientation": str,
               "supports_faceless_video": bool, "supports_deterministic_eval": bool,
               "determinism_notes": str}


# --- the surveyed catalog (evidence gathered 2026-11-21 from primary sources) -------------------
# Every licence, commit, digest and size below was read from the repository at the pinned commit
# (GitHub API: tree, LICENSE file, README, releases, LFS pointers) or from the Hugging Face API /
# an HTTP HEAD; nothing was downloaded. VRAM figures are estimates unless the basis says observed.

def _c(**kw):
    kw.setdefault("supplemental_reference", False)
    return kw


CATALOG = [
    _c(candidate_id="CAND_D3_XCLIP16",
       display_name="D3 - Detection by Difference of Differences (training-free, X-CLIP-B/16)",
       detector_family="TEMPORAL_CONSISTENCY_MOTION",
       paper_reference="Zheng et al., 'D3: Training-Free AI-Generated Video Detection Using "
                       "Second-Order Features', ICCV 2025",
       paper_url="https://arxiv.org/abs/2508.00701",
       source_repo_url="https://github.com/Zig-HS/D3",
       commit_or_tag="c798fbc57fe0c4198d63a73732c2c0f9e4b4816c",
       has_public_code=True,
       runnable_inference_entrypoint="eval.py (models/D3_model.py returns the per-video std of "
                                     "second-order feature differences)",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (training-free: only the pretrained encoder)",
       weights_url_or_id="hf://microsoft/xclip-base-patch16@d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6",
       weights_sha256_or_revision="model.safetensors sha256 b5db836d57b7e22001cb2bab581719e910b4c5"
                                  "71d926fe839b5d07bc0ba2d03e",
       weights_digest_kind="sha256",
       weights_documented_size="779,789,644 bytes (model.safetensors, HF API)",
       code_license="MIT",
       code_license_evidence="LICENSE (1,069 B) at the pinned commit; GitHub spdx MIT; README "
                             "'released under the MIT License'",
       code_commercial_use=True,
       weights_license="MIT (microsoft/xclip-base-patch16 model card license field)",
       weights_license_evidence="HF API cardData.license == 'mit', not gated; D3 trains nothing, "
                                "so the encoder is the only weight artifact",
       weights_commercial_use=True,
       license_tier=PROMOTABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch 2.8, transformers 4.57, timm, albumentations, opencv; ffmpeg",
       hardware_feasibility={
           "estimated_vram_mb": 1500,
           "vram_estimate_basis": "ESTIMATE: ViT-B/16 (~0.2 B params fp32, ~0.8 GB) on 16 frames "
                                  "at 224x224, batch 1; not measured (T2 measures)",
           "cpu_fallback_viable": True,
           "cpu_estimate": "ESTIMATE: 16 ViT-B forwards per clip, seconds per clip on CPU"},
       inference_contract={
           "input_requirements": "8 fps frames of a 3 s window (upstream utils/video2frame.py), "
                                 "first 16 frames (8 if fewer than 16), >= 8 frames required",
           "preprocessing": "10% centre crop of the long side, resize 224x224, ImageNet "
                            "normalisation; upstream writes JPEG frames",
           "output_score_type": "CONTINUOUS",
           "output_granularity": "VIDEO_LEVEL",
           "score_orientation": "upstream eval.py labels real=0/AI=1 and computes AP of "
                                "(1 - label) against the std, i.e. HIGHER std = more likely REAL; "
                                "T2 must negate it into the AI-positive convention and record it",
           "supports_faceless_video": True,
           "supports_deterministic_eval": True,
           "determinism_notes": "no sampling in the model; upstream video2frame picks the 3 s "
                                "window start with an unseeded random.uniform -> T2 must fix the "
                                "window deterministically (e.g. start 0) and extract PNG, not JPEG"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Designed for full-scene AI video; evaluated by the authors on "
                                 "GenVideo (Sora, Gen2, MoonValley, ...), EvalCrafter, VideoPhy, "
                                 "VidProM. Temporal signal, independent of faces.",
       known_limitations=[
           "Training-free single statistic: no operating point or calibration is published",
           "Authors note it focuses on temporal artifacts and can struggle on some sequences",
           "Only a 3 s / 16-frame window is scored per video",
           "Score is sensitive to frame rate and window choice; T2 must freeze both",
       ],
       evidence_refs=[
           "https://github.com/Zig-HS/D3/tree/c798fbc57fe0c4198d63a73732c2c0f9e4b4816c",
           "https://huggingface.co/api/models/microsoft/xclip-base-patch16",
           "https://openaccess.thecvf.com/content/ICCV2025/html/Zheng_D3_Training-Free_AI-"
           "Generated_Video_Detection_Using_Second-Order_Features_ICCV_2025_paper.html",
       ]),
    _c(candidate_id="CAND_CLIPDET_LATENT10K_PLUS",
       display_name="ClipBased-SyntheticImageDetection clipdet_latent10k_plus (CLIP ViT-L/14 "
                    "CommonPool + linear)",
       detector_family="VIT_DINO_REPRESENTATION",
       paper_reference="Cozzolino et al., 'Raising the Bar of AI-generated Image Detection with "
                       "CLIP', CVPR Workshops 2024",
       paper_url="https://arxiv.org/abs/2312.00195",
       source_repo_url="https://github.com/grip-unina/ClipBased-SyntheticImageDetection",
       commit_or_tag="c76ef7f5e158c5aba9e55b8b94ab0079720d281e",
       has_public_code=True,
       runnable_inference_entrypoint="main.py --in_csv ... --out_csv ... (per-image LLR)",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (git LFS in the repo + HF backbone)",
       weights_url_or_id="git-lfs weights/clipdet_latent10k_plus/weights.pth @ c76ef7f5; backbone "
                         "hf://laion/CLIP-ViT-L-14-CommonPool.XL-s13B-b90K@d979a50bf428edbb14b32c"
                         "4dce7da2d49f7f46ed",
       weights_sha256_or_revision="head LFS oid sha256 1c9c9f48a47d975bde67e9924983aa4e4ccda96a15e"
                                  "7e983b6305f0c56d9ee18; backbone open_clip_pytorch_model.bin "
                                  "sha256 d7d0ab41ad7025f048eab0b27bc5b9a2f4fa32601be9835bde8ae5d"
                                  "aec9ea0d6",
       weights_digest_kind="sha256",
       weights_documented_size="head 5,155 bytes (LFS pointer); backbone 1,710,639,109 bytes",
       code_license="Apache-2.0",
       code_license_evidence="LICENSE.md (standard Apache-2.0 text) at the pinned commit; GitHub "
                             "spdx Apache-2.0; Apache headers in source (GRIP-UNINA 2024)",
       code_commercial_use=True,
       weights_license="Apache-2.0 (head, distributed in the repo under its LICENSE.md); MIT "
                       "(LAION backbone card license field)",
       weights_license_evidence="LICENSE.md carries no weights carve-out; LAION card at d979a50b "
                                "declares license: mit (146-byte card, no use restriction)",
       weights_commercial_use=True,
       license_tier=PROMOTABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch, timm>=0.9.10, open_clip, huggingface-hub>=0.23; Dockerfile "
                        "provided",
       hardware_feasibility={
           "estimated_vram_mb": 2600,
           "vram_estimate_basis": "ESTIMATE: ViT-L/14 visual tower (~0.3 B params fp32, ~1.2 GB) "
                                  "at 224x224; the project ran this checkpoint on the A2000 GPU "
                                  "in M4 (2026-09-21) without OOM; T2 measures",
           "cpu_fallback_viable": True,
           "cpu_estimate": "ESTIMATE: ~1 s per frame on CPU"},
       inference_contract={
           "input_requirements": "RGB frames (image detector); video must be decoded to frames",
           "preprocessing": "'Clip224' transform from the weights config (resize/crop to 224), "
                            "CLIP normalisation",
           "output_score_type": "CONTINUOUS",
           "output_granularity": "FRAME_LEVEL",
           "score_orientation": "LLR, positive = synthetic (README: 'If LLR>0 ... synthetic')",
           "supports_faceless_video": True,
           "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode linear probe, no sampling; the backbone is fetched by "
                                "an UNPINNED hf_hub_download -> T2 must pin revision d979a50b"},
       targets_general_synthetic=True,
       video_native=False,
       synthetic_video_relevance="Image detector trained on latent-diffusion images; applied per "
                                 "frame it scores any full-scene frame. Not trained on video.",
       known_limitations=[
           "Image-trained: no temporal evidence; video compression is out of its training domain",
           "Frame-to-video aggregation must be preregistered in T2/T3 (not part of upstream)",
           "Backbone download is unpinned upstream",
           "Same lab and repository as CAND_CORVI2023_RES50NODOWN (shared provenance)",
       ],
       evidence_refs=[
           "https://github.com/grip-unina/ClipBased-SyntheticImageDetection/tree/c76ef7f5e158c5aba9"
           "e55b8b94ab0079720d281e",
           "https://huggingface.co/api/models/laion/CLIP-ViT-L-14-CommonPool.XL-s13B-b90K",
       ]),
    _c(candidate_id="CAND_CORVI2023_RES50NODOWN",
       display_name="Corvi2023 (ResNet-50 without down-sampling, low-level forensic trace)",
       detector_family="SPATIAL_FREQUENCY_DIFFUSION",
       paper_reference="Corvi et al., 'On the detection of synthetic images generated by "
                       "diffusion models', ICASSP 2023",
       paper_url="https://arxiv.org/abs/2211.00680",
       source_repo_url="https://github.com/grip-unina/ClipBased-SyntheticImageDetection",
       commit_or_tag="c76ef7f5e158c5aba9e55b8b94ab0079720d281e",
       has_public_code=True,
       runnable_inference_entrypoint="main.py (models selected by weights/*/config.yaml)",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (git LFS in the repo)",
       weights_url_or_id="git-lfs weights/Corvi2023/weights.pth @ c76ef7f5",
       weights_sha256_or_revision="LFS oid sha256 0168451e84a2a35d0b141ad4f2e361a74efdd06eb8d1143"
                                  "4087f8a0bb6e3abad",
       weights_digest_kind="sha256",
       weights_documented_size="282,549,121 bytes (LFS pointer)",
       code_license="Apache-2.0",
       code_license_evidence="LICENSE.md (Apache-2.0) at the pinned commit",
       code_commercial_use=True,
       weights_license="Apache-2.0 (distributed in the repo under its LICENSE.md)",
       weights_license_evidence="LICENSE.md carries no weights carve-out",
       weights_commercial_use=True,
       license_tier=PROMOTABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch, timm (shared with clipdet)",
       hardware_feasibility={
           "estimated_vram_mb": 6000,
           "vram_estimate_basis": "OBSERVED in project M4 (2026-09-21): res50nodown at full "
                                  "resolution ran out of memory at ~5.7 GB on the A2000",
           "cpu_fallback_viable": True,
           "cpu_estimate": "OBSERVED in M4: median 52 s/frame, max 130 s/frame on CPU "
                           "(~14 min per 16-frame clip; ~36 CPU-hours for DEV 155)"},
       inference_contract={
           "input_requirements": "RGB frames at native resolution (patch_size null: no tiling)",
           "preprocessing": "ResNet normalisation, no resize",
           "output_score_type": "CONTINUOUS",
           "output_granularity": "FRAME_LEVEL",
           "score_orientation": "LLR, positive = synthetic",
           "supports_faceless_video": True,
           "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode CNN, no sampling; CPU path is slow but deterministic"},
       targets_general_synthetic=True,
       video_native=False,
       synthetic_video_relevance="Image detector of low-level diffusion traces; per-frame, "
                                 "content-agnostic. Not trained on video.",
       known_limitations=[
           "Does not fit the 6 GB GPU at full resolution; CPU only in practice",
           "Image-trained; video compression attenuates the low-level trace it relies on",
           "Shares lab and repository with CAND_CLIPDET_LATENT10K_PLUS",
       ],
       evidence_refs=[
           "https://github.com/grip-unina/ClipBased-SyntheticImageDetection/tree/c76ef7f5e158c5aba9"
           "e55b8b94ab0079720d281e/weights/Corvi2023",
       ]),
    _c(candidate_id="CAND_WAVEREP_DINOV2_G4",
       display_name="WaveRep - forensic-oriented wavelet augmentation, DINOv2 ViT-B/14 (G4 model)",
       detector_family="WAVELET_SPECTRAL_FORENSIC",
       paper_reference="Corvi, Cozzolino, Prashnani, De Mello, Nagano, Verdoliva, 'Seeing What "
                       "Matters: Generalizable AI-generated Video Detection with Forensic-Oriented "
                       "Augmentation', NeurIPS 2025",
       paper_url="https://arxiv.org/abs/2506.16802",
       source_repo_url="https://github.com/grip-unina/WaveRep-SyntheticVideoDetection",
       commit_or_tag="0fd6010759c14b572b7842a28fa9f85fe1ddd2fd",
       has_public_code=True,
       runnable_inference_entrypoint="demo/main_avideo.py --video_input ... --weights "
                                     "weights_dinov2_G4.ckpt (per-frame logits CSV)",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (grip.unina.it)",
       weights_url_or_id="https://www.grip.unina.it/download/prog/WaveRep_SynthVideoDet/"
                         "weights_dinov2_G4.ckpt",
       weights_sha256_or_revision="md5 8bf19e6f68a92bed600dd97fbed3f2cd (demo/README.md); no "
                                  "sha256 published; T2 must freeze a local sha256 at download",
       weights_digest_kind="md5",
       weights_documented_size="346,163,178 bytes (HTTP Content-Length, HEAD request only)",
       code_license="GRIP-UNINA custom licence: informational and nonprofit use only; "
                    "industrial or profit-oriented use prohibited (unusable here: Architect "
                    "R19-T1 ruling R1)",
       code_license_evidence="LICENSE.md (1,810 B) at the pinned commit: use 'only for "
                             "informational and nonprofit purposes; any unauthorized use ... for "
                             "industrial or profit-oriented activities is expressively "
                             "prohibited'; GitHub spdx NOASSERTION",
       code_commercial_use=False,
       weights_license="No separate weights licence; served by GRIP-UNINA alongside the "
                       "nonprofit-only software licence (read as covered by it)",
       weights_license_evidence="demo/README.md links the .ckpt without licence text; demo/ "
                                "carries the same LICENSE.md",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch>=2.0.1, timm>=1.0.12, opencv, scipy, pandas",
       hardware_feasibility={
           "estimated_vram_mb": 1800,
           "vram_estimate_basis": "ESTIMATE: ViT-B/14-reg4 (~86 M params, ~0.35 GB) at 504x504 "
                                  "(1,296 tokens), batch 1; not measured",
           "cpu_fallback_viable": True,
           "cpu_estimate": "ESTIMATE: a few seconds per frame on CPU"},
       inference_contract={
           "input_requirements": "video file decoded with OpenCV, every frame (optional --limit)",
           "preprocessing": "CenterCrop 504x504 at native resolution (no resize), ImageNet "
                            "normalisation",
           "output_score_type": "CONTINUOUS",
           "output_granularity": "FRAME_LEVEL",
           "score_orientation": "per-frame logit (LLR), positive = synthetic; upstream video "
                                "score = mean logit",
           "supports_faceless_video": True,
           "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode ViT, no sampling; timm 'pretrained=True' also pulls "
                                "the DINOv2 init (overwritten by the checkpoint) -> T2 must pin "
                                "or disable it"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Trained on AI video (G4: four open video generators) and "
                                 "evaluated by the authors on many unseen video generators; "
                                 "full-scene, face-independent.",
       known_limitations=[
           "The licence forbids use for 'industrial or profit-oriented activities' - broader than "
           "CC BY-NC; by Architect ruling R1 (R19-T1 PASS WITH FIXES) it is REJECTED_UNUSABLE for "
           "this project, including internal benchmarking",
           "Centre crop of 504 px at native resolution sees a resolution-dependent fraction of "
           "the frame (cf. the M4 UFD CenterCrop artefact)",
           "Weights pinned by md5 only upstream",
       ],
       evidence_refs=[
           "https://github.com/grip-unina/WaveRep-SyntheticVideoDetection/tree/0fd6010759c14b572b"
           "7842a28fa9f85fe1ddd2fd",
           "https://grip-unina.github.io/WaveRep-SyntheticVideoDetection",
       ]),
    _c(candidate_id="CAND_STALL_DINOV3",
       display_name="STALL - training-free spatial-temporal likelihoods (DINOv3 ViT-L/16)",
       detector_family="VIT_DINO_REPRESENTATION",
       paper_reference="Ben Hayun, Betser, Levi, Kassel, Gilboa, 'Training-free Detection of "
                       "Generated Videos via Spatial-Temporal Likelihoods', CVPR 2026",
       paper_url="https://arxiv.org/abs/2603.15026",
       source_repo_url="https://github.com/omerbenhayun/STALL",
       commit_or_tag="f6dbb617a08d522f42ac02341028da8c58e669d1",
       has_public_code=True,
       runnable_inference_entrypoint="eval.py (per-video spatial, temporal and fused scores)",
       has_downloadable_weights=False,
       weights_availability="GATED_MANUAL_APPROVAL (DINOv3 via Meta request form / HF gated=manual)",
       weights_url_or_id="hf://facebook/dinov3-vitl16-pretrain-lvd1689m@ea8dc2863c51be0a264bab8207"
                         "0e3e8836b02d51 (gated); calibration precomputed/stall_params_vatex_dino_"
                         "v3.npz in repo",
       weights_sha256_or_revision="filename hash suffix 8aa4cbdd only; content not inspectable "
                                  "without an access grant",
       weights_digest_kind="none",
       weights_documented_size="not documented",
       code_license="CC BY-NC 4.0",
       code_license_evidence="LICENSE.txt (19,346 B) at the pinned commit: 'Attribution-"
                             "NonCommercial 4.0 International'",
       code_commercial_use=False,
       weights_license="DINOv3 License (Meta custom, HF license: other, gated manual)",
       weights_license_evidence="HF API cardData.license == 'other', gated == 'manual'",
       weights_commercial_use=False,
       license_tier=RESEARCH,
       dependency_tier=LOCAL,
       dependency_class="pip + DINOv3 repo checkout; gated weights",
       hardware_feasibility={
           "estimated_vram_mb": 2500,
           "vram_estimate_basis": "ESTIMATE: ViT-L/16 (~0.3 B params) at 224, 16 frames at 8 fps",
           "cpu_fallback_viable": True,
           "cpu_estimate": "ESTIMATE: tens of seconds per clip"},
       inference_contract={
           "input_requirements": "2 s window at 8 fps (paper setup)",
           "preprocessing": "DINOv3 transform; whitening + VATEX percentile calibration",
           "output_score_type": "CONTINUOUS",
           "output_granularity": "VIDEO_LEVEL",
           "score_orientation": "higher = more likely REAL (README)",
           "supports_faceless_video": True,
           "supports_deterministic_eval": True,
           "determinism_notes": "training-free, fixed calibration file"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Designed for modern generators (ComGenVid incl. Sora, Veo 3); "
                                 "full-scene.",
       known_limitations=[
           "Encoder weights require a manual access grant: availability not verifiable in T1",
           "CC BY-NC code: research-only even if weights were obtained",
       ],
       evidence_refs=[
           "https://github.com/omerbenhayun/STALL/tree/f6dbb617a08d522f42ac02341028da8c58e669d1",
           "https://huggingface.co/api/models/facebook/dinov3-vitl16-pretrain-lvd1689m",
       ]),
    _c(candidate_id="CAND_UNIVFD_CLIP_VITL14",
       display_name="UnivFD / UniversalFakeDetect (OpenAI CLIP ViT-L/14 + linear)",
       detector_family="VIT_DINO_REPRESENTATION",
       paper_reference="Ojha, Li, Lee, 'Towards Universal Fake Image Detectors that Generalize "
                       "Across Generative Models', CVPR 2023",
       paper_url="https://arxiv.org/abs/2302.10174",
       source_repo_url="https://github.com/Yuheng-Li/UniversalFakeDetect",
       commit_or_tag="030495aea3300a8b54c0ec37ec7fe1dd7e63c619",
       has_public_code=True,
       runnable_inference_entrypoint="validate.py --arch=CLIP:ViT-L/14 --ckpt=pretrained_weights/"
                                     "fc_weights.pth",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (head in repo; backbone from openaipublic)",
       weights_url_or_id="pretrained_weights/fc_weights.pth @ 030495ae + OpenAI ViT-L-14.pt",
       weights_sha256_or_revision="backbone sha256 b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f"
                                  "7c2e0eca1737a03836 (embedded in the URL and verified by "
                                  "models/clip/clip.py); head = git blob at the pinned commit",
       weights_digest_kind="sha256",
       weights_documented_size="head 4,083 bytes; backbone not documented",
       code_license="MIT",
       code_license_evidence="LICENSE (1,091 B) at the pinned commit; GitHub spdx MIT",
       code_commercial_use=True,
       weights_license="head: MIT (in repo); backbone: UNRESOLVED - OpenAI CLIP weights carry no "
                       "licence grant",
       weights_license_evidence="HF openai/clip-vit-large-patch14 @ 32bd6428 has no license "
                                "field; card: 'Any deployed use case ... is currently out of "
                                "scope' (project R11-T9 finding, 2026-09-19)",
       weights_commercial_use=False,
       license_tier=RESEARCH,
       dependency_tier=LOCAL,
       dependency_class="pip: torch, vendored OpenAI clip package",
       hardware_feasibility={
           "estimated_vram_mb": 2200,
           "vram_estimate_basis": "ESTIMATE: ViT-L/14 at 224 fp32; ran on the A2000 in M4",
           "cpu_fallback_viable": True,
           "cpu_estimate": "ESTIMATE: ~1 s per frame"},
       inference_contract={
           "input_requirements": "RGB frames (image detector)",
           "preprocessing": "CenterCrop 224 without resize (upstream validate.py), CLIP "
                            "normalisation",
           "output_score_type": "CONTINUOUS",
           "output_granularity": "FRAME_LEVEL",
           "score_orientation": "sigmoid probability, higher = fake",
           "supports_faceless_video": True,
           "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode linear probe"},
       targets_general_synthetic=True,
       video_native=False,
       synthetic_video_relevance="Image detector trained on ProGAN; per frame.",
       known_limitations=[
           "Backbone weights licence unresolved -> research-only at best",
           "Image-trained on GAN images; CenterCrop-224-without-resize is resolution dependent "
           "(project M4 recorded this artefact)",
       ],
       evidence_refs=[
           "https://github.com/Yuheng-Li/UniversalFakeDetect/tree/030495aea3300a8b54c0ec37ec7fe1dd"
           "7e63c619",
           "https://huggingface.co/api/models/openai/clip-vit-large-patch14",
       ]),
    _c(candidate_id="CAND_AIGVDET_FLOW",
       display_name="AIGVDet - two-branch RGB + RAFT optical-flow ResNet-50",
       detector_family="TEMPORAL_CONSISTENCY_MOTION",
       paper_reference="Bai, Lin, Cao, 'AI-Generated Video Detection via Spatio-Temporal Anomaly "
                       "Learning', PRCV 2024",
       paper_url="https://arxiv.org/abs/2403.16638",
       source_repo_url="https://github.com/multimediaFor/AIGVDet",
       commit_or_tag="5e0d5dd7c5ecf96040608676a2965502ffed2555",
       has_public_code=True,
       runnable_inference_entrypoint="demo.py / test.py (spatial + optical-flow branch scores)",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (Google Drive folder, no digest)",
       weights_url_or_id="https://drive.google.com/drive/folders/18JO_YxOEqwJYfbVvy308XjoV-N6fE4yP"
                         " (+ RAFT weights on Google Drive)",
       weights_sha256_or_revision="none published",
       weights_digest_kind="none",
       weights_documented_size="not documented",
       code_license="Academic research only (README statement; no LICENSE file)",
       code_license_evidence="README '## License': 'The code and dataset is released only for "
                             "academic research. Commercial usage is strictly prohibited.'",
       code_commercial_use=False,
       weights_license="Academic research only (same README statement)",
       weights_license_evidence="no separate weights licence",
       weights_commercial_use=False,
       license_tier=RESEARCH,
       dependency_tier=LOCAL,
       dependency_class="pip + RAFT CUDA extension (alt_cuda_corr)",
       hardware_feasibility={
           "estimated_vram_mb": 3000,
           "vram_estimate_basis": "ESTIMATE: RAFT + two ResNet-50; demo.py supports --use_cpu",
           "cpu_fallback_viable": True,
           "cpu_estimate": "ESTIMATE: RAFT on CPU is slow (minutes per clip)"},
       inference_contract={
           "input_requirements": "extracted RGB frames + RAFT optical-flow images",
           "preprocessing": "frame extraction, RAFT flow rendering, ResNet-50 inputs",
           "output_score_type": "CONTINUOUS",
           "output_granularity": "VIDEO_LEVEL",
           "score_orientation": "fused probability, higher = AI",
           "supports_faceless_video": True,
           "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode CNNs; weights unpinned"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Video-trained (GVD: early T2V/I2V generators); full-scene.",
       known_limitations=[
           "Academic-only licence; weights on Google Drive without digest",
           "Trained on older generators",
       ],
       evidence_refs=[
           "https://github.com/multimediaFor/AIGVDet/tree/5e0d5dd7c5ecf96040608676a2965502ffed2555",
       ]),
    _c(candidate_id="CAND_NPR_RESNET50",
       display_name="NPR - Neighboring Pixel Relationships (ResNet-50)",
       detector_family="SPATIAL_FREQUENCY_DIFFUSION",
       paper_reference="Tan et al., 'Rethinking the Up-Sampling Operations in CNN-based "
                       "Generative Network for Generalizable Deepfake Detection', CVPR 2024",
       paper_url="https://arxiv.org/abs/2312.10461",
       source_repo_url="https://github.com/chuangchuangtan/NPR-DeepfakeDetection",
       commit_or_tag="781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a",
       has_public_code=True,
       runnable_inference_entrypoint="test.py with NPR.pth",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (in repo)",
       weights_url_or_id="NPR.pth @ 781ced3f",
       weights_sha256_or_revision="in-repo file, pinned only by the git (SHA-1) commit",
       weights_digest_kind="none",
       weights_documented_size="17,393,733 bytes",
       code_license="NONE (no licence file; all rights reserved by default)",
       code_license_evidence="repository tree at the pinned commit has no LICENSE; GitHub "
                             "license null; README contains no licence statement",
       code_commercial_use=False,
       weights_license="NONE",
       weights_license_evidence="no grant anywhere in the repository",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch",
       hardware_feasibility={
           "estimated_vram_mb": 1500, "vram_estimate_basis": "ESTIMATE: ResNet-50 at 224",
           "cpu_fallback_viable": True, "cpu_estimate": "ESTIMATE: < 1 s per frame"},
       inference_contract={
           "input_requirements": "RGB frames", "preprocessing": "resize/crop 224",
           "output_score_type": "CONTINUOUS", "output_granularity": "FRAME_LEVEL",
           "score_orientation": "probability, higher = fake",
           "supports_faceless_video": True, "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode CNN"},
       targets_general_synthetic=True,
       video_native=False,
       synthetic_video_relevance="Image detector of up-sampling artefacts; per frame.",
       known_limitations=["No licence grant: cannot be used at all without written permission"],
       evidence_refs=["https://github.com/chuangchuangtan/NPR-DeepfakeDetection/tree/781ced3f7ca2"
                      "cdc69ec9dd4ef27e8d0b3c07752a"]),
    _c(candidate_id="CAND_FREQNET",
       display_name="FreqNet - frequency-space learning",
       detector_family="WAVELET_SPECTRAL_FORENSIC",
       paper_reference="Tan et al., 'Frequency-Aware Deepfake Detection: Improving "
                       "Generalizability through Frequency Space Learning', AAAI 2024",
       paper_url="https://arxiv.org/abs/2403.07240",
       source_repo_url="https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection",
       commit_or_tag="2c6bd020cda1c0001e7a7d30ebd2dd5c55b5a8b6",
       has_public_code=True,
       runnable_inference_entrypoint="test.py with 4-classes-freqnet-v2.pth",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (in repo)",
       weights_url_or_id="4-classes-freqnet-v2.pth @ 2c6bd020",
       weights_sha256_or_revision="in-repo file, pinned only by the git (SHA-1) commit",
       weights_digest_kind="none",
       weights_documented_size="7,496,107 bytes",
       code_license="NONE (no licence file)",
       code_license_evidence="no LICENSE in the tree; GitHub license null; README silent",
       code_commercial_use=False,
       weights_license="NONE",
       weights_license_evidence="no grant anywhere in the repository",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch",
       hardware_feasibility={
           "estimated_vram_mb": 1000, "vram_estimate_basis": "ESTIMATE: small CNN at 224",
           "cpu_fallback_viable": True, "cpu_estimate": "ESTIMATE: < 1 s per frame"},
       inference_contract={
           "input_requirements": "RGB frames", "preprocessing": "resize/crop 224, FFT branch",
           "output_score_type": "CONTINUOUS", "output_granularity": "FRAME_LEVEL",
           "score_orientation": "probability, higher = fake",
           "supports_faceless_video": True, "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode CNN"},
       targets_general_synthetic=True,
       video_native=False,
       synthetic_video_relevance="Image detector (GAN-trained, 4 ProGAN classes); per frame.",
       known_limitations=["No licence grant", "GAN-trained image detector"],
       evidence_refs=["https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection/tree/2c6bd020"
                      "cda1c0001e7a7d30ebd2dd5c55b5a8b6"]),
    _c(candidate_id="CAND_AEROBLADE_LPIPS",
       display_name="AEROBLADE - training-free autoencoder reconstruction error (LPIPS)",
       detector_family="SPATIAL_FREQUENCY_DIFFUSION",
       paper_reference="Ricker, Lukovnikov, Fischer, 'AEROBLADE: Training-Free Detection of "
                       "Latent Diffusion Images Using Autoencoder Reconstruction Error', CVPR 2024",
       paper_url="https://arxiv.org/abs/2401.17879",
       source_repo_url="https://github.com/jonasricker/aeroblade",
       commit_or_tag="50fc2b22c929fdc481757adc4bc81bf98d36f9fc",
       has_public_code=True,
       runnable_inference_entrypoint="scripts/run_aeroblade.py",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (third-party SD1/SD2/Kandinsky VAEs + LPIPS)",
       weights_url_or_id="diffusers VAEs of CompVis SD1.1, SD2.1, Kandinsky 2.1 (unpinned)",
       weights_sha256_or_revision="not pinned upstream",
       weights_digest_kind="none",
       weights_documented_size="not documented",
       code_license="NONE (no licence file)",
       code_license_evidence="no LICENSE in the tree at the pinned commit; GitHub license null",
       code_commercial_use=False,
       weights_license="mixed third-party (CreativeML OpenRAIL-M / OpenRAIL++-M, Apache-2.0)",
       weights_license_evidence="each VAE carries its own model licence; not evaluated further "
                                "because the code has no grant",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: diffusers, lpips",
       hardware_feasibility={
           "estimated_vram_mb": 4000, "vram_estimate_basis": "ESTIMATE: SD VAE encode/decode at 512",
           "cpu_fallback_viable": True, "cpu_estimate": "ESTIMATE: tens of seconds per frame"},
       inference_contract={
           "input_requirements": "RGB frames, equal size per directory",
           "preprocessing": "VAE reconstruction per AE, LPIPS layer-2 distance",
           "output_score_type": "CONTINUOUS", "output_granularity": "FRAME_LEVEL",
           "score_orientation": "negative distance, higher = generated by a known AE",
           "supports_faceless_video": True, "supports_deterministic_eval": True,
           "determinism_notes": "deterministic VAE pass"},
       targets_general_synthetic=True,
       video_native=False,
       synthetic_video_relevance="Detects images from the specific LDM autoencoders it "
                                 "reconstructs with; commercial video generators use unpublished "
                                 "VAEs.",
       known_limitations=["No licence grant", "Tied to known image-LDM autoencoders"],
       evidence_refs=["https://github.com/jonasricker/aeroblade/tree/50fc2b22c929fdc481757adc4bc8"
                      "1bf98d36f9fc"]),
    _c(candidate_id="CAND_DEMAMBA_XCLIP",
       display_name="DeMamba (X-CLIP + Mamba spatiotemporal module)",
       detector_family="SPATIOTEMPORAL_VIDEO_ANOMALY",
       paper_reference="Chen et al., 'DeMamba: AI-Generated Video Detection on Million-Scale "
                       "GenVideo Benchmark', 2024",
       paper_url="https://arxiv.org/abs/2405.19707",
       source_repo_url="https://github.com/chenhaoxing/DeMamba",
       commit_or_tag="646db285f4b473b2678d9a9eeb836f781459fa99",
       has_public_code=True,
       runnable_inference_entrypoint="train.py only (no inference script with released weights)",
       has_downloadable_weights=False,
       weights_availability="NOT_RELEASED",
       weights_url_or_id="",
       weights_sha256_or_revision="",
       weights_digest_kind="none",
       weights_documented_size="n/a",
       code_license="Apache-2.0",
       code_license_evidence="LICENSE at the pinned commit; GitHub spdx Apache-2.0",
       code_commercial_use=True,
       weights_license="n/a (no checkpoint released: tree, README and releases checked)",
       weights_license_evidence="no checkpoint file, link or release asset",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch, mamba kernels",
       hardware_feasibility={
           "estimated_vram_mb": 4000, "vram_estimate_basis": "ESTIMATE",
           "cpu_fallback_viable": False, "cpu_estimate": "n/a"},
       inference_contract={
           "input_requirements": "8-frame clips", "preprocessing": "X-CLIP transform",
           "output_score_type": "CONTINUOUS", "output_granularity": "VIDEO_LEVEL",
           "score_orientation": "probability, higher = AI",
           "supports_faceless_video": True, "supports_deterministic_eval": True,
           "determinism_notes": "n/a without weights"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Designed for AI video (GenVideo).",
       known_limitations=["Would have to be trained by us (out of R19-T1/T2 scope)"],
       evidence_refs=["https://github.com/chenhaoxing/DeMamba/tree/646db285f4b473b2678d9a9eeb836f"
                      "781459fa99"]),
    _c(candidate_id="CAND_RESTRAV_DINOV2",
       display_name="ReStraV - perceptual straightening (DINOv2 ViT-S/14 trajectory + MLP)",
       detector_family="TEMPORAL_CONSISTENCY_MOTION",
       paper_reference="Interno et al., 'AI-Generated Video Detection via Perceptual "
                       "Straightening', NeurIPS 2025",
       paper_url="https://github.com/ChristianInterno/ReStraV",
       source_repo_url="https://github.com/ChristianInterno/ReStraV",
       commit_or_tag="c51ee5205002c345f59546f97c3c71747a4bfa14",
       has_public_code=True,
       runnable_inference_entrypoint="demo.py needs model.pt/mean.npy/std.npy/best_tau.npy that "
                                     "train.py produces",
       has_downloadable_weights=False,
       weights_availability="NOT_RELEASED (trained MLP head must be produced by train.py)",
       weights_url_or_id="",
       weights_sha256_or_revision="",
       weights_digest_kind="none",
       weights_documented_size="n/a",
       code_license="Apache-2.0",
       code_license_evidence="LICENSE at the pinned commit; GitHub spdx Apache-2.0",
       code_commercial_use=True,
       weights_license="n/a (head not released; DINOv2 backbone is Apache-2.0)",
       weights_license_evidence="tree has no model.pt; README says train.py saves it",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=LOCAL,
       dependency_class="pip: torch (torch.hub DINOv2, unpinned)",
       hardware_feasibility={
           "estimated_vram_mb": 1000, "vram_estimate_basis": "ESTIMATE: ViT-S/14",
           "cpu_fallback_viable": True, "cpu_estimate": "ESTIMATE: seconds per clip"},
       inference_contract={
           "input_requirements": "frame sequence", "preprocessing": "DINOv2 embeddings -> 21-D "
                                                                    "curvature features",
           "output_score_type": "CONTINUOUS", "output_granularity": "VIDEO_LEVEL",
           "score_orientation": "MLP probability, higher = AI",
           "supports_faceless_video": True, "supports_deterministic_eval": True,
           "determinism_notes": "n/a without the trained head"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Designed for AI video; full-scene.",
       known_limitations=["No released detector head; training it is out of T1/T2 scope"],
       evidence_refs=["https://github.com/ChristianInterno/ReStraV/tree/c51ee5205002c345f59546f97c"
                      "3c71747a4bfa14"]),
    _c(candidate_id="CAND_MMDET_LLAVA",
       display_name="MM-Det - multi-modal forgery representation (LLaVA-1.5-7B + hybrid ViT)",
       detector_family="SPATIOTEMPORAL_VIDEO_ANOMALY",
       paper_reference="Song et al., 'On Learning Multi-Modal Forgery Representation for "
                       "Diffusion Generated Video Detection', NeurIPS 2024",
       paper_url="https://arxiv.org/abs/2410.23623",
       source_repo_url="https://github.com/SparkleXFantasy/MM-Det",
       commit_or_tag="5386f817bee109ce4d43312e44d6f510484342b8",
       has_public_code=True,
       runnable_inference_entrypoint="test.py with weights/MM-Det/current_model.pth + LMM",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (HF LMM + Google Drive detector)",
       weights_url_or_id="hf://sparklexfantasy/llava-7b-1.5-rfrd@7529afa76b09557ddced72125eddccf6f"
                         "a3857d8 + Google Drive current_model.pth",
       weights_sha256_or_revision="HF revision for the LMM; Drive file unpinned",
       weights_digest_kind="none",
       weights_documented_size="not documented (7 B-parameter LMM)",
       code_license="Apache-2.0",
       code_license_evidence="LICENSE at the pinned commit; GitHub spdx Apache-2.0",
       code_commercial_use=True,
       weights_license="UNKNOWN (HF card license: unknown; derivative of LLaVA-1.5 / Vicuna)",
       weights_license_evidence="HF API cardData.license == 'unknown'",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=CLOUD,
       dependency_class="LLaVA stack; > 14 GB VRAM",
       hardware_feasibility={
           "estimated_vram_mb": 16000,
           "vram_estimate_basis": "ESTIMATE: 7 B LMM fp16 alone needs ~14 GB",
           "cpu_fallback_viable": False, "cpu_estimate": "not viable"},
       inference_contract={
           "input_requirements": "video frames + LMM prompts",
           "preprocessing": "reconstruction + MM representation caching",
           "output_score_type": "CONTINUOUS", "output_granularity": "VIDEO_LEVEL",
           "score_orientation": "probability, higher = AI",
           "supports_faceless_video": True, "supports_deterministic_eval": True,
           "determinism_notes": "greedy LMM decoding needed"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Designed for diffusion-generated video (DVF benchmark).",
       known_limitations=["LMM weights licence unknown", "Needs a > 6 GB cloud GPU"],
       evidence_refs=["https://github.com/SparkleXFantasy/MM-Det/tree/5386f817bee109ce4d43312e44d"
                      "6f510484342b8"]),
    _c(candidate_id="CAND_FTCN_TT",
       display_name="FTCN + Temporal Transformer (face video forgery)",
       detector_family="SPATIOTEMPORAL_VIDEO_ANOMALY",
       paper_reference="Zheng et al., 'Exploring Temporal Coherence for More General Video Face "
                       "Forgery Detection', ICCV 2021",
       paper_url="https://arxiv.org/abs/2108.06693",
       source_repo_url="https://github.com/yinglinzheng/FTCN",
       commit_or_tag="853256a888bd5c4879955c06a4c5a666740f91a4",
       has_public_code=True,
       runnable_inference_entrypoint="test_on_raw_video.py",
       has_downloadable_weights=True,
       weights_availability="PUBLIC_DIRECT_DOWNLOAD (GitHub release asset)",
       weights_url_or_id="https://github.com/yinglinzheng/FTCN/releases/download/weights/"
                         "ftcn_tt.pth",
       weights_sha256_or_revision="release asset, no digest published",
       weights_digest_kind="none",
       weights_documented_size="59,248,500 bytes (release asset)",
       code_license="NONE (no licence file)",
       code_license_evidence="no LICENSE in the tree; GitHub license null (also project M4)",
       code_commercial_use=False,
       weights_license="NONE",
       weights_license_evidence="no grant",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=LOCAL,
       dependency_class="pytorch 1.4 docker image recommended",
       hardware_feasibility={
           "estimated_vram_mb": 3000, "vram_estimate_basis": "ESTIMATE",
           "cpu_fallback_viable": True, "cpu_estimate": "ESTIMATE"},
       inference_contract={
           "input_requirements": "face-crop sequences from a face detector",
           "preprocessing": "face detection, alignment, 16-frame clips",
           "output_score_type": "CONTINUOUS", "output_granularity": "VIDEO_LEVEL",
           "score_orientation": "probability, higher = fake",
           "supports_faceless_video": False, "supports_deterministic_eval": True,
           "determinism_notes": "eval-mode"},
       targets_general_synthetic=False,
       video_native=True,
       synthetic_video_relevance="Face-crop-only face-swap detector: no score on faceless video "
                                 "(duplicates the B7/LipForensics domain limitation).",
       known_limitations=["Face-only", "No licence grant"],
       evidence_refs=["https://github.com/yinglinzheng/FTCN/tree/853256a888bd5c4879955c06a4c5a666"
                      "740f91a4"]),
    _c(candidate_id="REF_NVIDIA_SVD",
       display_name="NVIDIA Synthetic Video Detector (hosted NIM API, production signal)",
       detector_family=EXTERNAL_FAMILY,
       paper_reference="NVIDIA build.nvidia.com hosted model (no public paper/weights)",
       paper_url="https://build.nvidia.com",
       source_repo_url="",
       commit_or_tag="",
       has_public_code=False,
       runnable_inference_entrypoint="remote API only",
       has_downloadable_weights=False,
       weights_availability="NOT_RELEASED (provider-hosted)",
       weights_url_or_id="",
       weights_sha256_or_revision="provider version pinned in production risk_engine "
                                  "(SVD_PROVIDER_VERSION)",
       weights_digest_kind="none",
       weights_documented_size="n/a",
       code_license="proprietary service terms",
       code_license_evidence="hosted API",
       code_commercial_use=False,
       weights_license="proprietary (not distributed)",
       weights_license_evidence="hosted API",
       weights_commercial_use=False,
       license_tier=UNUSABLE,
       dependency_tier=EXTERNAL,
       dependency_class="EXTERNAL_PROVIDER_API, quota-gated (R18-T4: RESOURCE_EXHAUSTED after "
                        "~3-5 calls)",
       hardware_feasibility={
           "estimated_vram_mb": 0, "vram_estimate_basis": "remote",
           "cpu_fallback_viable": False, "cpu_estimate": "n/a"},
       inference_contract={
           "input_requirements": "uploaded video (SDR/BT.709; HLG rejected by its decoder)",
           "preprocessing": "provider-side",
           "output_score_type": "CONTINUOUS", "output_granularity": "WINDOW_CLIP_LEVEL",
           "score_orientation": "logit/probability, higher = synthetic",
           "supports_faceless_video": True, "supports_deterministic_eval": False,
           "determinism_notes": "provider-controlled model and quota"},
       targets_general_synthetic=True,
       video_native=True,
       synthetic_video_relevance="Production synthetic-video signal; R18 scored only 4/155 DEV.",
       known_limitations=["Quota-gated; never occupies an R19-T2 primary slot (D1)",
                          "Tracked only in the supplemental R18-SVD-SUPP workstream"],
       evidence_refs=["scripts/eval/specs/r18_t6_promotion_decision.json",
                      "docs/planning/ROADMAP_V2.md §R18-SVD-SUPP"],
       supplemental_reference=True),
]


# --- per-candidate gates ---------------------------------------------------------------------

def validate_record(c):
    """Metadata errors of one catalog record (empty when well-formed). Nothing is repaired."""
    if not isinstance(c, dict):
        return ["record is not an object"]
    errors = []

    def check(obj, spec, prefix=""):
        for key, typ in spec.items():
            if key not in obj:
                errors.append(f"missing {prefix}{key}")
            elif typ is int and (isinstance(obj[key], bool) or not isinstance(obj[key], int)):
                errors.append(f"{prefix}{key} is not an int")
            elif typ is not int and not isinstance(obj[key], typ):
                errors.append(f"{prefix}{key} is not {typ.__name__}")
    check(c, REQUIRED)
    if errors:
        return errors
    check(c["hardware_feasibility"], REQUIRED_HW, "hardware_feasibility.")
    check(c["inference_contract"], REQUIRED_IC, "inference_contract.")
    if errors:
        return errors
    enums = [
        ("detector_family", c["detector_family"], FAMILIES + (EXTERNAL_FAMILY,)),
        ("license_tier", c["license_tier"], (PROMOTABLE, RESEARCH, UNUSABLE)),
        ("dependency_tier", c["dependency_tier"], (LOCAL, CLOUD, EXTERNAL)),
        ("weights_digest_kind", c["weights_digest_kind"], DIGEST_KINDS),
        ("inference_contract.output_granularity", c["inference_contract"]["output_granularity"],
         GRANULARITIES),
    ]
    for name, value, allowed in enums:
        if value not in allowed:
            errors.append(f"{name} {value!r} is not one of {list(allowed)}")
    if not c["candidate_id"].strip():
        errors.append("empty candidate_id")
    if c["hardware_feasibility"]["estimated_vram_mb"] < 0:
        errors.append("negative estimated_vram_mb")
    if c["supplemental_reference"] and c["dependency_tier"] != EXTERNAL:
        errors.append("supplemental_reference is reserved for EXTERNAL_PROVIDER_API references")
    return errors


def fits_local_gpu(c):
    return c["dependency_tier"] == LOCAL and \
        c["hardware_feasibility"]["estimated_vram_mb"] <= VRAM_LIMIT_MB


def gate_trace(c):
    """{gate: bool} and the exact reasons of every failed per-candidate gate."""
    hw, ic = c["hardware_feasibility"], c["inference_contract"]
    reasons = []
    g1 = (c["has_public_code"] and bool(c["runnable_inference_entrypoint"].strip())
          and c["has_downloadable_weights"] and bool(c["commit_or_tag"].strip())
          and bool(c["weights_url_or_id"].strip()))
    if not g1:
        missing = [n for n, ok in (("public code", c["has_public_code"]),
                                   ("downloadable weights", c["has_downloadable_weights"]),
                                   ("pinned commit/tag", bool(c["commit_or_tag"].strip())),
                                   ("weights URL/ID", bool(c["weights_url_or_id"].strip())))
                   if not ok]
        reasons.append(f"G_T1_1: no runnable implementation + weights ({', '.join(missing)}; "
                       f"weights: {c['weights_availability']})")
    tier = c["dependency_tier"]
    if tier == EXTERNAL:
        g2 = False
        reasons.append("G_T1_2: EXTERNAL_PROVIDER_API cannot occupy a primary slot (D1)")
    elif tier == LOCAL:
        g2 = hw["estimated_vram_mb"] <= VRAM_LIMIT_MB or hw["cpu_fallback_viable"]
        if not g2:
            reasons.append(f"G_T1_2: LOCAL needs {hw['estimated_vram_mb']} MB > {VRAM_LIMIT_MB} MB "
                           "and has no viable CPU fallback")
    else:
        g2 = True
    tier_l = c["license_tier"]
    if tier_l == PROMOTABLE:
        g3 = c["code_commercial_use"] and c["weights_commercial_use"]
        if not g3:
            side = [n for n, ok in (("code", c["code_commercial_use"]),
                                    ("weights", c["weights_commercial_use"])) if not ok]
            reasons.append(f"G_T1_3: PROMOTABLE_COMMERCIAL declared but {' and '.join(side)} "
                           "not commercially usable")
    elif tier_l == RESEARCH:
        g3 = True
    else:
        g3 = False
        reasons.append(f"G_T1_3: license REJECTED_UNUSABLE (code: {c['code_license']}; weights: "
                       f"{c['weights_license']})")
    g4 = c["targets_general_synthetic"] and ic["supports_faceless_video"]
    if not g4:
        reasons.append("G_T1_4: not applicable to faceless full-scene synthetic video "
                       "(face-crop-only)")
    g5 = (ic["supports_deterministic_eval"] and ic["output_score_type"] == "CONTINUOUS"
          and ic["output_granularity"] in GRANULARITIES)
    if not g5:
        reasons.append("G_T1_5: no deterministic continuous-score evaluation interface")
    return dict(zip(GATES, (g1, g2, g3, g4, g5))), reasons


def promotion_track_eligible(c):
    """Only commercially usable code AND weights; RESEARCH_EVAL_ONLY never (D2 Option A)."""
    return c["license_tier"] == PROMOTABLE and c["code_commercial_use"] and \
        c["weights_commercial_use"]


DIGEST_RANK = {"sha256": 0, "md5": 1, "none": 2}


def rank_key(c):
    hw = c["hardware_feasibility"]
    return (not fits_local_gpu(c), c["license_tier"] != PROMOTABLE, not c["video_native"],
            DIGEST_RANK[c["weights_digest_kind"]], hw["estimated_vram_mb"], c["candidate_id"])


def quota_trace(selected):
    tiers = [c["dependency_tier"] for c in selected]
    lic = [c["license_tier"] for c in selected]
    fams = sorted({c["detector_family"] for c in selected})
    q = QUOTA_POLICY
    checks = {
        "admitted_primary_count": (len(selected),
                                   q["min_admitted_primary"] <= len(selected) <= q["max_admitted_primary"]),
        "distinct_families": (len(fams), len(fams) >= q["min_distinct_families"]),
        "reproducible_cloud_gpu": (tiers.count(CLOUD), tiers.count(CLOUD) <= q["max_reproducible_cloud_gpu"]),
        "external_provider_api": (tiers.count(EXTERNAL),
                                  tiers.count(EXTERNAL) <= q["max_external_provider_api_primary"]),
        "research_eval_only": (lic.count(RESEARCH), lic.count(RESEARCH) <= q["max_research_eval_only_license"]),
        "promotable_commercial": (lic.count(PROMOTABLE),
                                  lic.count(PROMOTABLE) >= q["min_promotable_commercial_primary"]),
    }
    return {k: {"value": v, "satisfied": ok} for k, (v, ok) in checks.items()}


def quotas_ok(selected):
    return all(v["satisfied"] for v in quota_trace(selected).values())


def choose_primary(eligible):
    """The SELECTION_RULE set, or None when no 2-3 set satisfies every quota."""
    pool = sorted(eligible, key=rank_key)
    rank = {c["candidate_id"]: i for i, c in enumerate(pool)}
    best, best_key = None, None
    for size in (2, 3):
        for combo in itertools.combinations(pool, size):
            if not quotas_ok(list(combo)):
                continue
            key = (-len({c["detector_family"] for c in combo}), -size,
                   tuple(sorted(rank[c["candidate_id"]] for c in combo)))
            if best_key is None or key < best_key:
                best, best_key = list(combo), key
    return None if best is None else sorted(best, key=rank_key)


def blocked_reasons(eligible):
    reasons = []
    fams = {c["detector_family"] for c in eligible}
    promo = [c for c in eligible if c["license_tier"] == PROMOTABLE]
    if len(eligible) < QUOTA_POLICY["min_admitted_primary"]:
        reasons.append(f"only {len(eligible)} candidate(s) pass G_T1_1..G_T1_5 "
                       f"(need >= {QUOTA_POLICY['min_admitted_primary']})")
    if len(fams) < QUOTA_POLICY["min_distinct_families"]:
        reasons.append(f"eligible candidates span {len(fams)} family(ies) (need >= 2)")
    if not promo:
        reasons.append("no eligible PROMOTABLE_COMMERCIAL candidate (need >= 1)")
    if not reasons:
        reasons.append("no 2-3 candidate set satisfies every quota simultaneously")
    return reasons


def audit_candidates(catalog=None):
    """The deterministic admission audit of the catalog (no I/O)."""
    catalog = CATALOG if catalog is None else catalog
    ids = [c.get("candidate_id") if isinstance(c, dict) else None for c in catalog]
    dupes = sorted({i for i in ids if i is not None and ids.count(i) > 1})
    if dupes:
        raise Refusal(f"duplicate candidate_id(s) {dupes}: the catalog is ambiguous")
    rows, eligible = [], []
    for c in catalog:
        errors = validate_record(c)
        if errors:
            rows.append({"candidate_id": c.get("candidate_id") if isinstance(c, dict) else None,
                         "record": copy.deepcopy(c), "gate_trace": {g: False for g in GATES},
                         "rejection_reasons": [f"MALFORMED_METADATA: {e}" for e in errors],
                         "eligible_primary": False, "malformed": True})
            continue
        trace, reasons = gate_trace(c)
        ok = all(trace.values()) and not c["supplemental_reference"]
        rows.append({"candidate_id": c["candidate_id"], "record": copy.deepcopy(c),
                     "gate_trace": trace, "rejection_reasons": reasons, "eligible_primary": ok,
                     "malformed": False})
        if ok:
            eligible.append(c)
    well_formed = [r["record"] for r in rows if not r["malformed"]]
    primary_pool = [c for c in well_formed if not c["supplemental_reference"]]
    coverage = {"surveyed_primary_candidates": len(primary_pool),
                "surveyed_families": sorted({c["detector_family"] for c in primary_pool}),
                "minimum_candidates": MIN_SURVEYED, "minimum_families": MIN_SURVEYED_FAMILIES}
    coverage["satisfied"] = (len(primary_pool) >= MIN_SURVEYED
                             and len(coverage["surveyed_families"]) >= MIN_SURVEYED_FAMILIES)

    primary = choose_primary(eligible)
    admitted = {c["candidate_id"] for c in (primary or [])}
    reserve = next((c["candidate_id"] for c in sorted(eligible, key=rank_key)
                    if c["candidate_id"] not in admitted and c["license_tier"] == PROMOTABLE),
                   None)
    by_rank = {c["candidate_id"]: i for i, c in enumerate(sorted(eligible, key=rank_key))}
    for r in rows:
        cid, rec = r["candidate_id"], r["record"]
        supplemental = (not r["malformed"]) and rec["supplemental_reference"]
        if supplemental:
            status = SUPPLEMENTAL
        elif cid in admitted:
            status = ADMITTED
        else:
            status = REJECTED
            if r["eligible_primary"]:
                r["rejection_reasons"].append(
                    "G_T1_6: eligible but not selected under the YAGNI cap / family-diversity "
                    "rule (selection rank "
                    f"{by_rank[cid] + 1} of {len(eligible)})"
                    + ("; RESERVE candidate" if cid == reserve else ""))
        r["admission_status"] = status
        r["admitted_to_t2"] = status == ADMITTED
        r["promotion_track_eligible"] = (not r["malformed"]) and status != SUPPLEMENTAL and \
            promotion_track_eligible(rec)
        r["selection_rank"] = by_rank.get(cid)
    outcome = OUTCOME_ADMITTED if primary else OUTCOME_BLOCKED
    return {
        "rows": rows,
        "eligible_ids": [c["candidate_id"] for c in sorted(eligible, key=rank_key)],
        "primary": primary or [],
        "outcome": outcome,
        "blocked_reasons": [] if primary else blocked_reasons(eligible),
        "quota_trace": quota_trace(primary or []),
        "reserve_id": reserve if primary else None,
        "coverage": coverage,
    }


# --- shortlist -----------------------------------------------------------------------------------

DOWNSTREAM_RULES = {
    "R19-T2": [
        "Evaluation-only integration of the admitted primary candidates; no production wiring",
        "Use only 2-3 DEV smoke clips",
        "Smoke testing checks reproducibility, preprocessing, runtime and resource feasibility "
        "only",
        "Do NOT rank detectors by detection quality during smoke testing",
        "Do NOT tune thresholds or parameters, and do NOT reject a candidate for poor "
        "discrimination, on smoke scores",
        "Freeze the downloaded weights' local sha256 and all upstream revisions before scoring",
        "NVIDIA SVD stays in R18-SVD-SUPP; it never occupies a T2 slot",
        "Every pin in t2_reproducibility_requirements is binding: a mismatch or missing pin "
        "makes the candidate NOT_RUNNABLE; no silent substitution of revision, checkpoint, "
        "encoder, frame policy or score sign",
    ],
    "R19-T3": [
        "Characterize the candidates on DEV only",
        "Evaluate AUROC, AUPRC, coverage, generator-family consistency and REAL-domain behaviour",
        "Prioritize TPR at low FPR",
        "Do NOT introduce an arbitrary AUROC >= 0.70 (or any single hardcoded) promotion "
        "threshold",
        "Stop for the mandatory Architect Go/No-Go review (D6)",
    ],
    "R19-T4": [
        "Create a separate, versioned R19 hard-negative dataset",
        "Use separate R19-HN-DEV, R19-HN-VAL and optional R19-HN-TEST partitions",
        "Complete deterministic freezing and leakage auditing before R19-T5",
        "Never merge these cases into the existing R18 LOCKED_TEST",
    ],
    "R19-T5..T7": [
        "A RESEARCH_EVAL_ONLY candidate is a scientific reference only and can never enter a "
        "production promotion challenger",
        "R18 LOCKED_TEST stays SEALED_UNSCORED unless a preregistered R19-T6 gate admits a "
        "viable challenger",
    ],
}

T2_INTERFACE = {
    "signature": "score(video_path, *, candidate_id) -> ScoreResult",
    "ScoreResult": {
        "status": "SUCCESS | FAILED | NOT_APPLICABLE | NOT_RUNNABLE (with error_code; never a "
                  "silent default)",
        "unit_scores": "list of {index, frame_or_window_span, raw_score} in upstream units",
        "video_score": "preregistered aggregation of unit_scores (declared before DEV scoring)",
        "score_orientation": "AI_POSITIVE after any documented sign flip (e.g. D3, STALL)",
        "runtime_s": "wall-clock of inference only",
        "peak_vram_mb": "torch.cuda.max_memory_allocated, or null on CPU",
        "device": "cuda:0 | cpu",
        "metadata": "candidate_id, code commit, weights sha256 (local), backbone revisions, "
                    "frame indices, decode backend, preprocessing parameters, library versions",
    },
    "determinism": "two runs on the same clip and device must give byte-identical unit_scores "
                   "(fixed frame selection, eval mode, no stochastic decoding, seeds recorded)",
    "isolation": "runs in an evaluation-only environment; no apps/* import, no DB, no network "
                 "after the weights are frozen",
    "frames": "decode to lossless frames (PNG/raw), never JPEG; the frame-selection policy is "
              "frozen per candidate in T2",
}


# Architect verdict on R19-T1 (PASS WITH FIXES), applied as data, never as a scoring input.
ARCHITECT_RULINGS = {
    "verdict": "PASS WITH FIXES",
    "R1": "WaveRep G4 is removed from the shortlist because its licence prohibits industrial or "
          "profit-oriented use: CAND_WAVEREP_DINOV2_G4 is reclassified REJECTED_UNUSABLE and fails "
          "G_T1_3. Corvi2023 is admitted as the third commercial candidate with CPU fallback; its "
          "estimated DEV CPU cost is recorded",
    "R2": "Committed R18 artifacts are the digest trust source; the incorrect plan §4.1 digest is "
          "documented and no frozen file is changed",
    "R3": "Candidate selection stays deterministic and independent of detection performance",
    "R4": "Binding R19-T2 reproducibility requirements: deterministic D3 frame selection and score "
          "orientation; pinned clipdet backbone revision and weight hashes. Failure means "
          "NOT_RUNNABLE, never silent substitution",
}

NOT_RUNNABLE = "NOT_RUNNABLE"
CORVI_CPU_S_PER_FRAME_MEDIAN = 52     # observed in M4 (2026-09-21), A2000 host CPU
CORVI_FRAMES_PER_CLIP_ASSUMED = 16    # budget assumption only; T2 freezes the real frame policy
DEV_CASES = 155                       # R18 DEV partition size (r18_t5 registry metadata)


def corvi_dev_cpu_budget():
    seconds = CORVI_CPU_S_PER_FRAME_MEDIAN * CORVI_FRAMES_PER_CLIP_ASSUMED * DEV_CASES
    return {"candidate_id": "CAND_CORVI2023_RES50NODOWN", "device": "cpu",
            "basis": f"OBSERVED median {CORVI_CPU_S_PER_FRAME_MEDIAN} s/frame (M4) x "
                     f"{CORVI_FRAMES_PER_CLIP_ASSUMED} frames/clip (assumed) x {DEV_CASES} DEV "
                     "clips; max observed 130 s/frame",
            "estimated_dev_cpu_seconds": seconds,
            "estimated_dev_cpu_hours": round(seconds / 3600, 1),
            "requirement": "R19-T3 must run it resumably with incremental writes (single process, "
                           "skip already-scored clips); the cost scales linearly with the frame "
                           "count T2 freezes"}


T2_REPRODUCIBILITY = {
    "CAND_D3_XCLIP16": {
        "code": {"repo": "https://github.com/Zig-HS/D3",
                 "commit": "c798fbc57fe0c4198d63a73732c2c0f9e4b4816c"},
        "weights": {"encoder": "microsoft/xclip-base-patch16",
                    "revision": "d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6",
                    "file": "model.safetensors",
                    "sha256": "b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e"},
        "configuration": {"encoder_type": "XCLIP-16", "loss_type": "l2"},
        "frame_selection": {
            "policy": "DETERMINISTIC_FIXED_WINDOW",
            "window_start_s": 0.0, "window_duration_s": 3.0, "fps": 8,
            "frames_used": "the first 16 decoded frames of the window (8 if the window yields "
                           "8-15); fewer than 8 -> NOT_APPLICABLE",
            "frame_format": "lossless PNG (never JPEG)",
            "forbidden": "upstream utils/video2frame.py random.uniform window start",
        },
        "score_orientation": {
            "upstream_raw": "dis_2nd_std, higher = more likely REAL (upstream labels real=0, AI=1 "
                            "and scores AP of 1 - label)",
            "ai_positive_score": "-dis_2nd_std",
            "rule": "the negation is fixed here, before any scoring; it is never re-chosen from data",
        },
        "on_failure": NOT_RUNNABLE,
    },
    "CAND_CLIPDET_LATENT10K_PLUS": {
        "code": {"repo": "https://github.com/grip-unina/ClipBased-SyntheticImageDetection",
                 "commit": "c76ef7f5e158c5aba9e55b8b94ab0079720d281e"},
        "weights": {
            "head": {"path": "weights/clipdet_latent10k_plus/weights.pth",
                     "lfs_sha256": "1c9c9f48a47d975bde67e9924983aa4e4ccda96a15e7e983b6305f0c56d9ee18",
                     "size_bytes": 5155},
            "backbone": {"hf_repo": "laion/CLIP-ViT-L-14-CommonPool.XL-s13B-b90K",
                         "revision": "d979a50bf428edbb14b32c4dce7da2d49f7f46ed",
                         "file": "open_clip_pytorch_model.bin",
                         "sha256": "d7d0ab41ad7025f048eab0b27bc5b9a2f4fa32601be9835bde8ae5daec9ea0d6",
                         "size_bytes": 1710639109},
        },
        "rule": "the upstream unpinned hf_hub_download must be replaced by a load of this exact "
                "revision and file, verified by sha256 before model construction",
        "score_orientation": {"upstream_raw": "LLR, positive = synthetic",
                              "ai_positive_score": "LLR (no sign change)"},
        "on_failure": NOT_RUNNABLE,
    },
    "CAND_CORVI2023_RES50NODOWN": {
        "code": {"repo": "https://github.com/grip-unina/ClipBased-SyntheticImageDetection",
                 "commit": "c76ef7f5e158c5aba9e55b8b94ab0079720d281e"},
        "weights": {"path": "weights/Corvi2023/weights.pth",
                    "lfs_sha256": "0168451e84a2a35d0b141ad4f2e361a74efdd06eb8d11434087f8a0bb6e3abad",
                    "size_bytes": 282549121},
        "device": "cpu (CPU fallback; full resolution does not fit the 6 GB GPU)",
        "rule": "native resolution, no resize or tiling (upstream patch_size null)",
        "score_orientation": {"upstream_raw": "LLR, positive = synthetic",
                              "ai_positive_score": "LLR (no sign change)"},
        "on_failure": NOT_RUNNABLE,
    },
}
T2_REPRODUCIBILITY_COMMON = (
    "A pin that is missing, unreachable or mismatched (code commit, revision, file sha256, frame "
    "policy, score orientation) makes that candidate NOT_RUNNABLE for R19-T2. The tooling never "
    "substitutes another revision, checkpoint, encoder, frame policy or sign; it records "
    "NOT_RUNNABLE with the failed pin and stops that candidate.")


def canonical_sha256(payload):
    body = {k: v for k, v in payload.items() if k != "shortlist_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def candidate_entry(row):
    rec = row["record"]
    if row["malformed"]:
        return {"candidate_id": row["candidate_id"], "admission_status": REJECTED,
                "admitted_to_t2": False, "promotion_track_eligible": False,
                "gate_trace": row["gate_trace"], "rejection_reasons": row["rejection_reasons"],
                "malformed_record": rec}
    out = {k: rec[k] for k in REQUIRED}
    out["hardware_feasibility"] = dict(rec["hardware_feasibility"],
                                       fits_local_rtx_a2000_6gb=fits_local_gpu(rec))
    out.update({"gate_trace": row["gate_trace"], "rejection_reasons": row["rejection_reasons"],
                "admission_status": row["admission_status"],
                "admitted_to_t2": row["admitted_to_t2"],
                "promotion_track_eligible": row["promotion_track_eligible"],
                "selection_rank": row["selection_rank"]})
    if rec["supplemental_reference"]:
        out["supplemental_workstream"] = "R18-SVD-SUPP"
    return out


def build_shortlist(verification, audit):
    rows = sorted(audit["rows"], key=lambda r: str(r["candidate_id"]))
    primary = audit["primary"]
    missing = [c["candidate_id"] for c in primary if c["candidate_id"] not in T2_REPRODUCIBILITY]
    if missing:
        raise Refusal(f"admitted candidate(s) {missing} have no binding T2 reproducibility pins")
    status_ids = lambda s: [r["candidate_id"] for r in rows if r["admission_status"] == s]  # noqa: E731
    payload = {
        "schema_version": SCHEMA,
        "task_id": TASK_ID,
        "authority": AUTHORITY,
        "evidence_survey_date": EVIDENCE_SURVEY_DATE,
        "evidence_method": "Primary sources only: repository tree, LICENSE file, README and "
                           "releases at the pinned commit (GitHub API), Hugging Face model API "
                           "(revision, license field, gating, LFS sha256), git-LFS pointers, "
                           "HTTP HEAD for weight sizes; no weights downloaded, no inference run",
        "r18_baseline_verification": verification,
        "quota_policy": QUOTA_POLICY,
        "gate_definitions": GATE_DEFINITIONS,
        "selection_rule": SELECTION_RULE,
        "candidates": [candidate_entry(r) for r in rows],
        "summary": {
            "outcome": audit["outcome"],
            "total_surveyed": len(rows),
            "survey_coverage": audit["coverage"],
            "eligible_primary_ids_in_rank_order": audit["eligible_ids"],
            "admitted_primary_count": len(primary),
            "admitted_primary_ids": [c["candidate_id"] for c in primary],
            "admitted_families": sorted({c["detector_family"] for c in primary}),
            "admitted_promotable_commercial_ids": [c["candidate_id"] for c in primary
                                                   if c["license_tier"] == PROMOTABLE],
            "admitted_research_eval_only_ids": [c["candidate_id"] for c in primary
                                                if c["license_tier"] == RESEARCH],
            "reserve_candidate_id": audit["reserve_id"],
            "supplemental_reference_ids": status_ids(SUPPLEMENTAL),
            "rejected_ids": status_ids(REJECTED),
            "rejected_count": len(status_ids(REJECTED)),
            "quota_trace": audit["quota_trace"],
            "all_quotas_satisfied": bool(primary) and quotas_ok(primary),
            "admission_blocked_reasons": audit["blocked_reasons"],
            "G_T1_6_yagni_cap_family_diversity": bool(primary) and quotas_ok(primary),
            "G_T1_7_r18_frozen_evidence_integrity":
                verification["G_T1_7_r18_frozen_evidence_integrity"],
            "nvidia_svd": {"candidate_id": "REF_NVIDIA_SVD", "admission_status": SUPPLEMENTAL,
                           "admitted_to_t2": False, "workstream": "R18-SVD-SUPP"},
        },
        "architect_rulings": ARCHITECT_RULINGS,
        "downstream_binding_rules": DOWNSTREAM_RULES,
        "t2_reproducibility_requirements": {
            "common": T2_REPRODUCIBILITY_COMMON,
            "per_candidate": {c["candidate_id"]: T2_REPRODUCIBILITY[c["candidate_id"]]
                              for c in primary},
        },
        "compute_budget": [corvi_dev_cpu_budget()] if any(
            c["candidate_id"] == "CAND_CORVI2023_RES50NODOWN" for c in primary) else [],
        "t2_inference_interface": T2_INTERFACE,
        "scope_statement": "Admission establishes reproducibility and eligibility only; it is not "
                           "evidence of forensic detection performance.",
        "shortlist_seal": {"algorithm": "sha256",
                           "canonicalization": "JSON of every top-level key except "
                                               "'shortlist_sha256', sort_keys, separators "
                                               "(',', ':'), UTF-8"},
    }
    nvidia = [r for r in rows if r["candidate_id"] == "REF_NVIDIA_SVD"]
    if nvidia and nvidia[0]["admission_status"] != SUPPLEMENTAL:
        raise Refusal("S3: NVIDIA SVD must be recorded as SUPPLEMENTAL_REFERENCE only")
    if any(c["dependency_tier"] == EXTERNAL for c in primary):
        raise Refusal("S3: an EXTERNAL_PROVIDER_API candidate reached a primary slot")
    payload["shortlist_sha256"] = canonical_sha256(payload)
    return payload


def dumps(payload):
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def verify_shortlist_seal(payload):
    if payload.get("schema_version") != SCHEMA:
        raise Refusal(f"shortlist schema {payload.get('schema_version')!r}, expected {SCHEMA}")
    if canonical_sha256(payload) != payload.get("shortlist_sha256"):
        raise Refusal("shortlist_sha256 does not match the shortlist content")
    return payload


# --- report ------------------------------------------------------------------------------------

def _yn(b):
    return "yes" if b else "no"


def _gates(entry):
    t = entry["gate_trace"]
    return " ".join(("P" if t[g] else "F") for g in GATES)


def render_report(s):
    v, summ = s["r18_baseline_verification"], s["summary"]
    cands = [c for c in s["candidates"] if "malformed_record" not in c]
    by_id = {c["candidate_id"]: c for c in cands}
    L = []
    a = L.append
    a("# R19-T1 — Detector Landscape, Reproducibility & Admission Gate")
    a("")
    a(f"Generated by `scripts/eval/r19_t1_admit.py report` from "
      f"`scripts/eval/specs/r19_t1_candidate_shortlist.json` (`shortlist_sha256` "
      f"`{s['shortlist_sha256']}`). Evidence surveyed {s['evidence_survey_date']}.")
    a("")
    a(f"**Outcome: `{summ['outcome']}`.** " + (
        f"{summ['admitted_primary_count']} primary candidates admitted to R19-T2: "
        + ", ".join(f"`{i}`" for i in summ["admitted_primary_ids"]) + "." if summ["admitted_primary_ids"]
        else "No shortlist: " + "; ".join(summ["admission_blocked_reasons"])))
    a("")
    a("> T1 establishes reproducibility and eligibility only. Admission says nothing about "
      "forensic detection performance; no candidate was run and no clip was scored.")
    a("")
    a("## 1. R18 integrity verification (G_T1_7)")
    a("")
    a("Each frozen R18 artifact's file bytes were hashed and compared with the blob committed at "
      "its closing commit **and** at HEAD. Internal identities were re-derived by R18-T6's own "
      "verifier. The two digest kinds are kept separate.")
    a("")
    a("| Artifact | File SHA-256 (bytes) | Anchor commit | Committed blob | HEAD blob |")
    a("|---|---|---|---|---|")
    for name, f in sorted(v["frozen_files"].items()):
        a(f"| `{f['path']}` | `{f['file_sha256']}` | `{f['anchor_commit'][:7]}` | "
          f"{_yn(f['matches_anchor_commit_blob'])} | {_yn(f['matches_head_blob'])} |")
    a("")
    a("| Internal digest | Value |")
    a("|---|---|")
    for k, val in sorted(v["internal_digests"].items()):
        a(f"| `{k}` | `{val}` |")
    a("")
    d = v["plan_reference_discrepancy"]
    a(f"- `8197e024…` is the R18-T3 freeze's **internal `manifest_sha256`** "
      f"(`{v['internal_digests']['r18_t3_manifest_sha256']}`), not the file SHA-256 "
      f"(`{v['frozen_files']['r18_t3_freeze']['file_sha256']}`).")
    a(f"- ⚠️ **Plan discrepancy:** plan §4.1 writes the full value `{d['plan_value']}`. It shares "
      f"only the prefix `{d['shared_prefix_with_manifest_sha256']}` and matches neither the "
      f"manifest digest ({_yn(d['matches_manifest_sha256'])}) nor the file bytes "
      f"({_yn(d['matches_file_sha256'])}). It was not used as a trust anchor. The committed "
      "artifact and the digest R18-T6 recorded are authoritative, as in the R18-T6 precedent. The "
      "artifact itself is intact.")
    a(f"- R18-T6 verdict `{v['r18_t6_decision']['verdict']}`; ruleset in force "
      f"`{v['r18_t6_decision']['ruleset_in_force']}`.")
    lt = v["locked_test_status"]
    a(f"- LOCKED_TEST `{lt['state']}`, {lt['cases_preserved']} cases / "
      f"{lt['clusters_preserved']} source clusters; loaded by R19-T1: "
      f"{_yn(lt['loaded_by_r19_t1'])}.")
    p = v["production_status"]
    a(f"- Production `RULES_VERSION_V5 == {p['active_ruleset_version']}` (read by `ast` from "
      f"`git show HEAD:apps/api/app/risk_engine.py`, nothing imported); thresholds "
      + ", ".join(f"{k}={val}" for k, val in sorted(p["production_anchors"].items()))
      + "; unmodified.")
    a("")
    a("## 2. Research methodology")
    a("")
    a(s["evidence_method"] + ".")
    a("")
    a("- The code licence and the weights licence were evaluated **separately** for every "
      "candidate. A permissive code licence was never taken to cover weights.")
    a("- A repository with no LICENSE file grants nothing (all rights reserved). It is classified "
      "`REJECTED_UNUSABLE` even when the weights are public.")
    a("- `has_downloadable_weights` needs an artifact downloadable today without a manual access "
      "grant. Gated-manual weights fail G_T1_1 because their availability cannot be verified.")
    a("- VRAM figures are **estimates** from architecture size and input resolution unless "
      "marked OBSERVED (project M4, 2026-09-21). R19-T2 measures them.")
    a("- Candidate selection among eligible detectors is performance-blind (D4). Prior project "
      "benchmark results (M4/M5/M6) are quoted as known limitations only and never feed a gate "
      "or the ranking.")
    a("")
    a("## 3. Surveyed candidates")
    a("")
    cov = summ["survey_coverage"]
    a(f"{cov['surveyed_primary_candidates']} concrete primary candidates across "
      f"{len(cov['surveyed_families'])} families (minimum {cov['minimum_candidates']} / "
      f"{cov['minimum_families']}), plus `REF_NVIDIA_SVD` as `SUPPLEMENTAL_REFERENCE`.")
    a("")
    for fam in FAMILIES + (EXTERNAL_FAMILY,):
        members = [c for c in cands if c["detector_family"] == fam]
        if not members:
            continue
        a(f"### {fam}")
        a("")
        for c in members:
            a(f"- **`{c['candidate_id']}`**: {c['display_name']}. {c['paper_reference']} "
              f"({c['paper_url']}).")
            a(f"  Repo `{c['source_repo_url'] or 'n/a'}` @ `{c['commit_or_tag'] or 'n/a'}`. "
              f"Inference: {c['runnable_inference_entrypoint']}.")
            a(f"  Weights: {c['weights_availability']}; `{c['weights_url_or_id'] or 'none'}`; "
              f"digest: {c['weights_sha256_or_revision'] or 'none'}; size: "
              f"{c['weights_documented_size']}.")
            a(f"  Relevance: {c['synthetic_video_relevance']}")
        a("")
    a("## 4. Comparison matrix")
    a("")
    a("Gate trace order: G1 G2 G3 G4 G5 (P = pass, F = fail).")
    a("")
    a("| Candidate | Family | Dependency | License tier | Est. VRAM MB | Fits 6 GB | CPU fb | "
      "Video-native | Granularity | Gates | Status |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cands:
        hw, ic = c["hardware_feasibility"], c["inference_contract"]
        a(f"| `{c['candidate_id']}` | {c['detector_family']} | {c['dependency_tier']} | "
          f"{c['license_tier']} | {hw['estimated_vram_mb']} | "
          f"{_yn(hw['fits_local_rtx_a2000_6gb'])} | {_yn(hw['cpu_fallback_viable'])} | "
          f"{_yn(c['video_native'])} | {ic['output_granularity']} | {_gates(c)} | "
          f"**{c['admission_status']}** |")
    a("")
    a("| Candidate | Input / preprocessing | Output score | Orientation | Determinism |")
    a("|---|---|---|---|---|")
    for c in cands:
        ic = c["inference_contract"]
        a(f"| `{c['candidate_id']}` | {ic['input_requirements']}; {ic['preprocessing']} | "
          f"{ic['output_score_type']} / {ic['output_granularity']} | {ic['score_orientation']} | "
          f"{ic['determinism_notes']} |")
    a("")
    a("## 5. Licensing findings")
    a("")
    a("| Candidate | Code licence | Code commercial | Weights licence | Weights commercial | "
      "Tier | Promotion-track |")
    a("|---|---|---|---|---|---|---|")
    for c in cands:
        a(f"| `{c['candidate_id']}` | {c['code_license']} | {_yn(c['code_commercial_use'])} | "
          f"{c['weights_license']} | {_yn(c['weights_commercial_use'])} | {c['license_tier']} | "
          f"{_yn(c['promotion_track_eligible'])} |")
    a("")
    a("Evidence per candidate:")
    a("")
    for c in cands:
        a(f"- `{c['candidate_id']}`: code: {c['code_license_evidence']}. Weights: "
          f"{c['weights_license_evidence']}.")
    a("")
    a("Key findings:")
    a("")
    a("- **NPR, FreqNet, AEROBLADE and FTCN have no licence file at all.** The plan expected NPR "
      "and FreqNet to be MIT/commercially clean and the example shortlist in plan §4.3 admitted "
      "them. Primary evidence contradicts this, so both are rejected under G_T1_3.")
    a("- **UnivFD's code and linear head are MIT, but the OpenAI CLIP ViT-L/14 backbone weights "
      "carry no licence grant** (project R11-T9 finding). The plan's 'MIT CLIP weights' is not "
      "supported, so UnivFD is RESEARCH_EVAL_ONLY at best.")
    a("- **WaveRep is the only released wavelet/frequency video detector with runnable code and "
      "weights**, but its GRIP-UNINA licence restricts use to 'informational and nonprofit "
      "purposes' and prohibits 'industrial or profit-oriented activities'. By Architect ruling R1 it "
      "is REJECTED_UNUSABLE for this project, including internal benchmarking.")
    a("- **STALL** has CC BY-NC 4.0 code and DINOv3 weights behind a manual access grant. "
      "**AIGVDet** is 'academic research only, commercial usage strictly prohibited'. **DeMamba** "
      "and **ReStraV** are Apache-2.0 but release no detector checkpoint. **MM-Det**'s LMM "
      "weights are licence-unknown.")
    a("- The commercially clean set is **D3** (MIT code, MIT X-CLIP encoder, training-free), "
      "**clipdet** and **Corvi2023** (Apache-2.0 code and LFS weights, MIT LAION backbone).")
    a("")
    a("## 6. Hardware and reproducibility assessment")
    a("")
    a("| Candidate | VRAM basis | CPU | Dependencies |")
    a("|---|---|---|---|")
    for c in cands:
        hw = c["hardware_feasibility"]
        a(f"| `{c['candidate_id']}` | {hw['vram_estimate_basis']} | {hw['cpu_estimate']} | "
          f"{c['dependency_class']} |")
    a("")
    a("## 7. Admission gates G_T1_1–G_T1_7")
    a("")
    for g, text in s["gate_definitions"].items():
        a(f"- **{g}**: {text}")
    a("")
    a("Quota trace of the admitted set (G_T1_6):")
    a("")
    a("| Quota | Value | Satisfied |")
    a("|---|---|---|")
    for k, q in summ["quota_trace"].items():
        a(f"| {k} | {q['value']} | {_yn(q['satisfied'])} |")
    a("")
    a(f"G_T1_6: **{'PASS' if summ['G_T1_6_yagni_cap_family_diversity'] else 'FAIL'}**. "
      f"G_T1_7: **{'PASS' if summ['G_T1_7_r18_frozen_evidence_integrity'] else 'FAIL'}**.")
    a("")
    a("Selection rule (performance-blind, fixed before any scoring):")
    a("")
    for k in s["selection_rule"]["rank_keys_in_order"]:
        a(f"- {k}")
    a(f"- Objective: {s['selection_rule']['objective']}.")
    a(f"- Reserve: {s['selection_rule']['reserve']}.")
    a("")
    a("Eligible (pass G_T1_1..G_T1_5), in rank order: "
      + ", ".join(f"`{i}`" for i in summ["eligible_primary_ids_in_rank_order"]) + ".")
    a("")
    a("## 8. Admitted shortlist")
    a("")
    if summ["admitted_primary_ids"]:
        a("| # | Candidate | Family | License tier | Promotion-track | Dependency |")
        a("|---|---|---|---|---|---|")
        for i, cid in enumerate(summ["admitted_primary_ids"], 1):
            c = by_id[cid]
            a(f"| {i} | `{cid}` | {c['detector_family']} | {c['license_tier']} | "
              f"{_yn(c['promotion_track_eligible'])} | {c['dependency_tier']} |")
        a("")
        a(f"- Families: {', '.join(summ['admitted_families'])}.")
        a(f"- PROMOTABLE_COMMERCIAL: {', '.join(summ['admitted_promotable_commercial_ids'])}; "
          f"RESEARCH_EVAL_ONLY: {', '.join(summ['admitted_research_eval_only_ids']) or 'none'}.")
        a(f"- Reserve: `{summ['reserve_candidate_id'] or 'none'}` (no eligible commercial "
          "candidate is left unadmitted).")
        for b in s["compute_budget"]:
            a(f"- Compute budget, `{b['candidate_id']}` on {b['device']}: about "
              f"**{b['estimated_dev_cpu_hours']} CPU-hours for DEV** ({b['basis']}). "
              f"{b['requirement']}.")
    else:
        a("**ADMISSION_BLOCKED.** " + "; ".join(summ["admission_blocked_reasons"]))
    a("")
    n = summ["nvidia_svd"]
    a(f"`{n['candidate_id']}`: `{n['admission_status']}`, admitted_to_t2 = "
      f"{str(n['admitted_to_t2']).lower()}, tracked in `{n['workstream']}`.")
    a("")
    a("## 9. Rejected candidates")
    a("")
    for c in cands:
        if c["admission_status"] == REJECTED:
            a(f"- **`{c['candidate_id']}`**: " + "; ".join(c["rejection_reasons"]))
    a("")
    a("## 10. R19-T2 inference interface requirements")
    a("")
    ti = s["t2_inference_interface"]
    a(f"`{ti['signature']}`")
    a("")
    for k, val in ti["ScoreResult"].items():
        a(f"- `{k}`: {val}")
    a(f"- Determinism: {ti['determinism']}.")
    a(f"- Isolation: {ti['isolation']}.")
    a(f"- Frames: {ti['frames']}.")
    a("")
    a("Binding downstream rules (recorded in the shortlist):")
    a("")
    for task, rules in s["downstream_binding_rules"].items():
        a(f"**{task}**")
        a("")
        for r in rules:
            a(f"- {r}")
        a("")
    a("Per-candidate T2 obligations:")
    a("")
    for cid in summ["admitted_primary_ids"]:
        c = by_id[cid]
        a(f"- `{cid}`: {c['inference_contract']['determinism_notes']}; orientation: "
          f"{c['inference_contract']['score_orientation']}.")
    a("")
    a("Binding T2 reproducibility pins (Architect ruling R4):")
    a("")
    rq = s["t2_reproducibility_requirements"]
    a(rq["common"])
    a("")
    for cid, req in rq["per_candidate"].items():
        a(f"**`{cid}`**: on failure `{req['on_failure']}`")
        a("")
        a("```json")
        a(json.dumps({k: v for k, v in req.items() if k != "on_failure"}, indent=2,
                     sort_keys=True, ensure_ascii=False))
        a("```")
        a("")
    a("## 11. Known limitations and unresolved questions")
    a("")
    a(f"Architect verdict on R19-T1: **{s['architect_rulings']['verdict']}**, applied:")
    a("")
    for k in ("R1", "R2", "R3", "R4"):
        a(f"- **{k}.** {s['architect_rulings'][k]}.")
    a("")
    a("Superseded open questions from the first submission:")
    a("")
    a("- A-1 (WaveRep research slot vs. its profit-use restriction): resolved by R1. WaveRep is "
      "rejected and the shortlist is all-commercial. The research slot (max 1) stays unused.")
    a("- A-2 (incorrect plan digest): resolved by R2. The committed R18 artifacts are the trust "
      "source and no frozen file was changed (see §1).")
    a("- A-3 (selection rule): resolved by R3. The selection stays deterministic and "
      "performance-blind, and it was applied unchanged (§7).")
    a("")
    a("Limitations:")
    a("")
    for cid in summ["admitted_primary_ids"]:
        for lim in by_id[cid]["known_limitations"]:
            a(f"- `{cid}`: {lim}")
    a("- After R1, two of the three admitted candidates (clipdet, Corvi2023) are image detectors "
      "applied per frame, from the same lab and repository. D3 is the only video-native admitted "
      "signal. Family diversity holds, but provenance is not independent.")
    a("- VRAM and runtime are estimates (except Corvi2023, observed). R19-T2 must measure them.")
    a("- clipdet and Corvi2023 are image detectors applied per frame. Only D3, WaveRep, STALL, "
      "AIGVDet, DeMamba, ReStraV and MM-Det are video-native.")
    a("- Licence classifications are engineering readings of the published texts, not legal "
      "determinations.")
    a("- Evidence is a snapshot of " + s["evidence_survey_date"] + ". Upstream repositories may "
      "change, so T2 must re-pin to the commits recorded here.")
    a("- Prior project findings (M5: clipdet t2v AUROC 0.90 but reversed on face-swap; M4: UFD "
      "reversed ordering; M6: clipdet not a production decision signal) are context only and "
      "were not used for admission.")
    a("")
    return "\n".join(L) + "\n"


# --- CLI --------------------------------------------------------------------------------------

def cmd_verify(args):
    v = verify_r18_seals()
    print(f"G_T1_7 PASS: {len(v['frozen_files'])} frozen R18 artifacts match their committed "
          f"blobs; T3 manifest_sha256 {v['internal_digests']['r18_t3_manifest_sha256']}; T6 "
          f"{v['r18_t6_decision']['verdict']}; LOCKED_TEST {SEALED_UNSCORED} 91/74; production "
          f"{v['production_ruleset']}")
    d = v["plan_reference_discrepancy"]
    print(f"note: plan §4.1 value {d['plan_value']} matches neither digest (prefix "
          f"{d['shared_prefix_with_manifest_sha256']} only); not used")
    return v


def cmd_audit(args):
    a = audit_candidates()
    for r in sorted(a["rows"], key=lambda r: str(r["candidate_id"])):
        print(f"{r['admission_status']:24s} {r['candidate_id']}")
    print(f"outcome {a['outcome']}: primary {[c['candidate_id'] for c in a['primary']]}; "
          f"reserve {a['reserve_id']}")
    if a["outcome"] == OUTCOME_BLOCKED:
        print("ADMISSION_BLOCKED: " + "; ".join(a["blocked_reasons"]))
    return a


def cmd_freeze(args):
    payload = build_shortlist(verify_r18_seals(), audit_candidates())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(dumps(payload))
    print(f"wrote {args.out} shortlist_sha256 {payload['shortlist_sha256']} "
          f"({payload['summary']['outcome']})")
    return payload


def cmd_report(args):
    payload = verify_shortlist_seal(json.loads(Path(args.shortlist).read_text()))
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(render_report(payload))
    print(f"wrote {args.report_out}")


def cmd_all(args):
    cmd_verify(args)
    cmd_audit(args)
    cmd_freeze(args)
    args.shortlist = args.out
    cmd_report(args)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, func in (("verify-r18-seals", cmd_verify), ("audit-candidates", cmd_audit),
                       ("freeze-shortlist", cmd_freeze), ("report", cmd_report),
                       ("all", cmd_all)):
        s = sub.add_parser(name)
        s.add_argument("--out", default=str(SHORTLIST))
        s.add_argument("--shortlist", default=str(SHORTLIST))
        s.add_argument("--report-out", default=str(REPORT))
        s.set_defaults(func=func)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (IntegrityError, Refusal) as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

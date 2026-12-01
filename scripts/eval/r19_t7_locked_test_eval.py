"""R19-T7: LOCKED_TEST evaluation and promotion decision for the single R19-T6 challenger.

    python3 -m scripts.eval.r19_t7_locked_test_eval verify-preflight       # 13 upstream inputs
    python3 -m scripts.eval.r19_t7_locked_test_eval freeze-test-gate-spec  # BEFORE any TEST media
    python3 -m scripts.eval.r19_t7_locked_test_eval stage-test-media       # 91 + 30 TEST clips only
    python3 -m scripts.eval.r19_t7_locked_test_eval smoke-preflight        # 3 DEV clips, bit-identical
    python3 -m scripts.eval.r19_t7_locked_test_eval score-test             # CLIPDET once, 121 clips
    python3 -m scripts.eval.r19_t7_locked_test_eval evaluate-test          # G_TEST_1-5 + decision
    python3 -m scripts.eval.r19_t7_locked_test_eval report                 # docs/ai report (untracked)

Applies `r19_t7_implementation_plan.md` (Rev 2, Architect PASS WITH FIXES Changes 1-3).
Only C_R19_12 is evaluated (Change 1); C_R19_05 is never decided on any TEST clip. B7 is
UNAVAILABLE_NOT_SCORED on all 121 TEST clips, so C_R19_12 runs in its CLIPDET fallback
configuration, C12_FALLBACK_ONLY_EVALUATION (Change 2). R18-LOCKED_TEST is loaded by this
module's own R19-T7 loader, never through r18_t3_freeze_split.load_partition (Change 3).
Production (apps/*, r9-v5.0.0) is never modified; the outcome is a record for Architect review.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import socket
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t7_locked_test_eval`
    sys.path.insert(0, str(_SCRIPTS))

from eval import r18_t3_freeze_split as t3  # noqa: E402
from eval import r18_t4_characterize as t4  # noqa: E402
from eval import r19_t1_admit as t1  # noqa: E402
from eval import r19_t2_integrate as t2  # noqa: E402
from eval import r19_t2_mac_pilot as mp  # noqa: E402
from eval import r19_t3_characterize as t3c  # noqa: E402
from eval import r19_t4_expand_and_validate as t4v  # noqa: E402
from eval import r19_t5_challenger_construction as t5  # noqa: E402
from eval import r19_t6_val_gate as t6  # noqa: E402

REPO = t2.REPO
MODULE = "scripts.eval.r19_t7_locked_test_eval"
TASK_ID = "R19-T7"
AUTHORITY = ("r19_t7_implementation_plan.md (Rev 2, Architect PASS WITH FIXES Changes 1-3, "
             "2026-11-30)")
SCHEMA_SPEC = "r19-t7-preregistered-test-gate-spec-1"
SCHEMA_SCORES = "r19-t7-locked-test-detector-scores-1"
SCHEMA_METRICS = "r19-t7-locked-test-evaluation-metrics-1"
SCHEMA_DECISION = "r19-t7-promotion-decision-1"
SEED = 20261202
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
ALPHA = 0.05
AI, REAL = t3.VERIFIED_AI, t3.VERIFIED_REAL
CLIPDET, SUCCESS = t2.CLIPDET, t2.SUCCESS
NOT_SCORED, NOT_EVALUABLE = t5.NOT_SCORED, t5.NOT_EVALUABLE
DETECTED, NEGATIVE, ABSTAIN_U, DECIDED = t5.DETECTED, t5.NEGATIVE, t5.ABSTAIN_U, t5.DECIDED
LIMITED = "LIMITED_EXTERNAL_VALIDATION"
SMOKE_MISMATCH = t3c.SMOKE_MISMATCH
Refusal = t1.Refusal


class PartitionAuthorizationError(Refusal):
    """R18-LOCKED_TEST requested for a purpose other than R19-T7."""


LOCKED_TEST, TEST = t3.LOCKED_TEST, "TEST"
R18, EXT = "R18-LOCKED_TEST", "R19-EXT-AI-TEST"
EXT_VS = f"{EXT}_VS_{R18}_REAL"
EXPECTED_SIZES = {R18: (44, 47), EXT: (30, 0)}  # (AI, REAL)
EXPECTED_CLUSTERS = {AI: 31, REAL: 43}  # R18-LOCKED_TEST, 74 in total
EXPECTED_FACE = {AI: 10, REAL: 32}  # R18-LOCKED_TEST face_present == true
GENERATOR_FAMILIES = {"Hailuo/MiniMax": 8, "Kling": 8, "Luma": 7, "Pika": 6, "Runway": 7,
                      "Sora": 3, "Veo": 5}
EXT_GROUPS = {"nfi_t2v_provider_pixverse": ("PixVerse", 15), "nfi_t2v_provider_sora": ("Sora", 15)}
PURPOSE = "R19-T7"
ACTIVE_RULESET = "r9-v5.0.0"

# --- paths ------------------------------------------------------------------------------------------

SPEC = t2.SPECS / "r19_t7_preregistered_test_gate_spec.json"
SCORES_NAME = "r19_t7_locked_test_detector_scores.json"
METRICS_NAME = "r19_t7_locked_test_evaluation_metrics.json"
DECISION_NAME = "r19_t7_promotion_decision.json"
SEAL_KEY = {SCORES_NAME: "scores_sha256", METRICS_NAME: "metrics_sha256",
            DECISION_NAME: "decision_sha256"}
PUBLISHED = {SCORES_NAME: t2.BASELINES / SCORES_NAME, METRICS_NAME: t2.BASELINES / METRICS_NAME,
             DECISION_NAME: t2.SPECS / DECISION_NAME}
REPORT = REPO / "docs/ai/r19_t7_locked_test_evaluation_report.md"
SEALS = Path.home() / "deepguard-private-archive/r19-t7-original-seals"
WORK = Path.home() / "deepguard-r19-t7-work"
TEST_CORPUS = Path.home() / "deepguard-r19-t7-test-corpus"
R18_DIR, EXT_DIR = "r18_locked_test", "r19_ext_ai_test"
DEV_CORPUS = t3c.CORPUS
SEALED_MEDIA = t4v.SEALED_MEDIA
BACKUP_TAR = mp.BACKUP_TAR
DISK_STOP_GIB = 160.0
CHUNK = 19
FAILED_SHARE = 0.05

# --- the 13 sealed upstream inputs (task packet Step 0, plan section 2.1) -----------------------------

RISK_ENGINE, R18_FREEZE = t5.RISK_ENGINE, t5.R18_FREEZE
R19_T4_FREEZE, T5_REGISTRY = t6.R19_T4_FREEZE, t6.T5_REGISTRY
T6_SPEC = "scripts/eval/specs/r19_t6_preregistered_val_gate_spec.json"
T6_SCORES = "scripts/eval/baselines/r19_t6_val_detector_scores.json"
T6_METRICS = "scripts/eval/baselines/r19_t6_val_evaluation_metrics.json"
T6_DECISION = "scripts/eval/specs/r19_t6_val_eligibility_decision.json"
R18_FREEZE_FILE = "7b1d7007c4892cca498269ef92eb95be7c6272f51520801df157ab846de7cd94"
R18_MANIFEST = "8197e0243f441865c00f28ef56132c47afb155079d3cf63b80424c85981f694b"
T6_DECISION_SHA = "2e65899ad7b84ab291ff82921e63534e2f2891882f3ea3057dcec0c0441dc6c2"
T6_DECISION_PUB = "0401144acb60b2d58bcd3f690568b6dac42e8d4c11b37bf522904b618e1e3d36"
T6_DECISION_FILE = "96a52d5312544aaa87a8189b2441c4bf9a84b6caaf3c0a574c5046027cd21a14"
UPSTREAM = (  # (path, seal key, sealed value, publication_sha256 or None); 19 checks, 13 files
    (RISK_ENGINE, "file_sha256",
     "ec37f87859066b899ea030c01b115b5bfbd8040c71f327910f458298a4b59f48", None),
    (R18_FREEZE, "manifest_sha256", R18_MANIFEST, None),
    (R18_FREEZE, "file_sha256", R18_FREEZE_FILE, None),
    ("scripts/eval/specs/r19_t1_candidate_shortlist.json", "shortlist_sha256",
     "ecc68a5d56e15a39488718b92a1dfd1935d5b5e2dc9bbc161c8a702e471be3cb", None),
    ("scripts/eval/specs/r19_t2_mac_cpu_manifest.json", "mac_manifest_sha256",
     "d14a95e3f3a4ba1c7e2414aefbd823f1e437c6faebc7cea60bfa63ada181056b", None),
    (t6.SUPPLEMENTAL, "supplemental_sha256",
     "7480be2df41cd3696c41c4ad8391431f78c5c6a339258ada4e2a4956990aac3e", None),
    (R19_T4_FREEZE, "freeze_sha256",
     "8e95f4cbf47d4e00d17aa4c841ffc5eb571586881761091429b6fae53e921ce7",
     "d1e78b4389cb613cd8e347948751cd68e7e92b4663892f931180e87cd003ad73"),
    (t6.T5_SPEC, "spec_sha256",
     "5f5bca33bde96da3450a700ae60b5fb1019feb1504e8674dea23ff5d274d9c4d", None),
    (t6.T5_SPEC, "file_sha256",
     "1aabe4c1b98b2a0061b9c047d7fdc8f64be14fa59290302d3e914cb04869f820", None),
    (T5_REGISTRY, "registry_sha256",
     "d16276fd775ed4289d471abf3fe1540cf0aa82d2d5b7b086e08125f8acb4d187",
     "85ecfee8364ac68d134d594e64231743bc981adb88ddd806c600c58fca54faa4"),
    (t6.T5_METRICS, "metrics_sha256",
     "665ffe5d85492ef2943c1d0c814c1ae535a7680d0212a3dfdfa7b01885f00682",
     "e240e484d991c59fb72ca7b9944b10d5745a231ab24802d0d6163d618de87545"),
    (T6_SPEC, "gate_spec_sha256",
     "58cc73493eae0bf21f264c044066da4095c9bc77ab6005de8509577a9c8500d6", None),
    (T6_SPEC, "file_sha256",
     "b839a4d996a8ed991070e9e43462460eb180eefd09931398449cba7526a7cd64", None),
    (T6_SCORES, "scores_sha256",
     "27f3a4634a9d1d7ca114de87891bdd231e6aee5375bfbdaf92e1be02d12bd483",
     "32d00c4089ca054b96705610b1db2bfa90d2278f5335946724152d818af97310"),
    (T6_SCORES, "file_sha256",
     "bba40da41d506d56a291e5c5508c09c752d9489733b4b9167da860fdc40f2a00", None),
    (T6_METRICS, "metrics_sha256",
     "6a1273222af1b07150c8fd8f6b9af8a647d71785e935e3e31c3c09806db9d67e",
     "a54e0bab10b2b631bb047507f7dd0f3cdb3173bb93e39523cb56d70483c19645"),
    (T6_METRICS, "file_sha256",
     "065ffc0b7aedfb17ecc33494dd53cddad6fe6a03d50f8a090e69c869d4609475", None),
    (T6_DECISION, "decision_sha256", T6_DECISION_SHA, T6_DECISION_PUB),
    (T6_DECISION, "file_sha256", T6_DECISION_FILE, None),
)

# --- the single evaluated challenger (Change 1) and its fallback mode (Change 2) ------------------------

C12, C05 = t6.C12, t6.C05
CHALLENGERS = (C12,)  # M = 1
PARAMS = t6.FROZEN_PARAMS[C12]  # replayed bit for bit from the R19-T5 registry (check_registry)
PRIMARY, BACKUP = t6.PRIMARY, t6.BACKUP
FALLBACK_MODE = "C12_FALLBACK_ONLY_EVALUATION"
TAU_TRIM_EQUIV = 0.6429980780397144  # z_mean + tau * z_std, the plan's stated equivalent
ACTIVE_BRANCH = ("CLIPDET_POOL_TRIM_TOP1_FALLBACK_ONLY (z_clip_trim1 >= 2.9541175640695507 <=> "
                 "POOL_TRIM_TOP1 >= 0.6429980780397144)")
SCOPE_LIMIT = ("Passing G_TEST_1-G_TEST_5 provides fallback-only evidence for Architect review and "
               "does NOT establish production promotion eligibility for the complete CLIPDET+B7 "
               "C_R19_12 rule, whose B7 contribution is untested on LOCKED_TEST.")
DISCLOSURE = {
    "evaluation_mode": FALLBACK_MODE, "evaluated_challenger_id": C12,
    "evaluated_challenger_designation": PRIMARY,
    "backup_c05_id": C05, "backup_c05_status": BACKUP, "c05_evaluated_on_locked_test": False,
    "b7_test_status": NOT_SCORED, "b7_hinge_contribution_tested_on_locked_test": False,
    "active_decision_branch": ACTIVE_BRANCH,
    "full_c12_promotion_eligibility_claim_permitted": False,
    "promotion_eligibility_scope_limit": SCOPE_LIMIT,
}

# --- counterfactual production reference ---------------------------------------------------------------

REF = "REF_R9_V5_0_0_TEST_NO_SVD_NO_B7"
REF_EXPECTED = {R18: {REAL: {"R9-301": 47}, AI: {"R9-301": 44}}, EXT: {AI: {"R9-301": 30}}}
REF_LABEL = ("Unscored-detector COUNTERFACTUAL of apps/api/app/risk_engine.py::evaluate_v5(svd=None, "
             "face=None, lip=None) (D_TOTAL_V5 = 2) on the TEST partitions; NOT an observed "
             "operational production baseline: neither NVIDIA SVD nor B7 nor LipForensics was run "
             "on any TEST clip.")
COMPARISON_INTERPRETATION = (
    "Measures improvement over the counterfactual evaluate_v5 behavior on R18-LOCKED_TEST when no "
    "production detector is scored (91/91 INCONCLUSIVE, 0/44 AI detected); does not measure "
    "superiority over a fully operational production deployment.")

# --- the binding gates (plan section 3.2) ------------------------------------------------------------------

GATES = {
    "G_TEST_1": f"{R18} REAL: decided_real == 0 -> NOT_EVALUABLE FAIL; else observed_fp == 0 "
                "(conditional_fpr_on_decided_real == 0.0 on 47 REAL controls)",
    "G_TEST_2": f"{R18} REAL decided_real >= 43/47 AND {R18} AI decided_ai >= 40/44 AND {EXT} "
                "decided_ai >= 27/30 (each decision coverage >= 0.90)",
    "G_TEST_3": f"{R18} AI observed_tp >= 11 of 44 AND exact two-sided paired sign test vs {REF} "
                "p_sign < 0.05 (M = 1, p_holm == p_sign) AND 1,000-replicate paired "
                "cluster-bootstrap 95% CI lower bound of delta_recall > 0.0 (seed 20261202)",
    "G_TEST_4": f"{R18} AI generator_families_with_tp_ge_1 >= 4 of the 7 families "
                "(Hailuo/MiniMax, Kling, Luma, Pika, Runway, Sora, Veo)",
    "G_TEST_5": f"{LIMITED}: {EXT} decided_ai >= 27/30 AND observed_tp >= 2 of 30",
}
NO_PROMOTION, FALLBACK_REVIEW = "NO_PROMOTION", "FALLBACK_ONLY_EVIDENCE_FOR_ARCHITECT_REVIEW"
OUTCOMES = {
    "any_gate_fails": {"verdict": NO_PROMOTION, "action": "RETAIN_PRODUCTION_UNMODIFIED",
                       "full_c12_promotion_eligibility_established": False,
                       "c12_fallback_review_proposal_eligible": False,
                       "active_production_ruleset": ACTIVE_RULESET, "production_modified": False},
    "all_gates_pass": {"verdict": FALLBACK_REVIEW, "evaluation_mode": FALLBACK_MODE,
                       "action": "RETAIN_PRODUCTION_UNMODIFIED_SUBMIT_ARCHITECT_REVIEW_PROPOSAL",
                       "full_c12_promotion_eligibility_established": False,
                       "c12_fallback_review_proposal_eligible": True,
                       "active_production_ruleset": ACTIVE_RULESET, "production_modified": False},
}
CAVEATS = [
    {"id": "B7_UNTESTED_FALLBACK_LIMITATION",
     "text": f"The B7 hinge term of C_R19_12 was {NOT_SCORED} (0.0) on all 121 TEST clips; only the "
             "CLIPDET fallback rule (POOL_TRIM_TOP1 >= 0.6429980780397144) was tested on "
             "LOCKED_TEST."},
    {"id": "AGENTS_PRINCIPLE_11_SEPARATION",
     "text": "The C_R19_12 hinge sums standardized scores across detectors; risk_engine.py "
             "(r9-v5.0.0) and AGENTS.md Principle 11 compare each calibrated detector against its "
             "own threshold. A production proposal would need Architect approval as an independent "
             "CLIPDET signal rule, not a composite CLIPDET + B7 score."},
    {"id": "RAPIDATA_PUBLISHER_CONCENTRATION",
     "text": "All 44 R18-LOCKED_TEST AI clips come from Rapidata preference collections (36 "
             "Moonvalley-Marey, 8 Seedance-1-Pro); 42 of 47 REAL clips come from microsoft/VCD "
             "(25) and google/youtube-ugc (17)."},
    {"id": "HARD_NEGATIVE_BLUR_BITRATE_VULNERABILITY",
     "text": "On R19-HN-DEV, sigma 2.5 Gaussian blur (HN_MOTION_DEFOCUS_BLUR) and 400 kbps "
             "(HN_LOW_BITRATE_400K) produced 4/251 (1.59%) REAL false positives at C_R19_12's "
             "threshold; no R19-HN-TEST partition exists."},
    {"id": "PLATFORM_LINEAGE_BOUNDARY",
     "text": "All R19 CLIPDET scores and thresholds are bound to r19-mac-cpu-eval-v1 (linux/arm64 "
             "CPU, torch 2.13.0+cpu fp32, ffmpeg 7.1.5) and are not bit-identical to linux/amd64 "
             "CUDA (R19-T2-MAC CROSS_PLATFORM_MISMATCH)."},
]


# --- preregistered TEST gate specification (sealed before any TEST media) -------------------------------

def spec_body():
    cand = t5.CAND_BY_ID[C12]
    return {
        "schema": SCHEMA_SPEC, "task_id": TASK_ID, "authority": AUTHORITY,
        "upstream_digests": [{"path": p, "key": k, "sealed": v, "publication_sha256": pub}
                             for p, k, v, pub in UPSTREAM],
        "sealed_before": "any R18-LOCKED_TEST or R19-EXT-AI-TEST media is staged, restored or "
                         "scored",
        "partitions": {
            R18: {"source": f"{R18_FREEZE} split == 'LOCKED_TEST'",
                  "loader": "load_r18_locked_test_for_r19_t7(purpose='R19-T7'); never "
                            "r18_t3_freeze_split.load_partition(purpose='R18-T6') (Change 3)",
                  "cases": 91, "ai": 44, "real": 47, "clusters": {"ai": 31, "real": 43},
                  "generator_families": GENERATOR_FAMILIES,
                  "staged": f"~/deepguard-r19-t7-test-corpus/{R18_DIR}/"},
            EXT: {"source": f"{R19_T4_FREEZE} split == 'TEST'", "cases": 30, "ai": 30, "real": 0,
                  "provider_groups": {k: {"family": f, "n": n} for k, (f, n) in
                                      EXT_GROUPS.items()},
                  "label": LIMITED, "staged": f"~/deepguard-r19-t7-test-corpus/{EXT_DIR}/"},
            "separation": "the two partitions are staged, scored and evaluated separately; never "
                          "merged into one metric",
            "never_staged": ["any DEV or VAL record"]},
        "inference": {"new": f"{CLIPDET} only, once, on the 121 TEST clips, r19-mac-cpu-eval-v1 "
                             f"({t3c.MAC_IMAGE} {t3c.MAC_IMAGE_ID}, --network none, --cpus 8.0, "
                             "--memory 6g, RSS ceiling 5500.0 MB)",
                      "smoke_preflight": "3 frozen DEV smoke clips must reproduce "
                                         "r19_t2_mac_supplemental_results.json run 1 bit for bit "
                                         "(max_abs_diff == 0.0) before any TEST clip is scored",
                      "never_run": ["B7", "LipForensics", "D3", "CORVI", "NVIDIA SVD"],
                      "b7_on_test": NOT_SCORED},
        "challenger": {"id": C12, "designation": PRIMARY, "family": cand["family"],
                       "pool": cand["pool"], "kind": cand["kind"],
                       "rule": t5.CANDIDATE_RULES[C12], "parameters": PARAMS,
                       "source": f"{T5_REGISTRY} candidates[].parameters (bit for bit); selected "
                                 f"in {T6_DECISION}"},
        "not_evaluated": {"id": C05, "status": BACKUP, "c05_evaluated_on_locked_test": False,
                          "statement": "No C_R19_05 decision or metric is computed or reported "
                                       "on R18-LOCKED_TEST or R19-EXT-AI-TEST (Change 1)."},
        "multiplicity": {"evaluated_challengers": 1, "adjustment": "none (M = 1, p_holm == p_sign)"},
        "c12_fallback_only_disclosure": DISCLOSURE,
        "fallback_rule": {"S(v)": "(POOL_TRIM_TOP1(v) - z_mean) / z_std + 0.0 (B7 term = 0.0)",
                          "detected": "S(v) >= tau_clip (r19_t5_challenger_construction.decide, "
                                      "unchanged)",
                          "equivalent": f"POOL_TRIM_TOP1(v) >= {TAU_TRIM_EQUIV!r}",
                          "decided": f"{CLIPDET} status == SUCCESS"},
        "reference": {"id": REF, "label": REF_LABEL,
                      "engine": f"{RISK_ENGINE}::evaluate_v5(svd=None, face=None, lip=None), "
                                f"{ACTIVE_RULESET}, loaded by path, unchanged",
                      "constants": {"D_TOTAL_V5": t5.D_TOTAL_V5},
                      "expected_rule_census": REF_EXPECTED,
                      "expected_r18_locked_test": {"inconclusive": 91, "decided_real": 0,
                                                   "decided_ai": 0, "observed_tp": 0,
                                                   "conditional_fpr_on_decided_real":
                                                       NOT_EVALUABLE},
                      "comparison_interpretation": COMPARISON_INTERPRETATION},
        "metrics": {
            "real": ["total_real", "decided_real", "abstained_real_detector_unavailable",
                     "real_decision_coverage", "real_abstention_rate", "observed_fp",
                     "conditional_fpr_on_decided_real (null + NOT_EVALUABLE if decided_real == 0)",
                     "fpr_cp95 two-sided exact Clopper-Pearson", "fpr_one_sided_95_upper",
                     "unconditional_fp_rate", "observed_fp by source_collection_id, "
                     "capture_domain, face_present"],
            "ai": ["total_ai", "decided_ai", "abstained_ai_detector_unavailable",
                   "ai_decision_coverage", "ai_abstention_rate", "observed_tp",
                   "conditional_tpr_on_decided_ai (+ CP 95%)",
                   "unconditional_end_to_end_ai_recall (+ CP 95% + cluster bootstrap 95%)",
                   "recall by generator family / provider group",
                   "generator_families_with_tp_ge_1"],
            "discrimination": {"auroc_auprc": "class-stratified cluster bootstrap 95%",
                               "score": "S(v) = z_clip_trim1 (fallback)",
                               "views": [f"{R18} (44 AI vs 47 REAL)",
                                         f"{EXT} vs {R18} REAL (30 vs 47, {LIMITED})"],
                               "rows": "CLIPDET SUCCESS only"},
            "paired": {"vs": REF, "on": f"{R18} AI (44)",
                       "sign_test": "scipy.stats.binomtest(n10, n10 + n01, 0.5, two-sided); "
                                    "p = 1.0 when n10 + n01 == 0",
                       "bootstrap": "delta_recall over whole R18-LOCKED_TEST AI source clusters",
                       "comparison_interpretation": COMPARISON_INTERPRETATION},
            "bootstrap": {"replicates": N_BOOTSTRAP, "seed": SEED, "ci": "percentile 2.5/97.5",
                          "unit": "whole source_cluster_id clusters (R19-EXT-AI-TEST has 2)"}},
        "gates": GATES, "gate_arithmetic": "exact integer comparisons",
        "decision_outcomes": OUTCOMES,
        "architect_review_caveats": CAVEATS,
        "no_automatic_authorization": "No outcome changes production, r9-v5.0.0, apps/* or any "
                                      "threshold in use; FALLBACK_ONLY_EVIDENCE_FOR_ARCHITECT_REVIEW "
                                      "is a proposal for Architect review only.",
    }


def build_spec():
    body = spec_body()
    body["test_gate_spec_sha256"] = t2.canonical_sha256(body, key="test_gate_spec_sha256")
    return body


def verify_spec(path=None):
    """The sealed TEST gate spec must exist, verify, and equal what this code would evaluate."""
    path = Path(path or SPEC)
    if not path.exists():
        raise Refusal("TEST gate spec not sealed: run freeze-test-gate-spec before anything else")
    sealed = json.loads(path.read_text())
    if t2.canonical_sha256(sealed, key="test_gate_spec_sha256") != \
            sealed.get("test_gate_spec_sha256"):
        raise Refusal("TEST gate spec seal does not verify")
    if sealed != build_spec():
        raise Refusal("code differs from the sealed TEST gate spec")
    return sealed["test_gate_spec_sha256"]


def test_media_present(corpus=None):
    root = Path(corpus or TEST_CORPUS)
    return root.exists() and any(p.is_file() for p in root.rglob("*"))


def freeze_spec(path=None, corpus=None, seals=None, scores_pub=None):
    """Seal the spec; refuse once any TEST media or TEST score exists (seal-before-open)."""
    if test_media_present(corpus):
        raise Refusal("TEST media already staged; the TEST gate spec must be sealed before")
    if Path(scores_pub or PUBLISHED[SCORES_NAME]).exists() or \
            (Path(seals or SEALS) / SCORES_NAME).exists():
        raise Refusal(f"{SCORES_NAME} already exists; the TEST gate spec must be sealed before")
    path = Path(path or SPEC)
    payload = build_spec()
    text = t1.dumps(payload)
    if path.exists() and path.read_text() != text:
        raise Refusal("a different TEST gate spec is already sealed; refusing to overwrite")
    path.write_text(text)
    return payload["test_gate_spec_sha256"]


# --- Step 0: upstream integrity, preflight --------------------------------------------------------------

def verify_upstream(repo=REPO, table=UPSTREAM):
    return t6.verify_upstream(repo, table)


def check_disk():
    free = t5.free_gib()
    if free < DISK_STOP_GIB:
        raise Refusal(f"free disk {free:.1f} GiB < {DISK_STOP_GIB} GiB")
    return round(free, 1)


def check_registry(repo=REPO):
    reg = json.loads((Path(repo) / T5_REGISTRY).read_text())
    got = next(c["parameters"] for c in reg["candidates"] if c["id"] == C12)
    if got != PARAMS:
        raise Refusal("C_R19_12 parameters differ from the sealed R19-T5 registry")
    return True


def verify_ai_shared(run=mp._run):
    """PASS, or the Architect-approved deviation: the only FAIL is the script's own 170 GiB disk
    gate while free disk stays >= 160 GiB (R19-T3 precedent). Anything else fails closed."""
    r = run([str(t3c.AI_SHARED_VERIFY)])
    lines = r.stdout.splitlines()
    ok = sum(ln.startswith("OK") for ln in lines)
    fails = [ln for ln in lines if ln.startswith("FAIL")]
    if not fails and not r.returncode and "AI_SHARED_VERIFY: PASS" in r.stdout:
        return {"ok": ok, "fail": 0, "result": "PASS"}
    if len(fails) == 1 and re.match(r"FAIL\s+disk gate: [\d.]+ GiB < 170 GiB$", fails[0]):
        return {"ok": ok, "fail": 1, "failed_check": fails[0].split("  ", 1)[-1],
                "result": "ACCEPTED_OPERATIONAL_DEVIATION_DISK_GATE",
                "floor_gib": DISK_STOP_GIB, "free_gib": check_disk()}
    raise Refusal(f"ai-shared-verify.sh failed ({ok} OK / {len(fails)} FAIL, exit {r.returncode})")


def verify_preflight(run=mp._run, image_check=mp.image_id_of):
    up = verify_upstream()
    check_registry()
    load_r18_locked_test_for_r19_t7()
    return {"upstream": up, "ai_shared_verify": verify_ai_shared(run),
            "images": t3c.verify_images(image_check), "free_gib": check_disk()}


# --- the R19-T7 LOCKED_TEST loader (Change 3) ------------------------------------------------------------

def load_r18_locked_test_for_r19_t7(freeze_path=None, t6_decision_path=None, purpose=PURPOSE):
    """The 91 R18-LOCKED_TEST records, for R19-T7 only. Never calls t3.load_partition."""
    if purpose != PURPOSE:
        raise PartitionAuthorizationError(
            "LOCKED_TEST loader in R19-T7 requires purpose == 'R19-T7'")
    raw = Path(t6_decision_path or REPO / T6_DECISION).read_bytes()
    dec = json.loads(raw)
    if t1.sha256_bytes(raw) != T6_DECISION_FILE or dec.get("decision_sha256") != T6_DECISION_SHA \
            or not mp.seal_ok(dec, "decision_sha256") or \
            dec.get("publication_sha256") != T6_DECISION_PUB:
        raise PartitionAuthorizationError("r19_t6_val_eligibility_decision.json does not verify")
    if dec["selection"]["selected_for_r19_t7_locked_test"] != C12:
        raise PartitionAuthorizationError("R19-T6 did not select C_R19_12 for LOCKED_TEST")
    raw = Path(freeze_path or REPO / R18_FREEZE).read_bytes()
    freeze = json.loads(raw)
    if t1.sha256_bytes(raw) != R18_FREEZE_FILE:
        raise Refusal("r18_t3_freeze.json file_sha256 does not verify")
    if t3.manifest_digest(freeze["records"]) != R18_MANIFEST or \
            freeze.get("manifest_sha256") != R18_MANIFEST:
        raise Refusal("r18_t3_freeze.json manifest_sha256 does not verify")
    recs = [r for r in freeze["records"] if r["split"] == LOCKED_TEST]
    n = Counter(r["ground_truth"] for r in recs)
    clusters = {y: len({r["source_cluster_id"] for r in recs if r["ground_truth"] == y})
                for y in (AI, REAL)}
    if len(recs) != 91 or (n[AI], n[REAL]) != EXPECTED_SIZES[R18] or \
            clusters != EXPECTED_CLUSTERS or len({r["source_cluster_id"] for r in recs}) != 74:
        raise Refusal(f"R18-LOCKED_TEST census differs: {dict(n)}, clusters {clusters}")
    if any(r["split"] != LOCKED_TEST or not re.fullmatch(r"[0-9a-f]{64}", r["sha256"])
           for r in recs):
        raise Refusal("R18-LOCKED_TEST record with a bad split or sha256")
    return sorted(recs, key=lambda r: r["sha256"])


def ext_test_records(repo=REPO):
    recs = [r for r in json.loads((Path(repo) / R19_T4_FREEZE).read_text())["records"]
            if r["split"] == TEST]
    got = Counter((r["cohort"], r["ground_truth"], r["source_cluster_id"], r["generator_family"],
                   r["binary_eval_eligibility"]) for r in recs)
    want = {(EXT, AI, k, f, t4v.PRIMARY_BIN): n for k, (f, n) in EXT_GROUPS.items()}
    if got != want or any(r["split"] != TEST for r in recs):
        raise Refusal(f"R19-EXT-AI-TEST records differ from the frozen 30 NFI clips: {got}")
    return sorted(recs, key=lambda r: r["sha256"])


def staged_allowlist(repo=REPO):
    """{staged relative path: sha256} for exactly the 121 TEST clips, two separate subtrees."""
    out = {f"{R18_DIR}/{r['canonical_path']}": r["sha256"]
           for r in load_r18_locked_test_for_r19_t7()}
    out.update({f"{EXT_DIR}/{r['canonical_path']}": r["sha256"] for r in ext_test_records(repo)})
    if len(out) != 121:
        raise Refusal(f"TEST allowlist has {len(out)} entries, not 121")
    return out


def non_test_shas(repo=REPO):
    r18 = json.loads((Path(repo) / R18_FREEZE).read_text())["records"]
    r19 = json.loads((Path(repo) / R19_T4_FREEZE).read_text())["records"]
    return {r["sha256"] for r in r18 + r19 if r["split"] not in (LOCKED_TEST, TEST)}


# --- stage-test-media -------------------------------------------------------------------------------------

def verify_test_corpus(corpus, allow, repo=REPO):
    """Exactly the 121 allowlisted TEST files with their frozen sha256, and no DEV or VAL file."""
    corpus = Path(corpus)
    extra = sorted(t6.files_under(corpus) - set(allow))
    if extra:
        raise Refusal(f"TEST corpus holds non-allowlisted files: {extra[:3]}")
    bad = [rel for rel, sha in sorted(allow.items())
           if not (corpus / rel).is_file() or t2.sha256_file(corpus / rel) != sha]
    if bad:
        raise Refusal(f"{len(bad)} TEST files missing or failing sha256: {bad[:3]}")
    if set(allow.values()) & non_test_shas(repo):
        raise Refusal("a DEV or VAL sha256 is in the TEST allowlist")
    return {"test_files_verified": len(allow), "dev_or_val_files": 0,
            R18: sum(k.startswith(R18_DIR + "/") for k in allow),
            EXT: sum(k.startswith(EXT_DIR + "/") for k in allow)}


def stage_test_media(repo=REPO, corpus=None, tar_path=None, sealed_media=None, spec_path=None,
                     allow=None, r18=None, ext=None):
    """Stream only the 91 R18-LOCKED_TEST members out of the backup tar (others are skipped by
    header name) and copy only the 30 R19-EXT-AI-TEST files. Every file is pinned by sha256."""
    verify_spec(spec_path)
    corpus, tar_path = Path(corpus or TEST_CORPUS), Path(tar_path or BACKUP_TAR)
    sealed_media = Path(sealed_media or SEALED_MEDIA)
    r18 = r18 or {r["canonical_path"]: r["sha256"] for r in load_r18_locked_test_for_r19_t7()}
    ext = ext or {r["canonical_path"]: r["sha256"] for r in ext_test_records(repo)}
    allow = allow or staged_allowlist(repo)
    extra = sorted(t6.files_under(corpus) - set(allow))
    if extra:
        raise Refusal(f"TEST corpus holds non-allowlisted files: {extra[:3]}")
    counts = {"r18_locked_test_written": 0, "ext_test_written": 0}
    todo = {rel for rel, sha in r18.items() if not (
        (corpus / R18_DIR / rel).is_file() and t2.sha256_file(corpus / R18_DIR / rel) == sha)}
    if todo:
        if not tar_path.is_file():
            raise Refusal(f"backup archive {tar_path} not found (mount the backup drive)")
        with tarfile.open(tar_path, mode="r:") as tar:
            for m in tar:
                name = m.name
                rel = name[len(t3c.ARCHIVE_CORPUS):] if name.startswith(t3c.ARCHIVE_CORPUS) \
                    else None
                if rel not in todo:
                    continue
                if not m.isreg():
                    raise Refusal(f"TEST member {name} is not a regular file")
                dest = mp.safe_destination(corpus / R18_DIR, rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_name(dest.name + ".r19t7.part")
                h = hashlib.sha256()
                with tar.extractfile(m) as src, open(part, "wb") as f:
                    for block in iter(lambda: src.read(1 << 22), b""):
                        h.update(block)
                        f.write(block)
                if h.hexdigest() != r18[rel]:
                    part.unlink()
                    raise Refusal(f"PIN_MISMATCH_SHA256: {rel}")
                part.chmod(0o644)
                part.replace(dest)
                todo.discard(rel)
                counts["r18_locked_test_written"] += 1
                if not todo:
                    break
        if todo:
            raise Refusal(f"{len(todo)} LOCKED_TEST clips not in the archive: {sorted(todo)[:3]}")
    for rel, sha in ext.items():
        dest = corpus / EXT_DIR / rel
        if dest.is_file() and t2.sha256_file(dest) == sha:
            continue
        src = sealed_media / rel
        if t2.sha256_file(src) != sha:
            raise Refusal(f"sealed R19-EXT-AI-TEST file {rel} fails its sha256")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        counts["ext_test_written"] += 1
    return {**verify_test_corpus(corpus, allow, repo), "counts": counts}


# --- smoke-preflight (CLIPDET only) -------------------------------------------------------------------------

def command(clips, name, corpus):
    return t6.command(clips, name, corpus)  # refuses to mount the sealed media directory


def smoke_preflight(launch=mp.run_container, corpus=None, work=None, image_check=mp.image_id_of,
                    refs=None, spec_path=None):
    """The 3 DEV smoke clips must reproduce the sealed Mac Run 1 CLIPDET scores bit for bit."""
    verify_spec(spec_path)
    corpus, work = Path(corpus or DEV_CORPUS), Path(work or WORK)
    if image_check(t3c.MAC_IMAGE) != t3c.MAC_IMAGE_ID:
        raise Refusal(f"{t3c.MAC_IMAGE} is not {t3c.MAC_IMAGE_ID}")
    clips = t3c.smoke_clips()
    for c in clips:
        if t2.sha256_file(corpus / c["canonical_path"]) != c["sha256"]:
            raise Refusal(f"smoke clip {c['sha256'][:12]} fails its sha256")
    ref = refs or t3c.sealed_references()[CLIPDET]
    name = "r19t7-clipdet-smoke"
    cmd = command(clips, name, corpus)
    got, err, wall = launch(cmd, name, t3c.CONTAINER_TIMEOUT_S)
    rec = {"gate": "R19-T7 CLIPDET smoke preflight", "eval_contract_id": t3c.EVAL_CONTRACT_ID,
           "image_id": t3c.MAC_IMAGE_ID, "reference": ref["source"], "clips": clips,
           "docker_command_prefix": t3c.command_prefix(cmd), "container_wall_s": wall,
           "rss_ceiling_mb": t3c.RSS_CEILING_MB[CLIPDET], "verdict": None}
    try:
        rec["peak_rss_mb"] = t3c.check_container(CLIPDET, got, err)
        cmp = t3c.bit_identical(got["results"], ref["rows"])
        rec.update(comparison=cmp, isolation=got["isolation"], environment=got["environment"])
        if not cmp["bit_identical"] or cmp["max_abs_diff"] != 0.0:
            raise Refusal(f"{cmp['mismatches'][:3]} (max_abs_diff {cmp['max_abs_diff']})")
    except Refusal as e:
        rec["verdict"] = f"{SMOKE_MISMATCH}: {e}"
        t3c.write_private(work / "smoke_preflight.json", rec)
        raise Refusal(f"{SMOKE_MISMATCH}: {e}") from None
    rec["verdict"] = "PASS"
    t3c.write_private(work / "smoke_preflight.json", rec)
    return rec


# --- score-test -------------------------------------------------------------------------------------------------

def score_chunks(pending, launch, work, corpus, failed_limit):
    """Resumable: chunks of 19, one ephemeral container each, append-only JSONL."""
    log = Path(work) / "score" / f"{CLIPDET}.jsonl"
    entries = t3c.read_jsonl(log)
    done = {r["sha256"] for r in entries if r["kind"] == "result"}
    chunk_no = 1 + sum(r["kind"] == "chunk" for r in entries)
    failed = sum(r["kind"] == "result" and r["status"] == t2.FAILED for r in entries)
    todo = [c for c in pending if c["sha256"] not in done]
    for i in range(0, len(todo), CHUNK):
        part = todo[i:i + CHUNK]
        name = f"r19t7-clipdet-test-c{chunk_no}"
        cmd = command(part, name, corpus)
        got, err, wall = launch(cmd, name, t3c.CONTAINER_TIMEOUT_S)
        info = {"kind": "chunk", "chunk": chunk_no, "clips": [c["sha256"] for c in part],
                "container_wall_s": wall, "docker_command_prefix": t3c.command_prefix(cmd),
                "error": err}
        try:
            info["peak_rss_mb"] = t3c.check_container(CLIPDET, got, err)
        except Refusal:
            t3c.append_jsonl(log, [info])
            raise
        info.update(isolation=got["isolation"], environment=got["environment"],
                    model_load_s=got["model_load_s"], memory=got["memory"])
        rows = [dict(r, kind="result", chunk=chunk_no) for r in got["results"]]
        t3c.append_jsonl(log, rows + [info])
        failed += sum(r["status"] == t2.FAILED for r in rows)
        if failed > failed_limit:
            raise Refusal(f"{failed} FAILED clips > {failed_limit}; stopping")
        print(f"chunk {chunk_no}: {len(part)} clips {wall:.0f} s, RSS {info['peak_rss_mb']} MB",
              flush=True)
        chunk_no += 1
    entries = t3c.read_jsonl(log)
    return ([r for r in entries if r["kind"] == "result"],
            [r for r in entries if r["kind"] == "chunk"])


CASE_KEYS = t6.R18_KEYS


def test_records(repo=REPO):
    """[(cohort, staged dir, record)] for the 91 + 30 TEST clips, kept apart by cohort."""
    return [(R18, R18_DIR, r) for r in load_r18_locked_test_for_r19_t7()] + \
           [(EXT, EXT_DIR, r) for r in ext_test_records(repo)]


def score_test(launch=mp.run_container, work=None, corpus=None, seals=None, out=None, repo=REPO,
               preflight=None, spec_path=None):
    gate_sha = verify_spec(spec_path)
    work, corpus = Path(work or WORK), Path(corpus or TEST_CORPUS)
    preflight = preflight or t4v.read_json(work / "smoke_preflight.json")
    if not preflight or preflight.get("verdict") != "PASS":
        raise Refusal(f"{SMOKE_MISMATCH}: CLIPDET smoke preflight has not passed")
    upstream = verify_upstream(repo)
    free = check_disk()
    if (Path(seals or SEALS) / SCORES_NAME).exists():
        raise Refusal(f"{SCORES_NAME} is already sealed; TEST is scored once")
    verify_test_corpus(corpus, staged_allowlist(repo), repo)
    recs = test_records(repo)
    pending = sorted(({"canonical_path": f"{d}/{r['canonical_path']}", "sha256": r["sha256"],
                       "role": cohort} for cohort, d, r in recs), key=lambda c: c["sha256"])
    limit = math.ceil(FAILED_SHARE * len(pending))
    results, chunks = score_chunks(pending, launch, work, corpus, limit)
    by = {r["sha256"]: r for r in results}
    if set(by) != {r["sha256"] for _, _, r in recs} or len(results) != 121:
        raise Refusal("scored clips are not exactly the 121 TEST records")
    cases = [dict({k: r.get(k) for k in CASE_KEYS}, cohort=cohort,
                  staged_path=f"{d}/{r['canonical_path']}",
                  detectors={CLIPDET: t3c.detector_entry(by[r["sha256"]],
                                                         str(by[r["sha256"]]["chunk"]))})
             for cohort, d, r in sorted(recs, key=lambda x: (x[0], x[2]["sha256"]))]
    peak = max(c["peak_rss_mb"] for c in chunks)
    payload = {
        "schema": SCHEMA_SCORES, "task_id": TASK_ID, "authority": AUTHORITY,
        "eval_contract_id": t3c.EVAL_CONTRACT_ID, "platform_lineage": t3c.PLATFORM_LINEAGE,
        "test_gate_spec_sha256": gate_sha, "upstream_verified": upstream,
        "free_gib_at_start": free,
        "smoke_preflight": {k: preflight.get(k) for k in ("verdict", "reference", "comparison",
                                                          "peak_rss_mb")},
        "eval_contract": {"image": t3c.MAC_IMAGE, "image_id": t3c.MAC_IMAGE_ID,
                          "resource_flags": mp.RESOURCE_FLAGS,
                          "worker": "r19_t2_mac_pilot._worker (sealed, unchanged)",
                          "corpus_mount": "~/deepguard-r19-t7-test-corpus (read-only)",
                          "cache_mount": f"{t3c.PROFILE}:{t2.CONTAINER_CACHE}:ro",
                          "chunk_size": CHUNK},
        "execution": {"containers": len(chunks), "peak_rss_mb": peak,
                      "rss_ceiling_mb": t3c.RSS_CEILING_MB[CLIPDET],
                      "within_ceiling": peak <= t3c.RSS_CEILING_MB[CLIPDET],
                      "failed_limit": limit, "chunks": chunks},
        "detectors_run": [CLIPDET], "not_run": ["B7", "LipForensics", "D3", "CORVI", "NVIDIA SVD"],
        "b7_test_status": NOT_SCORED, "evaluation_mode": FALLBACK_MODE,
        "scored_splits": [LOCKED_TEST, TEST], "cohort_sizes": {R18: 91, EXT: 30},
        "cases": cases}
    payload["scores_sha256"] = t2.canonical_sha256(payload, key="scores_sha256")
    check = publish(SCORES_NAME, payload, seals or SEALS, out)
    return payload, check


# --- sealing ---------------------------------------------------------------------------------------------------

def load_sealed(name, seals=None):
    seals = Path(seals or SEALS)
    raw = (seals / name).read_bytes()
    if t1.sha256_bytes(raw) != t3c.read_sums(seals).get(name):
        raise Refusal(f"sealed original {name} differs from its SHA256SUMS entry")
    payload = json.loads(raw)
    if t2.canonical_sha256(payload, key=SEAL_KEY[name]) != payload[SEAL_KEY[name]]:
        raise Refusal(f"sealed original {name}: {SEAL_KEY[name]} does not verify")
    return raw, payload


def publish(name, payload, seals=None, out=None, home=None, repo=None):
    """Seal the unredacted original first (0700/0600, SHA256SUMS), then the redacted copy."""
    seals = Path(seals or SEALS)
    t3c.seal_original(name, payload, seals)
    raw, _ = load_sealed(name, seals)
    pub = mp.publication_copy(raw, SEAL_KEY[name], home, repo)
    check = t3c.verify_publication(raw, pub, SEAL_KEY[name], home, repo)
    text = t1.dumps(pub)
    host = socket.gethostname().split(".")[0]
    if (host and len(host) > 3 and host in text) or "/Users/" in text:
        raise Refusal(f"{name}: residual host name or /Users/ path in the publication copy")
    Path(out or PUBLISHED[name]).write_text(text)
    return check


# --- cases and decisions ------------------------------------------------------------------------------------

def build_cases(scores):
    """The 121 TEST cases; B7, LipForensics and SVD are UNAVAILABLE_NOT_SCORED on every one."""
    cases = []
    for s in scores["cases"]:
        if (s["cohort"], s["split"]) not in ((R18, LOCKED_TEST), (EXT, TEST)):
            raise Refusal(f"{s['sha256'][:12]}: not a TEST record ({s['cohort']}, {s['split']})")
        clip = t5._clip(s["detectors"])
        if clip["status"] == SUCCESS and t5.pool(t5.POOL_MEAN, clip["units"]) != clip["score"]:
            raise Refusal(f"{s['sha256'][:12]}: POOL_MEAN differs from the persisted score")
        cases.append({"sha256": s["sha256"], "split": s["split"], "cohort": s["cohort"],
                      "truth": s["ground_truth"], "source_cluster_id": s["source_cluster_id"],
                      "source_collection_id": s["source_collection_id"],
                      "capture_domain": s["capture_domain"], "face_present": s["face_present"],
                      "generator_family": s["generator_family"], "clip": clip,
                      "svd": {"status": NOT_SCORED}, "b7": {"status": NOT_SCORED},
                      "lip": {"status": NOT_SCORED}})
    sizes = {k: (sum(c["truth"] == AI for c in cases if c["cohort"] == k),
                 sum(c["truth"] == REAL for c in cases if c["cohort"] == k)) for k in
             EXPECTED_SIZES}
    if sizes != EXPECTED_SIZES or len(cases) != 121:
        raise Refusal(f"TEST case census differs: {sizes}")
    return cases


def decide_all(cases, re_mod):
    """{REF | C_R19_12: {sha256: (outcome, reason)}}. C_R19_05 is never decided (Change 1)."""
    return {REF: {c["sha256"]: t5.decide_reference(re_mod, t5.REF_CF, c) for c in cases},
            C12: {c["sha256"]: t5.decide(t5.CAND_BY_ID[C12], c, PARAMS, {}, {}) for c in cases}}


def check_reference(cases, decisions):
    got = {k: {y: dict(Counter(decisions[REF][c["sha256"]][1] for c in cases
                               if c["cohort"] == k and c["truth"] == y))
               for y in (AI, REAL) if EXPECTED_SIZES[k][y == REAL]} for k in EXPECTED_SIZES}
    if got != REF_EXPECTED or any(o != ABSTAIN_U for o, _ in decisions[REF].values()):
        raise Refusal(f"{REF}: evaluate_v5 replay differs from 91/91 + 30/30 INCONCLUSIVE: {got}")
    return True


def fallback_equivalence(cases, decisions):
    """Cases where S(v) >= tau and POOL_TRIM_TOP1 >= 0.6429980780397144 disagree (float edge)."""
    out = []
    for c in cases:
        if c["clip"]["status"] != SUCCESS:
            continue
        trim = t5.pool(t5.POOL_TRIM1, c["clip"]["units"])
        if (decisions[C12][c["sha256"]][0] == DETECTED) != (trim >= TAU_TRIM_EQUIV):
            out.append({"sha256": c["sha256"], "pool_trim_top1": trim})
    return out


# --- metrics --------------------------------------------------------------------------------------------------

clopper_pearson, one_sided_upper, _rate = t6.clopper_pearson, t6.one_sided_upper, t6._rate


def bs(labels, clusters, stat):
    return t4.bootstrap(labels, clusters, stat, n=N_BOOTSTRAP, seed=SEED)


def view_metrics(cid, rows, decisions):
    out = {}
    real = [c for c in rows if c["truth"] == REAL]
    ai = [c for c in rows if c["truth"] == AI]
    o = {c["sha256"]: decisions[cid][c["sha256"]] for c in rows}
    if real:
        dr = sum(o[c["sha256"]][0] in DECIDED for c in real)
        fps = [c for c in real if o[c["sha256"]][0] == DETECTED]
        out.update({
            "total_real": len(real), "decided_real": dr,
            "abstained_real_detector_unavailable": sum(o[c["sha256"]][0] == ABSTAIN_U
                                                       for c in real),
            "real_decision_coverage": _rate(dr, len(real)),
            "real_abstention_rate": _rate(len(real) - dr, len(real)),
            "observed_fp": len(fps), "conditional_fpr_on_decided_real": _rate(len(fps), dr),
            "fpr_status": "EVALUABLE" if dr else NOT_EVALUABLE,
            "fpr_cp95": clopper_pearson(len(fps), dr),
            "fpr_one_sided_95_upper": one_sided_upper(len(fps), dr),
            "unconditional_fp_rate": _rate(len(fps), len(real)),
            "real_by": {k: dict(sorted(Counter(str(c[k]) for c in real).items())) for k in
                        ("source_collection_id", "capture_domain", "face_present")},
            "fp_breakdown": {k: dict(sorted(Counter(str(c[k]) for c in fps).items())) for k in
                             ("source_collection_id", "capture_domain", "face_present")},
            "fp_cases": [{"sha256": c["sha256"], "source_collection_id": c["source_collection_id"],
                          "capture_domain": c["capture_domain"], "face_present": c["face_present"],
                          "reason": o[c["sha256"]][1]} for c in fps]})
    if ai:
        da = sum(o[c["sha256"]][0] in DECIDED for c in ai)
        det = np.array([o[c["sha256"]][0] == DETECTED for c in ai])
        tp = int(det.sum())
        unc = bs([1] * len(ai), [c["source_cluster_id"] for c in ai],
                 lambda i: {"v": float(det[i].mean())})
        fam = Counter(c["generator_family"] for c in ai if o[c["sha256"]][0] == DETECTED)
        n_fam = Counter(c["generator_family"] for c in ai)
        out.update({
            "total_ai": len(ai), "decided_ai": da,
            "abstained_ai_detector_unavailable": sum(o[c["sha256"]][0] == ABSTAIN_U for c in ai),
            "ai_decision_coverage": _rate(da, len(ai)),
            "ai_abstention_rate": _rate(len(ai) - da, len(ai)),
            "observed_tp": tp, "conditional_tpr_on_decided_ai": _rate(tp, da),
            "tpr_status": "EVALUABLE" if da else NOT_EVALUABLE,
            "conditional_tpr_cp95": clopper_pearson(tp, da),
            "unconditional_end_to_end_ai_recall": tp / len(ai),
            "unconditional_recall_cp95": clopper_pearson(tp, len(ai)),
            "unconditional_recall_cluster_bootstrap95": {
                "ci": unc["intervals"].get("v"), "valid_replicates": unc["valid_replicate_count"],
                "clusters": len({c["source_cluster_id"] for c in ai})},
            "recall_by_generator_family": {f: {"tp": fam[f], "n": n, "recall": fam[f] / n}
                                           for f, n in sorted(n_fam.items())},
            "generator_families_with_tp_ge_1": len(fam)})
    return out


def views(cases):
    r18 = [c for c in cases if c["cohort"] == R18]
    ext = [c for c in cases if c["cohort"] == EXT]
    return {R18: r18, EXT: ext, EXT_VS: ext + [c for c in r18 if c["truth"] == REAL]}


def discrimination(rows):
    """AUROC / AUPRC of S(v) (= z_clip_trim1 under the fallback), class-stratified bootstrap."""
    usable = [(c, t5.hinge_score(c, PARAMS["hinge"])) for c in rows
              if c["clip"]["status"] == SUCCESS]
    y = np.array([1 if c["truth"] == AI else 0 for c, _ in usable])
    s = np.array([v for _, v in usable])

    def stat(i):
        return {"auroc": t4.auroc(s[i][y[i] == 1], s[i][y[i] == 0]),
                "auprc": t4.auprc(s[i][y[i] == 1], s[i][y[i] == 0])}
    b = bs(list(y), [c["source_cluster_id"] for c, _ in usable], stat)
    return {"usable_ai": int(y.sum()), "usable_real": int((y == 0).sum()),
            **stat(np.arange(len(usable))), "cluster_bootstrap95": b["intervals"],
            "valid_replicates": b["valid_replicate_count"]}


def paired_vs_reference(cases, decisions):
    ai = [c for c in cases if c["cohort"] == R18 and c["truth"] == AI]
    b = np.array([decisions[REF][c["sha256"]][0] == DETECTED for c in ai])
    d = np.array([decisions[C12][c["sha256"]][0] == DETECTED for c in ai])
    n10, n01 = int((d & ~b).sum()), int((~d & b).sum())
    p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
    boot = bs([1] * len(ai), [c["source_cluster_id"] for c in ai],
              lambda i: {"delta_recall": float(d[i].mean() - b[i].mean())})
    return {"n10_challenger_only": n10, "n01_reference_only": n01, "sign_test_p": p,
            "p_holm": p, "multiplicity": "M = 1: p_holm == p_sign",
            "delta_recall": float(d.mean() - b.mean()),
            "delta_recall_cluster_bootstrap95": boot["intervals"].get("delta_recall"),
            "valid_replicates": boot["valid_replicate_count"],
            "comparison_interpretation": COMPARISON_INTERPRETATION}


# --- gates and the decision -----------------------------------------------------------------------------------

def gates(m, paired):
    """m: {view: metrics} for C_R19_12; paired: its comparison vs the counterfactual reference."""
    r18, ext = m[R18], m[EXT]
    g = {}
    g["G_TEST_1"] = ({"pass": False, "status": NOT_EVALUABLE} if r18["decided_real"] == 0 else
                     {"pass": r18["observed_fp"] == 0, "status": "EVALUATED"})
    g["G_TEST_1"]["observed_fp"] = r18["observed_fp"]
    chk2 = {"r18_real_decided_ge_43_of_47": r18["decided_real"] * 10 >= 9 * r18["total_real"],
            "r18_ai_decided_ge_40_of_44": r18["decided_ai"] * 10 >= 9 * r18["total_ai"],
            "ext_ai_decided_ge_27_of_30": ext["decided_ai"] * 10 >= 9 * ext["total_ai"]}
    g["G_TEST_2"] = {"pass": all(chk2.values()), "status": "EVALUATED", "checks": chk2}
    lo = (paired["delta_recall_cluster_bootstrap95"] or [None])[0]
    chk3 = {"r18_tp_ge_11_of_44": r18["observed_tp"] >= 11,
            "p_sign_lt_0.05": paired["sign_test_p"] < ALPHA,
            "bootstrap_delta_recall_lower_gt_0": lo is not None and lo > 0.0}
    g["G_TEST_3"] = {"pass": all(chk3.values()), "status": "EVALUATED", "checks": chk3,
                     "comparison_interpretation": COMPARISON_INTERPRETATION}
    fam = r18["generator_families_with_tp_ge_1"]
    g["G_TEST_4"] = {"pass": fam >= 4, "status": "EVALUATED",
                     "generator_families_with_tp_ge_1": fam}
    chk5 = {"ext_ai_decided_ge_27_of_30": ext["decided_ai"] * 10 >= 9 * ext["total_ai"],
            "ext_tp_ge_2_of_30": ext["observed_tp"] >= 2}
    g["G_TEST_5"] = {"pass": all(chk5.values()), "status": "EVALUATED", "checks": chk5,
                     "label": LIMITED}
    return g


def decide_outcome(gate_results, m, paired):
    all_pass = all(g["pass"] for g in gate_results.values())
    out = dict(OUTCOMES["all_gates_pass" if all_pass else "any_gate_fails"],
               evaluation_mode=FALLBACK_MODE, c05_evaluated_on_locked_test=False,
               failed_gates=[k for k, g in gate_results.items() if not g["pass"]])
    if all_pass:
        r18, ext = m[R18], m[EXT]
        out["architect_review_proposal"] = {
            "subject": f"CLIPDET fallback signal of {C12}: POOL_TRIM_TOP1 >= {TAU_TRIM_EQUIV!r}",
            "not_subject": "the complete CLIPDET + B7 C_R19_12 rule (B7 untested on LOCKED_TEST)",
            "evidence": {"r18_real_fp": f"{r18['observed_fp']}/{r18['decided_real']}",
                         "r18_ai_tp": f"{r18['observed_tp']}/{r18['total_ai']}",
                         "r18_generator_families_with_tp_ge_1":
                             r18["generator_families_with_tp_ge_1"],
                         "ext_ai_tp": f"{ext['observed_tp']}/{ext['total_ai']} ({LIMITED})",
                         "sign_test_p": paired["sign_test_p"],
                         "delta_recall_cluster_bootstrap95":
                             paired["delta_recall_cluster_bootstrap95"]},
            "mandatory_caveats": CAVEATS,
            "requested_ruling": "Architect review of whether to plan an independent CLIPDET "
                                "signal rule; no production change is made by R19-T7."}
    return out


# --- evaluate-test ------------------------------------------------------------------------------------------------

def evaluate_payloads(scores, gate_sha, upstream, re_mod):
    """Pure: sealed TEST scores -> (metrics payload, decision payload)."""
    cases = build_cases(scores)
    decisions = decide_all(cases, re_mod)
    check_reference(cases, decisions)
    vmap = views(cases)
    metrics = {cid: {v: view_metrics(cid, rows, decisions) for v, rows in vmap.items()}
               for cid in (REF, C12)}
    paired = paired_vs_reference(cases, decisions)
    disc = {R18: discrimination(vmap[R18]), EXT_VS: dict(discrimination(vmap[EXT_VS]),
                                                         label=LIMITED)}
    gate_results = gates(metrics[C12], paired)
    outcome = decide_outcome(gate_results, metrics[C12], paired)
    common = {"task_id": TASK_ID, "authority": AUTHORITY, "test_gate_spec_sha256": gate_sha,
              "scores_sha256": scores["scores_sha256"],
              "c12_fallback_only_disclosure": DISCLOSURE, "external_validation_label": LIMITED,
              "reference": {"id": REF, "label": REF_LABEL,
                            "comparison_interpretation": COMPARISON_INTERPRETATION,
                            "rule_census": REF_EXPECTED, "parity_verified": True}}
    per_case = [{"sha256": c["sha256"], "cohort": c["cohort"], "split": c["split"],
                 "truth": c["truth"], "source_cluster_id": c["source_cluster_id"],
                 "generator_family": c["generator_family"], "face_present": c["face_present"],
                 "clipdet_status": c["clip"]["status"], "b7_status": c["b7"]["status"],
                 "pool_trim_top1": t5.pool(t5.POOL_TRIM1, c["clip"]["units"])
                 if c["clip"]["status"] == SUCCESS else None,
                 "outcomes": {k: list(decisions[k][c["sha256"]]) for k in decisions}}
                for c in sorted(cases, key=lambda x: (x["cohort"], x["sha256"]))]
    metrics_payload = dict(common, schema=SCHEMA_METRICS, upstream_verified=upstream,
                           bootstrap={"replicates": N_BOOTSTRAP, "seed": SEED,
                                      "ci_level": CI_LEVEL},
                           view_labels={EXT: LIMITED, EXT_VS: LIMITED},
                           metrics=metrics, paired_vs_reference=paired, discrimination=disc,
                           fallback_equivalence_mismatches=fallback_equivalence(cases, decisions),
                           case_outcomes=per_case)
    metrics_payload["metrics_sha256"] = t2.canonical_sha256(metrics_payload, key="metrics_sha256")
    decision = dict(common, schema=SCHEMA_DECISION,
                    metrics_sha256=metrics_payload["metrics_sha256"],
                    challenger={"id": C12, "designation": PRIMARY, "parameters": PARAMS,
                                "gates": gate_results,
                                "passes_all_test_gates": all(g["pass"] for g in
                                                             gate_results.values())},
                    gate_definitions=GATES, **outcome,
                    no_automatic_authorization=spec_body()["no_automatic_authorization"])
    decision["decision_sha256"] = t2.canonical_sha256(decision, key="decision_sha256")
    return metrics_payload, decision


def evaluate_test(seals=None, out_dir=None, repo=REPO, spec_path=None):
    gate_sha = verify_spec(spec_path)
    upstream = verify_upstream(repo)
    check_registry(repo)
    load_r18_locked_test_for_r19_t7()
    re_mod = t5.load_engine(repo)
    t5.check_engine(re_mod)
    _, scores = load_sealed(SCORES_NAME, seals)
    if scores["test_gate_spec_sha256"] != gate_sha:
        raise Refusal("TEST scores were produced under a different TEST gate spec")
    metrics, decision = evaluate_payloads(scores, gate_sha, upstream, re_mod)
    checks = {}
    for name, payload in ((METRICS_NAME, metrics), (DECISION_NAME, decision)):
        checks[name] = publish(name, payload, seals, Path(out_dir) / name if out_dir else None)
    return metrics, decision, checks


# --- report ---------------------------------------------------------------------------------------------------

_f, _ci, table = t6._f, t6._ci, t6.table


def render_report(spec, scores, metrics, decision):
    m, pr, disc = metrics["metrics"], metrics["paired_vs_reference"], metrics["discrimination"]
    g = decision["challenger"]["gates"]
    ex = scores["execution"]
    gate_rows = [[k, "PASS" if v["pass"] else "FAIL", v["status"],
                  json.dumps(v.get("checks", {k2: v[k2] for k2 in v if k2 not in
                                                ("pass", "status", "label",
                                                 "comparison_interpretation")}))]
                 for k, v in g.items()]
    real_rows = [[k, x["decided_real"], _f(x["real_decision_coverage"]), x["observed_fp"],
                  _f(x["conditional_fpr_on_decided_real"]), _ci(x["fpr_cp95"]),
                  _f(x["fpr_one_sided_95_upper"])] for k in (REF, C12) for x in [m[k][R18]]]
    ai_rows = [[k, v, x["decided_ai"], _f(x["ai_decision_coverage"]), x["observed_tp"],
                _f(x["unconditional_end_to_end_ai_recall"]), _ci(x["unconditional_recall_cp95"]),
                _ci(x["unconditional_recall_cluster_bootstrap95"]["ci"]),
                x["generator_families_with_tp_ge_1"]]
               for k in (REF, C12) for v in (R18, EXT) for x in [m[k][v]]]
    fam_rows = [[v, f, f"{r['tp']}/{r['n']}", _f(r["recall"])] for v in (R18, EXT)
                for f, r in m[C12][v]["recall_by_generator_family"].items()]
    fp_rows = [[f["sha256"][:12], f["source_collection_id"], f["capture_domain"],
                f["face_present"]] for f in m[C12][R18]["fp_cases"]]
    disc_rows = [[v, d["usable_ai"], d["usable_real"], _f(d["auroc"]),
                  _ci(d["cluster_bootstrap95"].get("auroc")), _f(d["auprc"]),
                  _ci(d["cluster_bootstrap95"].get("auprc"))] for v, d in disc.items()]
    fp_by = m[C12][R18]["fp_breakdown"]
    proposal = decision.get("architect_review_proposal")
    lines = [
        "# R19-T7 — LOCKED_TEST Evaluation & Promotion Decision report", "",
        f"Authority: {AUTHORITY}. Generated by `{MODULE} report` from the sealed artifacts.", "",
        f"**Evaluation mode: `{FALLBACK_MODE}`.**", "",
        "## Verdict", "",
        f"- `verdict = {decision['verdict']}`, `action = {decision['action']}`",
        f"- failed gates: {decision['failed_gates'] or 'none'}",
        f"- `full_c12_promotion_eligibility_established = "
        f"{str(decision['full_c12_promotion_eligibility_established']).lower()}`, "
        f"`c12_fallback_review_proposal_eligible = "
        f"{str(decision['c12_fallback_review_proposal_eligible']).lower()}`",
        f"- `production_modified = {str(decision['production_modified']).lower()}`, active "
        f"ruleset `{decision['active_production_ruleset']}`",
        f"- `c05_evaluated_on_locked_test = false` ({C05} stays `{BACKUP}`)", "",
        "## Seals", "",
        f"- TEST gate spec `test_gate_spec_sha256` {spec['test_gate_spec_sha256']} (sealed before "
        "any TEST media was staged)",
        f"- TEST scores `scores_sha256` {scores['scores_sha256']} / publication "
        f"{scores['publication_sha256']}",
        f"- metrics `metrics_sha256` {metrics['metrics_sha256']} / publication "
        f"{metrics['publication_sha256']}",
        f"- decision `decision_sha256` {decision['decision_sha256']} / publication "
        f"{decision['publication_sha256']}",
        "- originals: `~/deepguard-private-archive/r19-t7-original-seals/` (0700/0600, "
        "SHA256SUMS)", "",
        "## C12 fallback-only disclosure (Change 2)", "",
        *[f"- `{k}`: {json.dumps(v)}" for k, v in DISCLOSURE.items()], "",
        "## Scope and inference", "",
        f"- New inference: {CLIPDET} only, once, on 121 TEST clips (91 {R18} + 30 {EXT}), "
        f"r19-mac-cpu-eval-v1, {ex['containers']} containers, peak RSS {ex['peak_rss_mb']} MB "
        f"(ceiling {ex['rss_ceiling_mb']} MB).",
        f"- Smoke preflight: {scores['smoke_preflight']['verdict']} (max_abs_diff "
        f"{scores['smoke_preflight']['comparison']['max_abs_diff']}).",
        "- Not run: B7, LipForensics, D3, CORVI, NVIDIA SVD.",
        f"- {R18} loaded by `load_r18_locked_test_for_r19_t7(purpose='R19-T7')`; "
        "`r18_t3_freeze_split.load_partition` was not called (Change 3).",
        f"- Fallback-rule equivalence mismatches (S >= tau vs POOL_TRIM_TOP1 >= "
        f"{TAU_TRIM_EQUIV}): {len(metrics['fallback_equivalence_mismatches'])}.", "",
        "## Gates (C_R19_12, M = 1)", "",
        table(["gate", "result", "status", "checks"], gate_rows), "",
        f"## {R18} REAL (47) — safety", "",
        table(["decider", "decided", "coverage", "FP", "cond. FPR", "CP95", "1-sided 95% upper"],
              real_rows), "",
        f"FP breakdown: {json.dumps(fp_by)}", "",
        table(["sha256", "collection", "capture domain", "face"], fp_rows) if fp_rows else
        "No REAL false positive.", "",
        "## AI recall", "",
        table(["decider", "partition", "decided", "coverage", "TP", "recall", "CP95",
               "cluster bootstrap95", "families"], ai_rows), "",
        table(["partition", "family / provider", "TP", "recall"], fam_rows), "",
        f"### Paired vs {REF} (counterfactual)", "", f"_{COMPARISON_INTERPRETATION}_", "",
        f"{REF}: {REF_LABEL}", "",
        f"n10 = {pr['n10_challenger_only']}, n01 = {pr['n01_reference_only']}, sign-test p = "
        f"{pr['sign_test_p']:.6g} (M = 1, p_holm = p_sign), Δrecall = {_f(pr['delta_recall'])}, "
        f"cluster bootstrap95 {_ci(pr['delta_recall_cluster_bootstrap95'])}.", "",
        f"## {EXT} (30) — {LIMITED}", "",
        "N = 30 NFI portrait clips from 2 held-out provider groups (PixVerse 15, Sora 15); not proof "
        "of unrestricted external generalization. The cluster bootstrap has only 2 clusters.", "",
        "## Discrimination (S(v) = z_clip_trim1, CLIPDET SUCCESS rows)", "",
        table(["view", "AI", "REAL", "AUROC", "95% CI", "AUPRC", "95% CI"], disc_rows), ""]
    if proposal:
        lines += ["## Architect review proposal", "", f"- Subject: {proposal['subject']}",
                  f"- Not the subject: {proposal['not_subject']}",
                  f"- Evidence: {json.dumps(proposal['evidence'])}",
                  f"- Requested ruling: {proposal['requested_ruling']}", ""]
    lines += ["## Mandatory caveats", "", *[f"{i}. **{c['id']}** — {c['text']}"
                                            for i, c in enumerate(CAVEATS, 1)], "",
              "## Boundaries", "",
              "- No production change (`apps/*`, `docker-compose*.yml`, migrations, "
              f"`{ACTIVE_RULESET}`).",
              "- No git add / commit / push; no phase closure claimed; awaiting Architect review.",
              ""]
    return "\n".join(lines)


def report(out=REPORT):
    def pub(path, key):
        p = json.loads(Path(path).read_text())
        if not mp.seal_ok(p, key):
            raise Refusal(f"{Path(path).name} does not verify")
        return p
    text = render_report(json.loads(SPEC.read_text()),
                         pub(PUBLISHED[SCORES_NAME], "scores_sha256"),
                         pub(PUBLISHED[METRICS_NAME], "metrics_sha256"),
                         pub(PUBLISHED[DECISION_NAME], "decision_sha256"))
    Path(out).write_text(text)
    return out


# --- CLI ------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog=MODULE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("verify-preflight", "freeze-test-gate-spec", "stage-test-media", "smoke-preflight",
              "score-test", "evaluate-test", "report"):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    if a.cmd == "verify-preflight":
        out = verify_preflight()
    elif a.cmd == "freeze-test-gate-spec":
        verify_upstream()
        check_registry()
        out = {"test_gate_spec_sha256": freeze_spec()}
    elif a.cmd == "stage-test-media":
        check_disk()
        out = stage_test_media()
    elif a.cmd == "smoke-preflight":
        out = {k: v for k, v in smoke_preflight().items() if k in ("verdict", "comparison",
                                                                     "peak_rss_mb")}
    elif a.cmd == "score-test":
        p, check = score_test()
        out = {"scores_sha256": p["scores_sha256"], "publication_check": check}
    elif a.cmd == "evaluate-test":
        _, d, checks = evaluate_test()
        out = {k: d[k] for k in ("decision_sha256", "verdict", "action", "failed_gates",
                                 "full_c12_promotion_eligibility_established",
                                 "production_modified")}
        out["publication_checks"] = checks
    else:
        out = {"report": str(report())}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

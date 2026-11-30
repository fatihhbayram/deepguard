"""R19-T6: VAL promotion eligibility gate for the three frozen R19-T5 challengers.

    python3 -m scripts.eval.r19_t6_val_gate verify-preflight  # 11 upstream digests, ai-shared, images
    python3 -m scripts.eval.r19_t6_val_gate freeze-gate-spec  # seal the gate BEFORE any VAL media
    python3 -m scripts.eval.r19_t6_val_gate stage-val-media   # 60 R18-VAL + 13 R19-EXT-AI-VAL only
    python3 -m scripts.eval.r19_t6_val_gate smoke-preflight   # 3 DEV clips, CLIPDET bit-identical
    python3 -m scripts.eval.r19_t6_val_gate score-val         # CLIPDET only on the 73 VAL clips
    python3 -m scripts.eval.r19_t6_val_gate evaluate-val      # gates G_VAL_1-5 + selection
    python3 -m scripts.eval.r19_t6_val_gate report            # docs/ai report (untracked)

Applies `r19_t6_implementation_plan.md` (Rev 2, Architect PASS WITH FIXES Corrections 1-3).
The only new inference is CAND_CLIPDET_LATENT10K_PLUS under r19-mac-cpu-eval-v1 on the 73 VAL
clips. B7 on R18-VAL is reused read-only from the sealed R18-T5 VAL scores (prior VAL evidence,
Fix 3); B7 and LipForensics on R19-EXT-AI-VAL are UNAVAILABLE_NOT_SCORED. Every loaded record must
be `split == "VAL"`; R18-LOCKED_TEST (91) and R19-EXT-AI-TEST (30) are never extracted, copied,
mounted or scored. At most one challenger is forwarded; R19-T7 is never started here.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import socket
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t6_val_gate`
    sys.path.insert(0, str(_SCRIPTS))

from eval import r18_t3_freeze_split as t3  # noqa: E402
from eval import r18_t4_characterize as t4  # noqa: E402
from eval import r19_t1_admit as t1  # noqa: E402
from eval import r19_t2_integrate as t2  # noqa: E402
from eval import r19_t2_mac_pilot as mp  # noqa: E402
from eval import r19_t3_characterize as t3c  # noqa: E402
from eval import r19_t4_expand_and_validate as t4v  # noqa: E402
from eval import r19_t5_challenger_construction as t5  # noqa: E402

REPO = t2.REPO
MODULE = "scripts.eval.r19_t6_val_gate"
TASK_ID = "R19-T6"
AUTHORITY = ("r19_t6_implementation_plan.md (Rev 2, Architect PASS WITH FIXES Corrections 1-3, "
             "2026-11-30)")
SCHEMA_SPEC = "r19-t6-preregistered-val-gate-spec-1"
SCHEMA_SCORES = "r19-t6-val-detector-scores-1"
SCHEMA_METRICS = "r19-t6-val-evaluation-metrics-1"
SCHEMA_DECISION = "r19-t6-val-eligibility-decision-1"
SEED = 20261201
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
ALPHA = 0.05
VAL = "VAL"
AI, REAL = t3.VERIFIED_AI, t3.VERIFIED_REAL
CLIPDET = t2.CLIPDET
SUCCESS = t2.SUCCESS
NOT_SCORED = t5.NOT_SCORED
NOT_EVALUABLE = t5.NOT_EVALUABLE
DETECTED, NEGATIVE, ABSTAIN_U = t5.DETECTED, t5.NEGATIVE, t5.ABSTAIN_U
DECIDED = t5.DECIDED
LIMITED = "LIMITED_EXTERNAL_VALIDATION"
SMOKE_MISMATCH = t3c.SMOKE_MISMATCH
Refusal = t1.Refusal  # every stop condition of the reused R19 modules derives from it

R18_VAL, EXT = "R18-VAL", "R19-EXT-AI-VAL"
EXPECTED_SIZES = {R18_VAL: (29, 31), EXT: (13, 0)}  # (AI, REAL)
GENERATOR_FAMILIES = {"Hailuo/MiniMax": 5, "Kling": 5, "Luma": 5, "Pika": 4, "Runway": 5,
                      "Sora": 2, "Veo": 3}
EXT_CLUSTER = "nfi_t2v_provider_kling"

# --- paths ------------------------------------------------------------------------------------------

SPEC = t2.SPECS / "r19_t6_preregistered_val_gate_spec.json"
SCORES_NAME = "r19_t6_val_detector_scores.json"
METRICS_NAME = "r19_t6_val_evaluation_metrics.json"
DECISION_NAME = "r19_t6_val_eligibility_decision.json"
SEAL_KEY = {SCORES_NAME: "scores_sha256", METRICS_NAME: "metrics_sha256",
            DECISION_NAME: "decision_sha256"}
PUBLISHED = {SCORES_NAME: t2.BASELINES / SCORES_NAME, METRICS_NAME: t2.BASELINES / METRICS_NAME,
             DECISION_NAME: t2.SPECS / DECISION_NAME}
REPORT = REPO / "docs/ai/r19_t6_val_promotion_gate_report.md"
SEALS = Path.home() / "deepguard-private-archive/r19-t6-original-seals"
WORK = Path.home() / "deepguard-r19-t6-work"
VAL_CORPUS = Path.home() / "deepguard-r19-t6-val-corpus"
R18_DIR, EXT_DIR = "r18_val", "r19_ext_ai_val"
DEV_CORPUS = t3c.CORPUS
SEALED_MEDIA = t4v.SEALED_MEDIA
BACKUP_TAR = mp.BACKUP_TAR
DISK_STOP_GIB = 160.0
CHUNK = 19
FAILED_SHARE = 0.05

# --- the 11 sealed upstream inputs (task packet Step 0, plan section 2.1) -----------------------------

RISK_ENGINE = t5.RISK_ENGINE
R18_FREEZE = t5.R18_FREEZE
R18_T5_SCORES = "scripts/eval/baselines/r18_t5_val_scores.json"
R18_T5_EVAL = "scripts/eval/baselines/r18_t5_val_evaluation.json"
SUPPLEMENTAL = "scripts/eval/baselines/r19_t2_mac_supplemental_results.json"
R19_T4_FREEZE = "scripts/eval/specs/r19_t4_dataset_freeze.json"
T5_SPEC = "scripts/eval/specs/r19_t5_preregistered_challenger_spec.json"
T5_REGISTRY = "scripts/eval/specs/r19_t5_challenger_registry.json"
T5_METRICS = "scripts/eval/baselines/r19_t5_dev_challenger_metrics.json"
UPSTREAM = (  # (path, seal key, sealed value, publication_sha256 or None); 13 checks, 11 files
    (RISK_ENGINE, "file_sha256",
     "ec37f87859066b899ea030c01b115b5bfbd8040c71f327910f458298a4b59f48", None),
    (R18_FREEZE, "manifest_sha256",
     "8197e0243f441865c00f28ef56132c47afb155079d3cf63b80424c85981f694b", None),
    (R18_FREEZE, "file_sha256",
     "7b1d7007c4892cca498269ef92eb95be7c6272f51520801df157ab846de7cd94", None),
    (R18_T5_SCORES, "file_sha256",
     "a04f78d33c75b4b00f044986bd382f6796d06630312437d95948de1fdb1b2c7c", None),
    (R18_T5_EVAL, "file_sha256",
     "75c60b6621b22c58515d76448a9cbad3c2348698caf3985ed850c72d8502215d", None),
    ("scripts/eval/specs/r19_t1_candidate_shortlist.json", "shortlist_sha256",
     "ecc68a5d56e15a39488718b92a1dfd1935d5b5e2dc9bbc161c8a702e471be3cb", None),
    ("scripts/eval/specs/r19_t2_mac_cpu_manifest.json", "mac_manifest_sha256",
     "d14a95e3f3a4ba1c7e2414aefbd823f1e437c6faebc7cea60bfa63ada181056b", None),
    (SUPPLEMENTAL, "supplemental_sha256",
     "7480be2df41cd3696c41c4ad8391431f78c5c6a339258ada4e2a4956990aac3e", None),
    (R19_T4_FREEZE, "freeze_sha256",
     "8e95f4cbf47d4e00d17aa4c841ffc5eb571586881761091429b6fae53e921ce7",
     "d1e78b4389cb613cd8e347948751cd68e7e92b4663892f931180e87cd003ad73"),
    (T5_SPEC, "spec_sha256",
     "5f5bca33bde96da3450a700ae60b5fb1019feb1504e8674dea23ff5d274d9c4d", None),
    (T5_SPEC, "file_sha256",
     "1aabe4c1b98b2a0061b9c047d7fdc8f64be14fa59290302d3e914cb04869f820", None),
    (T5_REGISTRY, "registry_sha256",
     "d16276fd775ed4289d471abf3fe1540cf0aa82d2d5b7b086e08125f8acb4d187",
     "85ecfee8364ac68d134d594e64231743bc981adb88ddd806c600c58fca54faa4"),
    (T5_METRICS, "metrics_sha256",
     "665ffe5d85492ef2943c1d0c814c1ae535a7680d0212a3dfdfa7b01885f00682",
     "e240e484d991c59fb72ca7b9944b10d5745a231ab24802d0d6163d618de87545"),
)

# --- the three frozen challengers (r19_t5_challenger_registry.json, bit for bit) ----------------------

C10 = "C_R19_10_OR_CLIPDET_TRIM1_B7_MEAN_R18_0FP"
C12 = "C_R19_12_CORROBORATED_ZCLIP_B7_HINGE_R18_0FP"
C05 = "C_R19_05_CLIPDET_ORDER6_R18_0FP"
CHALLENGERS = (C10, C12, C05)  # R19-T5 registry rank 1, 2, 3
T5_RANK = {C10: 1, C12: 2, C05: 3}
SIMPLICITY = {"B": 0, "D": 1, "E": 2}  # step 6: single-detector CLIPDET-only first
FROZEN_PARAMS = {
    C10: {"label": t5.EXPL, "tau_b7": 0.8487463196118674, "tau_clip": 0.6429980780397144,
          "tau_population_n": 83},
    C12: {"hinge": {"b7_p90": 0.6358179220131465, "b7_sigma": 0.2603016492084259,
                    "n_real_b7": 67, "n_real_clip": 83, "weight": 0.5,
                    "z_mean": -1.523240095879658, "z_std": 0.7332945040058573},
          "label": t5.EXPL, "tau_clip": 2.9541175640695507, "tau_population_n": 83},
    C05: {"label": t5.EXPL, "tau_clip": 0.8847790956497193, "tau_population_n": 83},
}
# The plan / task packet quote tau(C_R19_05) = 0.8848195140415435; the sealed registry holds
# 0.8847790956497193. The registry is the frozen artifact (AGENTS.md: repository wins).
PLAN_STATED = {C05: {"tau_clip": 0.8848195140415435}}
TAU_B7 = FROZEN_PARAMS[C10]["tau_b7"]
PRIOR_B7_REAL_MAX = 0.9034184888005257

# --- counterfactual production reference (Fix 2) -------------------------------------------------------

REF = "REF_R9_V5_0_0_VAL_NO_SVD"
REF_EXPECTED = {REAL: {"R9-300": 28, "R9-301": 3}, AI: {"R9-300": 14, "R9-301": 15}}
COMPARISON_INTERPRETATION = (
    "Measures improvement over the counterfactual evaluate_v5 behavior on R18-VAL when NVIDIA SVD "
    "is unavailable (svd=None, 0/29 AI detected); does not measure superiority over a fully "
    "operational production deployment with active NVIDIA SVD.")
REF_LABEL = ("COUNTERFACTUAL evaluation of apps/api/app/risk_engine.py::evaluate_v5 without NVIDIA "
             "SVD (svd=None); NOT an observed fully operational production baseline: "
             "synthetic_video was never run on R18-VAL (0/60 scored).")

# --- prior VAL evidence disclosure (Fix 3) --------------------------------------------------------------

PRIOR_DISCLOSURE = {
    "clipdet_val_scores_status": "NEWLY_SCORED_UNSEEN_IN_R19_T6",
    "clipdet_val_scope": "CAND_CLIPDET_LATENT10K_PLUS on R18-VAL (60) and R19-EXT-AI-VAL (13): "
                         "generated for the first time in R19-T6 score-val, after this gate spec "
                         "was sealed",
    "b7_r18_val_scores_status": "PRIOR_R18_T5_VAL_EVIDENCE_REUSED_READ_ONLY",
    "b7_r18_val_source": f"{R18_T5_SCORES} (file sha256 a04f78d33c75b4b00f044986bd382f6796d06630312"
                         "437d95948de1fdb1b2c7c): face_manipulation (EfficientNet-B7) on all 60 "
                         "R18-VAL cases, computed and inspected in R18-T5 before R19-T6",
    "b7_r19_ext_ai_val_status": NOT_SCORED,
    "c10_prior_b7_real_fp_known_before_r19_t6": True,
    "c10_prior_b7_real_fp": {"max_b7_on_r18_val_real": PRIOR_B7_REAL_MAX, "tau_b7": TAU_B7,
                             "real_clips_at_or_above_tau_b7": 1,
                             "status": "PRIOR_R18_T5_VAL_EVIDENCE"},
    "not_entirely_unseen": "The R19-T6 VAL evaluation is NOT previously unseen across all signals: "
                           "the B7 branch of C_R19_10 and the B7 hinge term of C_R19_12 on R18-VAL "
                           "read prior R18-T5 VAL evidence.",
    "no_change_in_response": "No challenger, threshold, parameter or gate (G_VAL_1-G_VAL_5) was "
                             "added, removed or altered because of this prior knowledge.",
}

# --- the binding gates (plan section 3.2) ------------------------------------------------------------------

GATES = {
    "G_VAL_1": "R18-VAL REAL: decided_real == 0 -> NOT_EVALUABLE FAIL; else observed_fp == 0 "
               "(conditional_fpr_on_decided_real == 0.0)",
    "G_VAL_2": "R18-VAL REAL decided_real >= 28/31 (real_decision_coverage >= 0.90) AND R18-VAL AI "
               "decided_ai >= 27/29 (ai_decision_coverage >= 0.90) AND R19-EXT-AI-VAL decided_ai "
               ">= 12/13",
    "G_VAL_3": "R18-VAL AI observed_tp >= 8 of 29 AND Holm-adjusted (3 challengers) exact "
               f"two-sided paired sign test vs {REF} p_holm < 0.05 AND 1,000-replicate paired "
               "cluster-bootstrap 95% CI lower bound of delta_recall > 0.0 (seed 20261201)",
    "G_VAL_4": "R18-VAL AI generator_families_with_tp_ge_1 >= 4 of the 7 families "
               "(Hailuo/MiniMax, Kling, Luma, Pika, Runway, Sora, Veo)",
    "G_VAL_5": f"{LIMITED}: R19-EXT-AI-VAL decided_ai >= 12/13 AND observed_tp >= 1 of 13 "
               "(Option B, D_T6_3)",
}
RANKING = ["1 ascending R18-VAL REAL observed_fp",
           "2 descending R18-VAL unconditional_end_to_end_ai_recall (observed_tp / 29)",
           "3 descending R18-VAL generator_families_with_tp_ge_1",
           f"4 descending R19-EXT-AI-VAL unconditional_end_to_end_ai_recall ({LIMITED})",
           "5 descending R18-VAL real_decision_coverage",
           "6 family B (C_R19_05) < D (C_R19_10) < E (C_R19_12), then R19-T5 registry rank"]
PRIMARY, BACKUP = "PRIMARY_LOCKED_TEST_CHALLENGER", "QUALIFIED_BACKUP_NOT_OPENED_ON_LOCKED_TEST"
NO_VIABLE = "NO_VIABLE_CHALLENGER"


# --- preregistered gate specification (sealed before any VAL media) -------------------------------------

def spec_body():
    cands = t5.CAND_BY_ID
    return {
        "schema": SCHEMA_SPEC, "task_id": TASK_ID, "authority": AUTHORITY,
        "upstream_digests": [{"path": p, "key": k, "sealed": v, "publication_sha256": pub}
                             for p, k, v, pub in UPSTREAM],
        "sealed_before": "any R18-VAL or R19-EXT-AI-VAL media is staged, restored or scored",
        "val_only": {"guard": "every loaded record must have split == 'VAL'; any other split is "
                              "refused fail-closed",
                     "staged": {R18_VAL: f"60 clips -> ~/deepguard-r19-t6-val-corpus/{R18_DIR}/",
                                EXT: f"13 clips -> ~/deepguard-r19-t6-val-corpus/{EXT_DIR}/"},
                     "never_opened": ["R18-LOCKED_TEST (91 cases / 74 clusters)",
                                      "R19-EXT-AI-TEST (30 cases)"],
                     "state_after": "SEALED_UNSCORED"},
        "inference": {"new": f"{CLIPDET} only, on the 73 VAL clips, r19-mac-cpu-eval-v1 "
                             f"({t3c.MAC_IMAGE} {t3c.MAC_IMAGE_ID}, --network none, --cpus 8.0, "
                             "--memory 6g, RSS ceiling 5500.0 MB)",
                      "smoke_preflight": "3 frozen DEV smoke clips must reproduce "
                                         "r19_t2_mac_supplemental_results.json run 1 bit for bit "
                                         "(max_abs_diff == 0.0) before any VAL clip is scored",
                      "reused": f"B7 on R18-VAL from {R18_T5_SCORES} (read only)",
                      "never_run": ["B7", "LipForensics", "D3", "CORVI", "NVIDIA SVD"],
                      "r19_ext_ai_val_specialists": {"face_manipulation": NOT_SCORED,
                                                     "lip_forensics": NOT_SCORED}},
        "challengers": [{"id": cid, "family": cands[cid]["family"], "pool": cands[cid]["pool"],
                         "kind": cands[cid]["kind"], "specialists": cands[cid]["specialists"],
                         "rule": t5.CANDIDATE_RULES[cid], "parameters": FROZEN_PARAMS[cid],
                         "r19_t5_registry_rank": T5_RANK[cid]} for cid in CHALLENGERS],
        "frozen_parameter_source": f"{T5_REGISTRY} candidates[].parameters, replayed bit for bit; "
                                   "no threshold or parameter is refitted on VAL",
        "plan_text_discrepancy": {
            C05: {"registry_tau_clip": FROZEN_PARAMS[C05]["tau_clip"],
                  "plan_stated_tau_clip": PLAN_STATED[C05]["tau_clip"],
                  "binding": "registry value (repository wins, AGENTS.md)"}},
        "pooling": {"input": f"the 8 {CLIPDET} unit_scores[*].ai_positive_score, sorted u(1..8)",
                    t5.POOL_TRIM1: "mean(u(1..7))", t5.POOL_ORD6: "u(6)",
                    t5.POOL_MEAN: "mean(u(1..8)) == persisted video_score (asserted)"},
        "decision_semantics": {
            "implementation": "r19_t5_challenger_construction.decide (sealed, unchanged), no "
                              "quality gate",
            DETECTED: "decided positive", NEGATIVE: "decided negative",
            ABSTAIN_U: "deciding detector unavailable (CLIPDET not SUCCESS and no hit)",
            "missing_b7": f"B7 not SUCCESS or {NOT_SCORED}: no OR hit, hinge adds 0.0; never "
                          "imputed, never a clearance"},
        "reference": {"id": REF, "label": REF_LABEL,
                      "engine": f"{RISK_ENGINE}::evaluate_v5(svd=None, face=face, lip=lip), "
                                "r9-v5.0.0, loaded by path, unchanged",
                      "constants": {"D_TOTAL_V5": t5.D_TOTAL_V5, "FACE_T_HIGH": t5.FACE_T_HIGH},
                      "inputs": f"{R18_T5_SCORES} face_manipulation + lip_forensics rows",
                      "expected_r18_val_rule_census": REF_EXPECTED,
                      "expected_r18_val": {"decided_real": 0, "decided_ai": 0, "observed_tp": 0,
                                           "inconclusive": 60,
                                           "conditional_fpr_on_decided_real": NOT_EVALUABLE},
                      "r19_ext_ai_val": "evaluate_v5(None, None, None) -> INCONCLUSIVE",
                      "comparison_interpretation": COMPARISON_INTERPRETATION},
        "prior_val_evidence_disclosure": PRIOR_DISCLOSURE,
        "external_validation": {"label": LIMITED, "cohort": EXT, "n": 13,
                                "provider_groups": 1, "source_cluster_id": EXT_CLUSTER,
                                "statement": "N = 13 NFI Kling portrait clips from 1 held-out "
                                             "provider group; not proof of general external "
                                             "generalization"},
        "metrics": {
            "real": ["total_real", "decided_real", "abstained_real_detector_unavailable",
                     "real_decision_coverage", "real_abstention_rate", "observed_fp",
                     "conditional_fpr_on_decided_real (null + NOT_EVALUABLE if decided_real == 0)",
                     "fpr_cp95 two-sided exact Clopper-Pearson", "fpr_one_sided_95_upper",
                     "unconditional_fp_rate", "observed_fp by source_collection_id, "
                     "capture_domain, face_present and trigger (CLIPDET_ONLY, "
                     "B7_ONLY_PRIOR_KNOWN, BOTH_CLIPDET_AND_B7, HINGE_BOOSTED)"],
            "ai": ["total_ai", "decided_ai", "abstained_ai_detector_unavailable",
                   "ai_decision_coverage", "ai_abstention_rate", "observed_tp",
                   "conditional_tpr_on_decided_ai (+ CP 95%)",
                   "unconditional_end_to_end_ai_recall (+ CP 95% + cluster bootstrap 95%)",
                   "generator_families_with_tp_ge_1"],
            "discrimination": {"auroc_auprc": "class-stratified cluster bootstrap 95%",
                               "views": [f"{R18_VAL} (29 AI vs 31 REAL)",
                                         f"{EXT} vs R18-VAL REAL (13 vs 31, {LIMITED})"],
                               "score": {C05: t5.POOL_ORD6, C12: "S(v) (hinge)",
                                         C10: f"{t5.POOL_TRIM1} (the CLIPDET branch; the OR rule "
                                              "has no single continuous score)"},
                               "rows": "CLIPDET SUCCESS only"},
            "paired": {"vs": REF, "on": "R18-VAL AI (29)",
                       "sign_test": "scipy.stats.binomtest(n10, n10 + n01, 0.5, two-sided); "
                                    "p = 1.0 when n10 + n01 == 0",
                       "multiplicity": "Holm-Bonferroni across the 3 challengers",
                       "bootstrap": "delta_recall over whole R18-VAL AI source clusters",
                       "comparison_interpretation": COMPARISON_INTERPRETATION},
            "bootstrap": {"replicates": N_BOOTSTRAP, "seed": SEED, "ci": "percentile 2.5/97.5",
                          "unit": "whole source_cluster_id clusters (R19-EXT-AI-VAL is 1 cluster: "
                                  "its bootstrap is degenerate and reported as such)"}},
        "gates": GATES, "gate_arithmetic": "exact integer comparisons",
        "selection": {"ranking": RANKING, "max_forwarded": 1, "primary": PRIMARY,
                      "others": BACKUP,
                      "fail_closed": f"0 pass -> selected_for_r19_t7_locked_test = null, verdict "
                                     f"{NO_VIABLE}; LOCKED_TEST and R19-EXT-AI-TEST stay "
                                     "SEALED_UNSCORED"},
        "no_automatic_authorization": "Selection only makes a challenger eligible for R19-T7. "
                                      "R19-T7 is not started here; nothing changes production, "
                                      "r9-v5.0.0 or any threshold in use.",
    }


def build_spec():
    body = spec_body()
    body["gate_spec_sha256"] = t2.canonical_sha256(body, key="gate_spec_sha256")
    return body


def verify_spec(path=None):
    """The sealed gate spec must exist, verify, and equal what this code would evaluate."""
    path = Path(path or SPEC)
    if not path.exists():
        raise Refusal("gate spec not sealed: run freeze-gate-spec before anything else")
    sealed = json.loads(path.read_text())
    if t2.canonical_sha256(sealed, key="gate_spec_sha256") != sealed.get("gate_spec_sha256"):
        raise Refusal("gate spec seal does not verify")
    if sealed != build_spec():
        raise Refusal("code differs from the sealed gate spec")
    return sealed["gate_spec_sha256"]


def val_media_present(corpus=None):
    root = Path(corpus or VAL_CORPUS)
    return root.exists() and any(p.is_file() for p in root.rglob("*"))


def freeze_spec(path=None, corpus=None, seals=None, scores_pub=None):
    """Seal the gate spec; refuse once any VAL media or VAL score exists (seal-before-open)."""
    if val_media_present(corpus):
        raise Refusal("VAL media already staged; the gate spec must be sealed before")
    if Path(scores_pub or PUBLISHED[SCORES_NAME]).exists() or \
            (Path(seals or SEALS) / SCORES_NAME).exists():
        raise Refusal(f"{SCORES_NAME} already exists; the gate spec must be sealed before")
    path = Path(path or SPEC)
    payload = build_spec()
    text = t1.dumps(payload)
    if path.exists() and path.read_text() != text:
        raise Refusal("a different gate spec is already sealed; refusing to overwrite")
    path.write_text(text)
    return payload["gate_spec_sha256"]


# --- Step 0: upstream integrity, preflight --------------------------------------------------------------

def verify_upstream(repo=REPO, table=UPSTREAM):
    """Every row fail-closed; two rows on one file are both kept in the record."""
    out = {}
    for row in table:
        for rel, got in t5.verify_upstream(repo, (row,)).items():
            out.setdefault(rel, {}).update(got)
    return out


def check_disk():
    free = t5.free_gib()
    if free < DISK_STOP_GIB:
        raise Refusal(f"free disk {free:.1f} GiB < {DISK_STOP_GIB} GiB")
    return round(free, 1)


def check_registry(repo=REPO):
    """The three forwarded challengers and their parameters, exactly as sealed in R19-T5."""
    reg = json.loads((Path(repo) / T5_REGISTRY).read_text())
    if reg["selection"]["forwarded_challengers"] != list(CHALLENGERS):
        raise Refusal("R19-T5 forwarded set differs from C_R19_10, C_R19_12, C_R19_05")
    got = {c["id"]: c["parameters"] for c in reg["candidates"] if c["id"] in CHALLENGERS}
    if got != FROZEN_PARAMS:
        raise Refusal("challenger parameters differ from the sealed R19-T5 registry")
    for c in reg["candidates"]:
        if c["id"] in CHALLENGERS and not c["ELIGIBLE_FOR_R19_T6_VAL_GATE"]:
            raise Refusal(f"{c['id']} is not marked eligible for the R19-T6 VAL gate")
    return True


def verify_preflight(run=mp._run, image_check=mp.image_id_of):
    up = verify_upstream()
    check_registry()
    return {"upstream": up, "ai_shared_verify": t3c.verify_ai_shared(run),
            "images": t3c.verify_images(image_check), "free_gib": check_disk()}


# --- VAL records (fail-closed split guard) ----------------------------------------------------------------

def require_val(records):
    bad = [r.get("sha256", "?")[:12] for r in records if r.get("split") != VAL]
    if bad:
        raise Refusal(f"non-VAL record refused (fail-closed split guard): {bad[:5]}")
    return records


def r18_val_records(repo=REPO):
    recs = [r for r in json.loads((Path(repo) / R18_FREEZE).read_text())["records"]
            if r["split"] == t3.VAL]
    require_val(recs)
    n = Counter(r["ground_truth"] for r in recs)
    if (n[AI], n[REAL]) != EXPECTED_SIZES[R18_VAL]:
        raise Refusal(f"R18-VAL census differs: {dict(n)}")
    return sorted(recs, key=lambda r: r["sha256"])


def ext_val_records(repo=REPO):
    recs = [r for r in json.loads((Path(repo) / R19_T4_FREEZE).read_text())["records"]
            if r["split"] == VAL]
    require_val(recs)
    if len(recs) != 13 or {(r["cohort"], r["ground_truth"], r["source_cluster_id"],
                            r["binary_eval_eligibility"]) for r in recs} != {
            (EXT, AI, EXT_CLUSTER, t4v.PRIMARY_BIN)}:
        raise Refusal("R19-EXT-AI-VAL records differ from the frozen 13 NFI Kling clips")
    return sorted(recs, key=lambda r: r["sha256"])


def staged_allowlist(repo=REPO):
    """{staged relative path: sha256} for exactly the 73 VAL clips."""
    out = {f"{R18_DIR}/{r['canonical_path']}": r["sha256"] for r in r18_val_records(repo)}
    out.update({f"{EXT_DIR}/{r['canonical_path']}": r["sha256"] for r in ext_val_records(repo)})
    if len(out) != 73:
        raise Refusal(f"VAL allowlist has {len(out)} entries, not 73")
    return out


def dev_allowlist(repo=REPO):
    r18 = json.loads((Path(repo) / R18_FREEZE).read_text())["records"]
    r19 = json.loads((Path(repo) / R19_T4_FREEZE).read_text())["records"]
    return {r["canonical_path"] for r in r18 + r19 if r["split"] in (t3.DEV, "DEV")}


# --- stage-val-media ----------------------------------------------------------------------------------------

def files_under(root):
    root = Path(root)
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} \
        if root.exists() else set()


def verify_val_corpus(corpus, allow):
    """Exactly the allowlisted VAL files, each with its frozen sha256, and nothing else."""
    corpus = Path(corpus)
    extra = sorted(files_under(corpus) - set(allow))
    if extra:
        raise Refusal(f"VAL corpus holds non-allowlisted files: {extra[:3]}")
    bad = [rel for rel, sha in sorted(allow.items())
           if not (corpus / rel).is_file() or t2.sha256_file(corpus / rel) != sha]
    if bad:
        raise Refusal(f"{len(bad)} VAL files missing or failing sha256: {bad[:3]}")
    return {"val_files_verified": len(allow), "non_val_files": 0}


def stage_val_media(repo=REPO, corpus=None, tar_path=None, sealed_media=None, dev_corpus=None,
                    spec_path=None):
    """Stream only the 60 R18-VAL members out of the backup tar (other members are skipped by
    header name, never extracted) and copy only the 13 R19-EXT-AI-VAL files out of the sealed
    media directory. Every file is pinned by sha256."""
    verify_spec(spec_path)
    corpus, tar_path = Path(corpus or VAL_CORPUS), Path(tar_path or BACKUP_TAR)
    sealed_media, dev_corpus = Path(sealed_media or SEALED_MEDIA), Path(dev_corpus or DEV_CORPUS)
    r18 = {r["canonical_path"]: r["sha256"] for r in r18_val_records(repo)}
    ext = {r["canonical_path"]: r["sha256"] for r in ext_val_records(repo)}
    allow = staged_allowlist(repo)
    extra = sorted(files_under(corpus) - set(allow))
    if extra:
        raise Refusal(f"VAL corpus holds non-allowlisted files: {extra[:3]}")
    counts = {"r18_val_written": 0, "ext_val_written": 0}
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
                    raise Refusal(f"VAL member {name} is not a regular file")
                dest = mp.safe_destination(corpus / R18_DIR, rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_name(dest.name + ".r19t6.part")
                h = hashlib.sha256()
                with tar.extractfile(m) as src, open(part, "wb") as f:
                    for block in iter(lambda: src.read(1 << 22), b""):
                        h.update(block)
                        f.write(block)
                if h.hexdigest() != r18[rel]:
                    part.unlink()
                    raise Refusal(f"PIN_MISMATCH_SHA256: {rel}")
                os.chmod(part, 0o644)
                part.replace(dest)
                todo.discard(rel)
                counts["r18_val_written"] += 1
                if not todo:
                    break
        if todo:
            raise Refusal(f"{len(todo)} R18-VAL clips not in the archive: {sorted(todo)[:3]}")
    for rel, sha in ext.items():
        dest = corpus / EXT_DIR / rel
        if dest.is_file() and t2.sha256_file(dest) == sha:
            continue
        src = sealed_media / rel
        if t2.sha256_file(src) != sha:
            raise Refusal(f"sealed R19-EXT-AI-VAL file {rel} fails its sha256")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        counts["ext_val_written"] += 1
    out = verify_val_corpus(corpus, allow)
    foreign = sorted(files_under(dev_corpus) - dev_allowlist(repo))
    if foreign:
        raise Refusal(f"DEV corpus holds non-DEV files: {foreign[:3]}")
    return {**out, "counts": counts, "dev_corpus_non_dev_files": 0,
            "locked_test_files": 0, "r19_ext_ai_test_files": 0,
            "isolation": "allowlist: VAL corpus == the 73 VAL files; DEV corpus == DEV files only"}


# --- smoke-preflight (CLIPDET only) -------------------------------------------------------------------------

def command(clips, name, corpus):
    cmd = t3c.command(CLIPDET, clips, name, corpus, t3c.PROFILE)
    if any("sealed-media" in a for a in cmd):
        raise Refusal("the sealed VAL/TEST media directory may never be mounted")
    return cmd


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
    name = "r19t6-clipdet-smoke"
    cmd = command(clips, name, corpus)
    got, err, wall = launch(cmd, name, t3c.CONTAINER_TIMEOUT_S)
    rec = {"gate": "R19-T6 CLIPDET smoke preflight", "eval_contract_id": t3c.EVAL_CONTRACT_ID,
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


# --- score-val ------------------------------------------------------------------------------------------------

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
        name = f"r19t6-clipdet-val-c{chunk_no}"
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


R18_KEYS = ("sha256", "canonical_path", "split", "ground_truth", "generator_family",
            "source_cluster_id", "partition_unit_id", "source_collection_id", "capture_domain",
            "face_present")


def score_val(launch=mp.run_container, work=None, corpus=None, seals=None, out=None, repo=REPO,
              preflight=None, spec_path=None):
    gate_sha = verify_spec(spec_path)
    upstream = verify_upstream(repo)
    free = check_disk()
    work, corpus = Path(work or WORK), Path(corpus or VAL_CORPUS)
    preflight = preflight or t4v.read_json(work / "smoke_preflight.json")
    if not preflight or preflight.get("verdict") != "PASS":
        raise Refusal(f"{SMOKE_MISMATCH}: CLIPDET smoke preflight has not passed")
    allow = staged_allowlist(repo)
    verify_val_corpus(corpus, allow)
    recs = [(R18_VAL, R18_DIR, r) for r in r18_val_records(repo)] + \
           [(EXT, EXT_DIR, r) for r in ext_val_records(repo)]
    pending = sorted(({"canonical_path": f"{d}/{r['canonical_path']}", "sha256": r["sha256"],
                       "role": cohort} for cohort, d, r in recs), key=lambda c: c["sha256"])
    limit = math.ceil(FAILED_SHARE * len(pending))
    results, chunks = score_chunks(pending, launch, work, corpus, limit)
    by = {r["sha256"]: r for r in results}
    if set(by) != {r["sha256"] for _, _, r in recs} or len(results) != 73:
        raise Refusal("scored clips are not exactly the 73 VAL records")
    cases = []
    for cohort, d, r in sorted(recs, key=lambda x: (x[0], x[2]["sha256"])):
        cases.append(dict({k: r.get(k) for k in R18_KEYS}, cohort=cohort,
                          staged_path=f"{d}/{r['canonical_path']}",
                          detectors={CLIPDET: t3c.detector_entry(by[r["sha256"]],
                                                                 str(by[r["sha256"]]["chunk"]))}))
    peak = max(c["peak_rss_mb"] for c in chunks)
    payload = {
        "schema": SCHEMA_SCORES, "task_id": TASK_ID, "authority": AUTHORITY,
        "eval_contract_id": t3c.EVAL_CONTRACT_ID, "platform_lineage": t3c.PLATFORM_LINEAGE,
        "gate_spec_sha256": gate_sha, "upstream_verified": upstream, "free_gib_at_start": free,
        "smoke_preflight": {k: preflight.get(k) for k in ("verdict", "reference", "comparison",
                                                          "peak_rss_mb")},
        "eval_contract": {"image": t3c.MAC_IMAGE, "image_id": t3c.MAC_IMAGE_ID,
                          "resource_flags": mp.RESOURCE_FLAGS,
                          "worker": "r19_t2_mac_pilot._worker (sealed, unchanged)",
                          "corpus_mount": "~/deepguard-r19-t6-val-corpus (read-only)",
                          "cache_mount": f"{t3c.PROFILE}:{t2.CONTAINER_CACHE}:ro",
                          "chunk_size": CHUNK},
        "execution": {"containers": len(chunks), "peak_rss_mb": peak,
                      "rss_ceiling_mb": t3c.RSS_CEILING_MB[CLIPDET],
                      "within_ceiling": peak <= t3c.RSS_CEILING_MB[CLIPDET],
                      "failed_limit": limit, "chunks": chunks},
        "detectors_run": [CLIPDET], "not_run": ["B7", "LipForensics", "D3", "CORVI", "NVIDIA SVD"],
        "prior_val_evidence_disclosure": PRIOR_DISCLOSURE,
        "scored_splits": [VAL], "cohort_sizes": {R18_VAL: 60, EXT: 13},
        "locked_test_opened": False, "r19_ext_ai_test_opened": False, "cases": cases}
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

def build_cases(scores, r18_t5_rows):
    """VAL cases with their readings; B7/LIP from R18-T5 on R18-VAL, NOT_SCORED on EXT."""
    require_val(scores["cases"])
    t5rows = {c["sha256"]: c for c in r18_t5_rows}
    cases = []
    for s in scores["cases"]:
        clip = t5._clip(s["detectors"])
        if clip["status"] == SUCCESS and t5.pool(t5.POOL_MEAN, clip["units"]) != clip["score"]:
            raise Refusal(f"{s['sha256'][:12]}: POOL_MEAN differs from the persisted score")
        if s["cohort"] == R18_VAL:
            det = t5rows[s["sha256"]]["detectors"]
            b7 = t5._specialist(det.get("face_manipulation"), "mean", "frames_scored")
            lip = t5._specialist(det.get("lip_forensics"), "sigmoid_mean_logit", "windows_scored")
        else:
            b7, lip = {"status": NOT_SCORED}, {"status": NOT_SCORED}
        cases.append({"sha256": s["sha256"], "split": s["split"], "cohort": s["cohort"],
                      "truth": s["ground_truth"], "source_cluster_id": s["source_cluster_id"],
                      "source_collection_id": s["source_collection_id"],
                      "capture_domain": s["capture_domain"], "face_present": s["face_present"],
                      "generator_family": s["generator_family"], "clip": clip,
                      "svd": {"status": NOT_SCORED}, "b7": b7, "lip": lip})
    sizes = {k: (sum(c["truth"] == AI for c in cases if c["cohort"] == k),
                 sum(c["truth"] == REAL for c in cases if c["cohort"] == k)) for k in
             EXPECTED_SIZES}
    if sizes != EXPECTED_SIZES or len(cases) != 73:
        raise Refusal(f"VAL case census differs: {sizes}")
    if set(t5rows) != {c["sha256"] for c in cases if c["cohort"] == R18_VAL}:
        raise Refusal("R18-T5 VAL rows and the scored R18-VAL cases differ")
    return require_val(cases)


def check_prior_b7(cases):
    real = [c["b7"]["score"] for c in cases if c["cohort"] == R18_VAL and c["truth"] == REAL
            and t5._specialist_ok(c["b7"])]
    above = sum(s >= TAU_B7 for s in real)
    if max(real) != PRIOR_B7_REAL_MAX or above != 1:
        raise Refusal("R18-VAL REAL B7 readings differ from the disclosed prior evidence")
    return {"max_b7_on_r18_val_real": max(real), "real_clips_at_or_above_tau_b7": above,
            "b7_success_real": len(real)}


def decide_all(cases, re_mod):
    out = {REF: {c["sha256"]: t5.decide_reference(re_mod, t5.REF_CF, c) for c in cases}}
    for cid in CHALLENGERS:
        out[cid] = {c["sha256"]: t5.decide(t5.CAND_BY_ID[cid], c, FROZEN_PARAMS[cid], {}, {})
                    for c in cases}
    return out


def check_reference(cases, decisions):
    got = {y: dict(Counter(decisions[REF][c["sha256"]][1] for c in cases
                           if c["cohort"] == R18_VAL and c["truth"] == y)) for y in (REAL, AI)}
    if got != REF_EXPECTED or any(o != ABSTAIN_U for o, _ in decisions[REF].values()):
        raise Refusal(f"{REF}: evaluate_v5 replay differs from the plan census: {got}")
    return True


def trigger(cid, c, reason):
    """Why a challenger fired on a case (used for the REAL FP forensics)."""
    if cid == C12:
        h = FROZEN_PARAMS[C12]["hinge"]
        z = (t5.pool(t5.POOL_TRIM1, c["clip"]["units"]) - h["z_mean"]) / h["z_std"]
        return "CLIPDET_ONLY" if z >= FROZEN_PARAMS[C12]["tau_clip"] else "HINGE_BOOSTED"
    return {CLIPDET: "CLIPDET_ONLY", "B7": "B7_ONLY_PRIOR_KNOWN",
            f"{CLIPDET}+B7": "BOTH_CLIPDET_AND_B7"}[reason]


def continuous_score(cid, c):
    if c["clip"]["status"] != SUCCESS:
        return None
    if cid == C12:
        return t5.hinge_score(c, FROZEN_PARAMS[C12]["hinge"])
    return t5.pool(t5.POOL_ORD6 if cid == C05 else t5.POOL_TRIM1, c["clip"]["units"])


# --- metrics --------------------------------------------------------------------------------------------------

def clopper_pearson(k, n):
    return t5.clopper_pearson(k, n)


def one_sided_upper(k, n):
    if n == 0:
        return None
    return 1.0 if k == n else float(beta.ppf(CI_LEVEL, k + 1, n - k))


def _rate(k, n):
    return k / n if n else None


def bs(labels, clusters, stat):
    return t4.bootstrap(labels, clusters, stat, n=N_BOOTSTRAP, seed=SEED)


def view_metrics(cid, rows, decisions):
    """rows: the cases of one view; one decider."""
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
            "b7_status_counts": dict(sorted(Counter(c["b7"]["status"] for c in real).items())),
            "fp_breakdown": {k: dict(sorted(Counter(str(c[k]) for c in fps).items())) for k in
                             ("source_collection_id", "capture_domain", "face_present")},
            "fp_trigger": dict(sorted(Counter(trigger(cid, c, o[c["sha256"]][1])
                                              for c in fps).items())) if cid != REF else {},
            "fp_cases": [{"sha256": c["sha256"], "source_collection_id": c["source_collection_id"],
                          "capture_domain": c["capture_domain"], "face_present": c["face_present"],
                          "b7": c["b7"].get("score"), "reason": o[c["sha256"]][1],
                          "trigger": trigger(cid, c, o[c["sha256"]][1]) if cid != REF else None}
                         for c in fps]})
    if ai:
        da = sum(o[c["sha256"]][0] in DECIDED for c in ai)
        det = np.array([o[c["sha256"]][0] == DETECTED for c in ai])
        tp = int(det.sum())
        unc = bs([1] * len(ai), [c["source_cluster_id"] for c in ai],
                 lambda i: {"v": float(det[i].mean())})
        fam = Counter(c["generator_family"] for c in ai if o[c["sha256"]][0] == DETECTED)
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
            "tp_by_generator_family": dict(sorted(fam.items())),
            "generator_families_with_tp_ge_1": len(fam),
            "ai_b7_status_counts": dict(sorted(Counter(c["b7"]["status"] for c in ai).items()))})
    return out


def views(cases):
    r18 = [c for c in cases if c["cohort"] == R18_VAL]
    ext = [c for c in cases if c["cohort"] == EXT]
    return {R18_VAL: r18, EXT: ext,
            f"{EXT}_VS_R18_VAL_REAL": ext + [c for c in r18 if c["truth"] == REAL]}


def discrimination(cid, rows):
    """AUROC / AUPRC of the challenger's continuous score, class-stratified cluster bootstrap."""
    usable = [(c, continuous_score(cid, c)) for c in rows]
    usable = [(c, s) for c, s in usable if s is not None]
    y = np.array([1 if c["truth"] == AI else 0 for c, _ in usable])
    s = np.array([v for _, v in usable])

    def stat(i):
        return {"auroc": t4.auroc(s[i][y[i] == 1], s[i][y[i] == 0]),
                "auprc": t4.auprc(s[i][y[i] == 1], s[i][y[i] == 0])}
    b = bs(list(y), [c["source_cluster_id"] for c, _ in usable], stat)
    point = stat(np.arange(len(usable)))
    return {"usable_ai": int(y.sum()), "usable_real": int((y == 0).sum()), **point,
            "cluster_bootstrap95": b["intervals"], "valid_replicates": b["valid_replicate_count"]}


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, monotone, capped at 1."""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m, run, out = len(order), 0.0, {}
    for j, k in enumerate(order):
        run = max(run, min(1.0, (m - j) * pvals[k]))
        out[k] = run
    return out


def paired_vs_reference(cases, decisions):
    ai = [c for c in cases if c["cohort"] == R18_VAL and c["truth"] == AI]
    b = np.array([decisions[REF][c["sha256"]][0] == DETECTED for c in ai])
    out, p = {}, {}
    for cid in CHALLENGERS:
        d = np.array([decisions[cid][c["sha256"]][0] == DETECTED for c in ai])
        n10, n01 = int((d & ~b).sum()), int((~d & b).sum())
        p[cid] = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        boot = bs([1] * len(ai), [c["source_cluster_id"] for c in ai],
                  lambda i, d=d: {"delta_recall": float(d[i].mean() - b[i].mean())})
        out[cid] = {"n10_challenger_only": n10, "n01_reference_only": n01,
                    "sign_test_p": float(p[cid]),
                    "delta_recall": float(d.mean() - b.mean()),
                    "delta_recall_cluster_bootstrap95": boot["intervals"].get("delta_recall"),
                    "valid_replicates": boot["valid_replicate_count"],
                    "comparison_interpretation": COMPARISON_INTERPRETATION}
    for cid, v in holm(p).items():
        out[cid]["p_holm"] = float(v)
    return out


# --- gates and selection ----------------------------------------------------------------------------------------

def gates(m, paired):
    """m: {view: metrics} for one challenger; paired: its paired comparison vs the reference."""
    r18, ext = m[R18_VAL], m[EXT]
    g = {}
    g["G_VAL_1"] = ({"pass": False, "status": NOT_EVALUABLE} if r18["decided_real"] == 0 else
                    {"pass": r18["observed_fp"] == 0, "status": "EVALUATED"})
    g["G_VAL_1"]["observed_fp"] = r18["observed_fp"]
    chk2 = {"r18_real_decided_ge_28_of_31": r18["decided_real"] * 10 >= 9 * r18["total_real"],
            "r18_ai_decided_ge_27_of_29": r18["decided_ai"] * 10 >= 9 * r18["total_ai"],
            "ext_ai_decided_ge_12_of_13": ext["decided_ai"] * 13 >= 12 * ext["total_ai"]}
    g["G_VAL_2"] = {"pass": all(chk2.values()), "status": "EVALUATED", "checks": chk2}
    lo = (paired["delta_recall_cluster_bootstrap95"] or [None])[0]
    chk3 = {"r18_tp_ge_8_of_29": r18["observed_tp"] >= 8,
            "p_holm_lt_0.05": paired["p_holm"] < ALPHA,
            "bootstrap_delta_recall_lower_gt_0": lo is not None and lo > 0.0}
    g["G_VAL_3"] = {"pass": all(chk3.values()), "status": "EVALUATED", "checks": chk3,
                    "comparison_interpretation": COMPARISON_INTERPRETATION}
    fam = r18["generator_families_with_tp_ge_1"]
    g["G_VAL_4"] = {"pass": fam >= 4, "status": "EVALUATED",
                    "generator_families_with_tp_ge_1": fam}
    chk5 = {"ext_ai_decided_ge_12_of_13": ext["decided_ai"] * 13 >= 12 * ext["total_ai"],
            "ext_tp_ge_1_of_13": ext["observed_tp"] >= 1}
    g["G_VAL_5"] = {"pass": all(chk5.values()), "status": "EVALUATED", "checks": chk5,
                    "label": LIMITED}
    return g


def rank_key(cid, m):
    r18, ext = m[cid][R18_VAL], m[cid][EXT]
    return (r18["observed_fp"], -r18["unconditional_end_to_end_ai_recall"],
            -r18["generator_families_with_tp_ge_1"], -ext["unconditional_end_to_end_ai_recall"],
            -r18["real_decision_coverage"], SIMPLICITY[t5.CAND_BY_ID[cid]["family"]],
            T5_RANK[cid])


def select(gate_results, m):
    """At most one PRIMARY_LOCKED_TEST_CHALLENGER; fail-closed NO_VIABLE_CHALLENGER."""
    qualified = [cid for cid in CHALLENGERS if all(g["pass"] for g in gate_results[cid].values())]
    ranked = sorted(qualified, key=lambda cid: rank_key(cid, m))
    return {"qualified": qualified,
            "ranking": [{"rank": i + 1, "id": cid, "key": list(rank_key(cid, m)),
                         "designation": PRIMARY if i == 0 else BACKUP}
                        for i, cid in enumerate(ranked)],
            "selected_for_r19_t7_locked_test": ranked[0] if ranked else None,
            "verdict": PRIMARY if ranked else NO_VIABLE}


# --- evaluate-val -------------------------------------------------------------------------------------------------

def evaluate_payloads(scores, r18_t5_rows, gate_sha, upstream, re_mod):
    """Pure: sealed scores + R18-T5 rows -> (metrics payload, decision payload)."""
    cases = build_cases(scores, r18_t5_rows)
    prior = check_prior_b7(cases)
    decisions = decide_all(cases, re_mod)
    check_reference(cases, decisions)
    vmap = views(cases)
    metrics = {cid: {v: view_metrics(cid, rows, decisions) for v, rows in vmap.items()}
               for cid in (REF,) + CHALLENGERS}
    paired = paired_vs_reference(cases, decisions)
    disc = {cid: {R18_VAL: discrimination(cid, vmap[R18_VAL]),
                  f"{EXT}_VS_R18_VAL_REAL": dict(discrimination(cid, vmap[
                      f"{EXT}_VS_R18_VAL_REAL"]), label=LIMITED)} for cid in CHALLENGERS}
    gate_results = {cid: gates(metrics[cid], paired[cid]) for cid in CHALLENGERS}
    selection = select(gate_results, metrics)
    common = {"task_id": TASK_ID, "authority": AUTHORITY, "gate_spec_sha256": gate_sha,
              "scores_sha256": scores["scores_sha256"],
              "prior_val_evidence_disclosure": dict(PRIOR_DISCLOSURE, verified=prior),
              "external_validation_label": LIMITED,
              "reference": {"id": REF, "label": REF_LABEL,
                            "comparison_interpretation": COMPARISON_INTERPRETATION,
                            "r18_val_rule_census": REF_EXPECTED, "parity_verified": True}}
    per_case = [{"sha256": c["sha256"], "cohort": c["cohort"], "truth": c["truth"],
                 "source_cluster_id": c["source_cluster_id"],
                 "generator_family": c["generator_family"], "face_present": c["face_present"],
                 "clipdet_status": c["clip"]["status"], "b7_status": c["b7"]["status"],
                 "outcomes": {k: list(decisions[k][c["sha256"]]) for k in decisions}}
                for c in sorted(cases, key=lambda x: (x["cohort"], x["sha256"]))]
    metrics_payload = dict(common, schema=SCHEMA_METRICS, upstream_verified=upstream,
                           bootstrap={"replicates": N_BOOTSTRAP, "seed": SEED,
                                      "ci_level": CI_LEVEL},
                           view_labels={EXT: LIMITED, f"{EXT}_VS_R18_VAL_REAL": LIMITED},
                           metrics=metrics, paired_vs_reference=paired, discrimination=disc,
                           case_outcomes=per_case)
    metrics_payload["metrics_sha256"] = t2.canonical_sha256(metrics_payload, key="metrics_sha256")
    decision = dict(common, schema=SCHEMA_DECISION,
                    metrics_sha256=metrics_payload["metrics_sha256"],
                    challengers=[{"id": cid, "family": t5.CAND_BY_ID[cid]["family"],
                                  "parameters": FROZEN_PARAMS[cid],
                                  "gates": gate_results[cid],
                                  "passes_all_val_gates": cid in selection["qualified"],
                                  "ELIGIBLE_FOR_R19_T7_LOCKED_TEST":
                                      cid == selection["selected_for_r19_t7_locked_test"]}
                                 for cid in CHALLENGERS],
                    gate_definitions=GATES, ranking_rules=RANKING, selection=selection,
                    locked_test_opened=False, r19_ext_ai_test_opened=False,
                    r19_t7_started=False,
                    no_automatic_authorization=spec_body()["no_automatic_authorization"])
    decision["decision_sha256"] = t2.canonical_sha256(decision, key="decision_sha256")
    return metrics_payload, decision


def evaluate_val(seals=None, out_dir=None, repo=REPO, spec_path=None):
    gate_sha = verify_spec(spec_path)
    upstream = verify_upstream(repo)
    check_registry(repo)
    re_mod = t5.load_engine(repo)
    t5.check_engine(re_mod)
    _, scores = load_sealed(SCORES_NAME, seals)
    if scores["gate_spec_sha256"] != gate_sha:
        raise Refusal("VAL scores were produced under a different gate spec")
    r18 = json.loads((Path(repo) / R18_T5_SCORES).read_text())
    if r18["partition"] != VAL:
        raise Refusal("R18-T5 scores are not the VAL partition")
    metrics, decision = evaluate_payloads(scores, r18["cases"], gate_sha, upstream, re_mod)
    checks = {}
    for name, payload in ((METRICS_NAME, metrics), (DECISION_NAME, decision)):
        checks[name] = publish(name, payload, seals, Path(out_dir) / name if out_dir else None)
    return metrics, decision, checks


# --- report ---------------------------------------------------------------------------------------------------

def _f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def _ci(iv, nd=3):
    return "—" if not iv else f"[{iv[0]:.{nd}f}, {iv[1]:.{nd}f}]"


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def hinge_attribution(cases):
    """C_R19_12 R18-VAL detections that need the B7 hinge (prior R18-T5 VAL evidence)."""
    h, tau = FROZEN_PARAMS[C12]["hinge"], FROZEN_PARAMS[C12]["tau_clip"]
    out = []
    for c in cases:
        if c["cohort"] != R18_VAL or c["clip"]["status"] != SUCCESS:
            continue
        s = t5.hinge_score(c, h)
        z = (t5.pool(t5.POOL_TRIM1, c["clip"]["units"]) - h["z_mean"]) / h["z_std"]
        if s >= tau > z:
            out.append({"sha256": c["sha256"], "truth": c["truth"],
                        "generator_family": c["generator_family"], "z_clipdet": z, "S": s,
                        "margin": s - tau, "b7": c["b7"]["score"]})
    return out


def render_report(spec, scores, metrics, decision, boosted=()):
    m, sel, pr = metrics["metrics"], decision["selection"], metrics["paired_vs_reference"]
    names = (REF,) + CHALLENGERS
    gate_rows = [[c["id"]] + [("PASS" if c["gates"][g]["pass"] else "FAIL") +
                              (f" ({c['gates'][g]['status']})" if c["gates"][g]["status"] !=
                               "EVALUATED" else "") for g in GATES] +
                 ["yes" if c["passes_all_val_gates"] else "no"] for c in decision["challengers"]]
    real_rows = [[k, x["decided_real"], _f(x["real_decision_coverage"]), x["observed_fp"],
                  _f(x["conditional_fpr_on_decided_real"]), _ci(x["fpr_cp95"]),
                  _f(x["fpr_one_sided_95_upper"]), json.dumps(x["fp_trigger"])]
                 for k in names for x in [m[k][R18_VAL]]]
    ai_rows = [[k, x["decided_ai"], _f(x["ai_decision_coverage"]), x["observed_tp"],
                _f(x["unconditional_end_to_end_ai_recall"]), _ci(x["unconditional_recall_cp95"]),
                _ci(x["unconditional_recall_cluster_bootstrap95"]["ci"]),
                x["generator_families_with_tp_ge_1"], json.dumps(x["tp_by_generator_family"])]
               for k in names for x in [m[k][R18_VAL]]]
    ext_rows = [[k, x["decided_ai"], x["observed_tp"], _f(x["unconditional_end_to_end_ai_recall"]),
                 _ci(x["unconditional_recall_cp95"])] for k in names for x in [m[k][EXT]]]
    pair_rows = [[cid, p["n10_challenger_only"], p["n01_reference_only"],
                  f"{p['sign_test_p']:.6g}", f"{p['p_holm']:.6g}", _f(p["delta_recall"]),
                  _ci(p["delta_recall_cluster_bootstrap95"])] for cid, p in pr.items()]
    disc_rows = [[cid, v, _f(d["auroc"]), _ci(d["cluster_bootstrap95"].get("auroc")),
                  _f(d["auprc"]), _ci(d["cluster_bootstrap95"].get("auprc"))]
                 for cid, dd in metrics["discrimination"].items() for v, d in dd.items()]
    fp_rows = [[cid, f["sha256"][:12], f["source_collection_id"], f["capture_domain"],
                f["face_present"], _f(f["b7"], 4), f["trigger"]]
               for cid in CHALLENGERS for f in m[cid][R18_VAL]["fp_cases"]]
    rank_rows = [[r["rank"], r["id"], r["designation"], r["key"]] for r in sel["ranking"]]
    ex = scores["execution"]
    verdict = (f"`{sel['verdict']}`: **{sel['selected_for_r19_t7_locked_test']}** is the single "
               "challenger eligible for R19-T7 (LOCKED_TEST). R19-T7 has not been started."
               if sel["selected_for_r19_t7_locked_test"] else
               f"`{NO_VIABLE}`: no frozen challenger passes G_VAL_1-G_VAL_5. R18-LOCKED_TEST (91) "
               "and R19-EXT-AI-TEST (30) stay SEALED_UNSCORED.")
    pd = decision["prior_val_evidence_disclosure"]
    tp = {k: m[k][R18_VAL]["observed_tp"] for k in CHALLENGERS}
    boost_rows = [[b["sha256"][:12], b["truth"], b["generator_family"], f"{b['z_clipdet']:.4f}",
                   f"{b['S']:.4f}", f"{b['margin']:.6f}", f"{b['b7']:.4f}"] for b in boosted]
    boost_ai = sum(b["truth"] == AI for b in boosted)
    findings = [
        "## Findings for the Architect", "",
        f"- C_R19_12 R18-VAL AI TP = {tp[C12]}, of which {boost_ai} need the B7 hinge term "
        "(CLIPDET z alone is below tau). That B7 term reads PRIOR_R18_T5_VAL_EVIDENCE. On "
        f"CLIPDET alone C_R19_12 would detect {tp[C12] - boost_ai}/29; C_R19_05 (CLIPDET only, "
        f"100% newly scored) detects {tp[C05]}/29.",
        "- The mechanical ranking (step 2, recall) therefore prefers C_R19_12 over C_R19_05 "
        "through prior-evidence B7 readings. The rule was applied as preregistered; nothing was "
        "changed in response.", "",
        table(["sha256", "truth", "family", "z (CLIPDET)", "S", "S - tau", "B7"], boost_rows)
        if boost_rows else "No hinge-boosted detection.", ""]
    return "\n".join([
        "# R19-T6 — VAL Promotion Eligibility Gate report", "",
        f"Authority: {AUTHORITY}. Generated by `{MODULE} report` from the sealed artifacts.", "",
        "## Verdict", "", verdict, "",
        "## Seals", "",
        f"- gate spec `gate_spec_sha256` {spec['gate_spec_sha256']} (sealed before any VAL media "
        "was staged)",
        f"- VAL scores `scores_sha256` {scores['scores_sha256']} / publication "
        f"{scores['publication_sha256']}",
        f"- metrics `metrics_sha256` {metrics['metrics_sha256']} / publication "
        f"{metrics['publication_sha256']}",
        f"- decision `decision_sha256` {decision['decision_sha256']} / publication "
        f"{decision['publication_sha256']}",
        f"- originals: `~/deepguard-private-archive/r19-t6-original-seals/` (0700/0600, "
        "SHA256SUMS)", "",
        "## Scope and inference", "",
        f"- New inference: {CLIPDET} only, 73 VAL clips (60 R18-VAL + 13 R19-EXT-AI-VAL), "
        f"r19-mac-cpu-eval-v1, {ex['containers']} containers, peak RSS {ex['peak_rss_mb']} MB "
        f"(ceiling {ex['rss_ceiling_mb']} MB).",
        f"- Smoke preflight: {scores['smoke_preflight']['verdict']} (max_abs_diff "
        f"{scores['smoke_preflight']['comparison']['max_abs_diff']}).",
        "- Not run: B7, LipForensics, D3, CORVI, NVIDIA SVD. R18-LOCKED_TEST and R19-EXT-AI-TEST "
        "were never extracted, copied, mounted or scored.",
        f"- Plan-text discrepancy: tau(C_R19_05) is {FROZEN_PARAMS[C05]['tau_clip']!r} in the sealed "
        f"R19-T5 registry; the plan quotes {PLAN_STATED[C05]['tau_clip']!r}. The registry value "
        "was replayed (repository wins).", "",
        "## Prior VAL evidence disclosure (Fix 3)", "",
        f"- CLIPDET VAL scores: `{pd['clipdet_val_scores_status']}`.",
        f"- B7 on R18-VAL: `{pd['b7_r18_val_scores_status']}` (computed and inspected in R18-T5).",
        f"- C_R19_10 known B7 REAL FP: max B7 on R18-VAL REAL {PRIOR_B7_REAL_MAX} >= tau_b7 "
        f"{TAU_B7} (`PRIOR_R18_T5_VAL_EVIDENCE`), verified: {pd['verified']}.",
        f"- {pd['not_entirely_unseen']}", f"- {pd['no_change_in_response']}", "",
        "## Gates", "", table(["challenger"] + list(GATES) + ["all pass"], gate_rows), "",
        "## R18-VAL REAL (31) — safety", "",
        table(["decider", "decided", "coverage", "FP", "cond. FPR", "CP95", "1-sided 95% upper",
               "FP trigger"], real_rows), "",
        "### R18-VAL REAL false positives", "",
        table(["challenger", "sha256", "collection", "capture domain", "face", "B7", "trigger"],
              fp_rows) if fp_rows else "None.", "",
        "## R18-VAL AI (29) — recall", "",
        table(["decider", "decided", "coverage", "TP", "recall", "CP95", "cluster bootstrap95",
               "families", "TP by family"], ai_rows), "",
        f"### Paired vs {REF} (counterfactual)", "", f"_{COMPARISON_INTERPRETATION}_", "",
        f"{REF}: {REF_LABEL}", "",
        table(["challenger", "n10", "n01", "sign p", "p_holm", "Δrecall", "Δ bootstrap95"],
              pair_rows), "",
        f"## R19-EXT-AI-VAL (13) — {LIMITED}", "",
        "N = 13 NFI Kling portrait clips from 1 held-out provider group; not proof of general "
        "external generalization. B7 and LipForensics: UNAVAILABLE_NOT_SCORED. The cluster "
        "bootstrap is degenerate (1 cluster).", "",
        table(["decider", "decided", "TP", "recall", "CP95"], ext_rows), "",
        "## Discrimination (continuous score, CLIPDET SUCCESS rows)", "",
        table(["challenger", "view", "AUROC", "95% CI", "AUPRC", "95% CI"], disc_rows), "",
        "## Mechanical selection", "",
        table(["rank", "challenger", "designation", "key"], rank_rows) if rank_rows else
        "No challenger qualified.", "", *findings,
        "## Boundaries", "",
        "- No production change (`apps/*`, `docker-compose*.yml`, migrations, `r9-v5.0.0`).",
        "- No git add / commit / push; R19-T7 not started; awaiting Architect FINAL PASS.", ""])


def report(out=REPORT):
    def pub(path, key):
        p = json.loads(Path(path).read_text())
        if not mp.seal_ok(p, key):
            raise Refusal(f"{Path(path).name} does not verify")
        return p
    spec = json.loads(SPEC.read_text())
    scores = pub(PUBLISHED[SCORES_NAME], "scores_sha256")
    cases = build_cases(scores, json.loads((REPO / R18_T5_SCORES).read_text())["cases"])
    text = render_report(spec, scores, pub(PUBLISHED[METRICS_NAME], "metrics_sha256"),
                         pub(PUBLISHED[DECISION_NAME], "decision_sha256"),
                         hinge_attribution(cases))
    Path(out).write_text(text)
    return out


# --- CLI ------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog=MODULE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("verify-preflight", "freeze-gate-spec", "stage-val-media", "smoke-preflight",
              "score-val", "evaluate-val", "report"):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    if a.cmd == "verify-preflight":
        out = verify_preflight()
    elif a.cmd == "freeze-gate-spec":
        verify_upstream()
        check_registry()
        out = {"gate_spec_sha256": freeze_spec()}
    elif a.cmd == "stage-val-media":
        check_disk()
        out = stage_val_media()
    elif a.cmd == "smoke-preflight":
        out = {k: v for k, v in smoke_preflight().items() if k in ("verdict", "comparison",
                                                                     "peak_rss_mb")}
    elif a.cmd == "score-val":
        p, check = score_val()
        out = {"scores_sha256": p["scores_sha256"], "publication_check": check}
    elif a.cmd == "evaluate-val":
        _, d, checks = evaluate_val()
        out = {"decision_sha256": d["decision_sha256"], "selection": d["selection"],
               "publication_checks": checks}
    else:
        out = {"report": str(report())}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

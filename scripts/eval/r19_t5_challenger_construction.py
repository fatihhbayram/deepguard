"""R19-T5: multi-signal challenger construction on the DEV partition only.

    python3 -m scripts.eval.r19_t5_challenger_construction freeze-spec      # Fix 5 seal, first
    python3 -m scripts.eval.r19_t5_challenger_construction measure-quality  # model-free container
    python3 -m scripts.eval.r19_t5_challenger_construction evaluate         # registry + metrics

Applies `r19_t5_implementation_plan.md` (Rev 3, Architect PASS WITH FIXES 1-7 + Rev 2
Corrections 1-3). No detector is run (`D_T5_4` Option A): every score is read from the sealed
R18-T4, R19-T3 and R19-T4 score files. The only container launched decodes DEV media to measure
sharpness and bitrate; it loads no model. B7 and LipForensics were never scored on the R19-T4
cohorts and stay `UNAVAILABLE_NOT_SCORED`. Every loaded case must be `split == "DEV"`; R18 VAL /
LOCKED_TEST and R19 VAL / TEST media and records are never opened (the sealed R19 VAL/TEST media
directory is never mounted).
"""

import argparse
import json
import math
import os
import socket
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t5_challenger_construction`
    sys.path.insert(0, str(_SCRIPTS))

from eval import r17_t4_analyze as r17  # noqa: E402
from eval import r18_t3_freeze_split as t3  # noqa: E402
from eval import r18_t4_characterize as t4  # noqa: E402
from eval import r18_t5_calibrate as r18t5  # noqa: E402
from eval import r19_t1_admit as t1  # noqa: E402
from eval import r19_t2_integrate as t2  # noqa: E402
from eval import r19_t2_mac_pilot as mp  # noqa: E402
from eval import r19_t3_characterize as t3c  # noqa: E402
from eval import r19_t4_expand_and_validate as t4v  # noqa: E402

REPO = t2.REPO
MODULE = "scripts.eval.r19_t5_challenger_construction"
TASK_ID = "R19-T5"
AUTHORITY = ("r19_t5_implementation_plan.md (Rev 3, Architect PASS WITH FIXES 1-7 + Rev 2 "
             "Corrections 1-3, 2026-11-30)")
SCHEMA_SPEC = "r19-t5-preregistered-challenger-spec-1"
SCHEMA_REGISTRY = "r19-t5-challenger-registry-1"
SCHEMA_METRICS = "r19-t5-dev-challenger-metrics-1"
SEED = 20261130
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
DEV = "DEV"
AI, REAL = t3.VERIFIED_AI, t3.VERIFIED_REAL
CLIPDET = t2.CLIPDET
SUCCESS = "SUCCESS"
NOT_SCORED = "UNAVAILABLE_NOT_SCORED"
EXPL = "EXPLORATORY_DEV_SELECTION_CRITERION"
NOT_EVALUABLE = "NOT_EVALUABLE"

SPEC = t2.SPECS / "r19_t5_preregistered_challenger_spec.json"
REGISTRY_NAME = "r19_t5_challenger_registry.json"
METRICS_NAME = "r19_t5_dev_challenger_metrics.json"
SEAL_KEY = {REGISTRY_NAME: "registry_sha256", METRICS_NAME: "metrics_sha256"}
PUBLISHED = {REGISTRY_NAME: t2.SPECS / REGISTRY_NAME, METRICS_NAME: t2.BASELINES / METRICS_NAME}
SEALS = Path.home() / "deepguard-private-archive/r19-t5-original-seals"
WORK = Path.home() / "deepguard-r19-t5-work"
CORPUS = t3c.CORPUS
DISK_STOP_GIB = 160.0
QUALITY_CHUNKS = 6

# --- the ten sealed upstream inputs (task packet, plan section 2.1) -----------------------------

RISK_ENGINE = "apps/api/app/risk_engine.py"
R18_FREEZE = "scripts/eval/specs/r18_t3_freeze.json"
R18_T4_SCORES = "scripts/eval/baselines/r18_t4_detector_scores.json"
R19_T3_SCORES = "scripts/eval/baselines/r19_t3_dev_detector_scores.json"
R19_T4_SCORES = "scripts/eval/baselines/r19_t4_dev_validation_scores.json"
UPSTREAM = (  # (path, seal key, sealed value, publication_sha256 or None)
    (RISK_ENGINE, "file_sha256",
     "ec37f87859066b899ea030c01b115b5bfbd8040c71f327910f458298a4b59f48", None),
    (R18_FREEZE, "manifest_sha256",
     "8197e0243f441865c00f28ef56132c47afb155079d3cf63b80424c85981f694b", None),
    (R18_T4_SCORES, "file_sha256",
     "fa762dc3378cc9a3a3513a962bbb6b8f795edca4e84892fd6a12f37b93b675c1", None),
    ("scripts/eval/specs/r19_t1_candidate_shortlist.json", "shortlist_sha256",
     "ecc68a5d56e15a39488718b92a1dfd1935d5b5e2dc9bbc161c8a702e471be3cb", None),
    (R19_T3_SCORES, "scores_sha256",
     "da4d65ca497bb1b0df41fbc5880068434cdcdb70d2ba11ec75460de17d03d504",
     "7f62a18a2756733635496f925eb98e58fd51e87b4cc8e1f3c91646070a9fe241"),
    ("scripts/eval/baselines/r19_t3_dev_characterization_metrics.json", "metrics_sha256",
     "44f2213e7a90292869345a689d2c767b93a500d2e0664e4d87fd6c327b3df857",
     "9731ae6139b0cdfde69d9101e8e7ff3dcf547fd7d79d62892e66a666a5be7937"),
    ("scripts/eval/specs/r19_t4_preregistered_methodology.json", "methodology_sha256",
     "567276e95f736c5b55d0086cbd0eb3ed8d262f4bf29cc2f0f353125b81a3d107", None),
    ("scripts/eval/specs/r19_t4_dataset_freeze.json", "freeze_sha256",
     "8e95f4cbf47d4e00d17aa4c841ffc5eb571586881761091429b6fae53e921ce7",
     "d1e78b4389cb613cd8e347948751cd68e7e92b4663892f931180e87cd003ad73"),
    (R19_T4_SCORES, "scores_sha256",
     "6d0df1ea96ff0ea3684d82defb42b700892a629748a0f690f511c3a37089d26e",
     "255ddacf241163dca53daa28915594eb0fe781608b3354efcf8504831a5db9f6"),
    ("scripts/eval/baselines/r19_t4_dev_validation_metrics.json", "metrics_sha256",
     "62d6d61dc044215b12ad4cb7df596cabb2c4c053b4b9e12c9d8b22bb03b37650",
     "ce0d4457139701d50a217e9dd75a5c0daef3286f08ebbe3005d6d5bc9e0e989a"),
)

# --- verified frozen constants (plan section 2.2) -------------------------------------------------

D_TOTAL_V5, SVD_T_HIGH, FACE_T_HIGH = 2, 0.9550971388816833, 0.9867589175701141
LIP_T_HIGH = 0.22962537594139576
B7_P90_REAL_PLAN = 0.6358179220131465
HINGE_WEIGHT = 0.50
# The plan's parenthetical threshold values; the binding definition is the derivation rule.
PLAN_STATED_TAU = {"C_R19_01_CLIPDET_MEAN_R18_0FP": 0.7775131724774839,
                   "C_R19_02_CLIPDET_MEAN_ALL_HN_0FP": 1.4871575981378558,
                   "B7": 0.8487463196118674, "LIP": 0.6395109295845033}
REF_EXPECTED = {  # plan Rev 2 Correction 1: R18-DEV rule-id census, class -> {rule_id: n}
    "REF_PROD_R9_V5_0_0_OBSERVED_R18_T4": {
        REAL: {"R9-200": 2, "R9-300": 65, "R9-301": 16},
        # The plan text says AI 43 R9-300 + 27 R9-301. Both SVD-hit AI clips (02c540565af3,
        # 031b5af1fa49) also carry B7 SUCCESS, so the sealed rows give 42 + 28 (== the plan's own
        # counterfactual 28 B7-unusable AI). Decided 2/72, abstained 70/72 and TP 2 match the plan.
        AI: {"R9-101": 2, "R9-300": 42, "R9-301": 28}},
    "REF_PROD_R9_V5_0_0_COUNTERFACTUAL_NO_SVD": {
        REAL: {"R9-300": 67, "R9-301": 16}, AI: {"R9-300": 44, "R9-301": 28}}}

# --- cohorts -------------------------------------------------------------------------------------

R18_DEV = "R18-DEV"
FMT, HN, EXT = "R19-FMT-DEV", "R19-HN-DEV", "R19-EXT-AI-DEV"
M_OF = {"FMT_SYM_5S_24FPS_NATIVE_CRF18": "M1", "FMT_SYM_5S_24FPS_540P_CRF23": "M2",
        "FMT_SYM_5S_30FPS_720P_CRF23": "M3"}
HN_LOWLIGHT, HN_CRF34 = "HN_LOWLIGHT_SENSOR_NOISE", "HN_SOCIAL_RECOMPRESS_CRF34"
HN_400K, HN_BLUR = "HN_LOW_BITRATE_400K", "HN_MOTION_DEFOCUS_BLUR"
HN_BEAUTY = "HN_BEAUTY_BILATERAL_FILTER"
HN_STANDIN = "HN_DIAGNOSTIC_STANDIN_CENTER_ELLIPSE_BG_BLUR"
HN_PRIMARY = (HN_LOWLIGHT, HN_CRF34, HN_400K, HN_BLUR)
HN_PRIMARY_ROLLUP, HN_STRESS_ROLLUP = "R19-HN-DEV_PRIMARY_ROLLUP", "R19-HN-DEV_STRESS_ROLLUP"
HN_CLEAN = "R19-HN-DEV_CLEAN_LOWLIGHT_PLUS_CRF34"
EXPECTED_SIZES = {  # view -> (AI, REAL)
    R18_DEV: (72, 83), "M1": (56, 59), "M2": (55, 59), "M3": (55, 60), EXT: (43, 83),
    HN_LOWLIGHT: (0, 61), HN_CRF34: (0, 65), HN_400K: (0, 62), HN_BLUR: (0, 63),
    HN_BEAUTY: (0, 51), HN_STANDIN: (0, 50), HN_PRIMARY_ROLLUP: (0, 251),
    HN_STRESS_ROLLUP: (0, 51), HN_CLEAN: (0, 126)}

# --- outcomes ------------------------------------------------------------------------------------

DETECTED, NEGATIVE = "DETECTED", "NOT_DETECTED"
ABSTAIN_Q, ABSTAIN_U = "ABSTAIN_LOW_QUALITY", "ABSTAIN_DETECTOR_UNAVAILABLE"
DECIDED = (DETECTED, NEGATIVE)

# --- preregistered candidates (plan section 3.2) ---------------------------------------------------

REF_OBS, REF_CF = "REF_PROD_R9_V5_0_0_OBSERVED_R18_T4", "REF_PROD_R9_V5_0_0_COUNTERFACTUAL_NO_SVD"
REFERENCES = (REF_OBS, REF_CF)
POOL_MEAN, POOL_TRIM1, POOL_ORD6, POOL_MED = ("POOL_MEAN", "POOL_TRIM_TOP1", "POOL_ORDER6_P75",
                                              "POOL_MEDIAN")
QG_BLUR, QG_JOINT = "QG_BLUR_P05", "QG_BLUR_BPP_JOINT"
TAU_R18, TAU_CLEAN, TAU_ALL = ("TAU_R18_DEV_0FP", "TAU_R18_PLUS_CLEAN_HN_0FP",
                               "TAU_R18_PLUS_ALL_PRIMARY_HN_0FP")


def _cand(cid, family, pool, gate, tau, kind="CLIP", specialists=()):
    return {"id": cid, "family": family, "pool": pool, "quality_gate": gate, "tau_rule": tau,
            "kind": kind, "specialists": list(specialists)}


CANDIDATES = (
    _cand("C_R19_01_CLIPDET_MEAN_R18_0FP", "A", POOL_MEAN, None, TAU_R18),
    _cand("C_R19_02_CLIPDET_MEAN_ALL_HN_0FP", "A", POOL_MEAN, None, TAU_ALL),
    _cand("C_R19_03_CLIPDET_TRIM1_R18_0FP", "B", POOL_TRIM1, None, TAU_R18),
    _cand("C_R19_04_CLIPDET_TRIM1_CLEAN_HN_0FP", "B", POOL_TRIM1, None, TAU_CLEAN),
    _cand("C_R19_05_CLIPDET_ORDER6_R18_0FP", "B", POOL_ORD6, None, TAU_R18),
    _cand("C_R19_06_CLIPDET_MEDIAN_R18_0FP", "B", POOL_MED, None, TAU_R18),
    _cand("C_R19_07_CLIPDET_MEAN_QBLUR_ALL_HN_0FP", "C", POOL_MEAN, QG_BLUR, TAU_ALL),
    _cand("C_R19_08_CLIPDET_TRIM1_QBLUR_ALL_HN_0FP", "C", POOL_TRIM1, QG_BLUR, TAU_ALL),
    _cand("C_R19_09_CLIPDET_TRIM1_QJOINT_ALL_HN_0FP", "C", POOL_TRIM1, QG_JOINT, TAU_ALL),
    _cand("C_R19_10_OR_CLIPDET_TRIM1_B7_MEAN_R18_0FP", "D", POOL_TRIM1, None, TAU_R18, "OR",
          ["B7"]),
    _cand("C_R19_11_OR_CLIPDET_TRIM1_QJOINT_B7_LIP_0FP", "D", POOL_TRIM1, QG_JOINT, TAU_ALL, "OR",
          ["B7", "LIP"]),
    _cand("C_R19_12_CORROBORATED_ZCLIP_B7_HINGE_R18_0FP", "E", POOL_TRIM1, None, TAU_R18,
          "HINGE", ["B7"]),
)
CAND_BY_ID = {c["id"]: c for c in CANDIDATES}
FAMILY_ORDER = "ABCDE"
MAX_FORWARDED = 3


class Refusal(t4v.Refusal):
    """A stop condition: nothing further runs."""


# --- preregistered specification (Fix 5) ----------------------------------------------------------

def spec_body():
    return {
        "schema": SCHEMA_SPEC, "task_id": TASK_ID, "authority": AUTHORITY,
        "label": EXPL,
        "governance": ("Every DEV 0-FP threshold and reading below is an "
                       f"{EXPL}, not production safety evidence. No candidate outside this table "
                       "may be created, tuned or evaluated. Gates are never relaxed and "
                       "thresholds never modified post hoc."),
        "upstream_digests": [{"path": p, "key": k, "sealed": v, "publication_sha256": pub}
                             for p, k, v, pub in UPSTREAM],
        "dev_only": {"guard": "every loaded case must have split == 'DEV'; any other split is "
                              "refused fail-closed",
                     "never_opened": ["R18-VAL (60)", "R18-LOCKED_TEST (91)",
                                      "R19-EXT-AI-VAL (13)", "R19-EXT-AI-TEST (30)",
                                      "~/deepguard-r19-t4-sealed-media/"]},
        "d_t5_4_option_a": ("Zero new detector inference. Scores are read only from "
                            "r19_t3_dev_detector_scores.json, r19_t4_dev_validation_scores.json "
                            "and r18_t4_detector_scores.json. B7 (face_manipulation) and "
                            "LipForensics (lip_forensics) on R19-FMT-DEV, R19-HN-DEV and "
                            f"R19-EXT-AI-DEV are '{NOT_SCORED}': never imputed, never copied "
                            "from a parent clip, never a negative clearance."),
        "production_references": {
            "ruleset": "r9-v5.0.0", "engine": f"{RISK_ENGINE}::evaluate_v5 (loaded by path, "
                                              "unchanged)",
            "constants": {"D_TOTAL_V5": D_TOTAL_V5, "SVD_T_HIGH": SVD_T_HIGH,
                          "FACE_T_HIGH": FACE_T_HIGH, "LIP_T_HIGH": LIP_T_HIGH,
                          "lip_forensics": "evidence_only, never read by evaluate_v5"},
            "decided": ("MANIPULATION_DETECTED (R9-100/101/102) or "
                        "NO_CALIBRATED_MANIPULATION_SIGNAL (R9-200, requires d_usable == 2 and "
                        "d_hits == 0)"),
            "abstained": ("INCONCLUSIVE (R9-300 / R9-301) whenever d_hits == 0 and d_usable < 2; "
                          "never a decided negative"),
            REF_OBS: {"inputs": "persisted r18_t4_detector_scores.json synthetic_video + "
                                "face_manipulation + lip_forensics rows",
                      "expected_r18_dev": REF_EXPECTED[REF_OBS],
                      "plan_text_discrepancy": (
                          "plan Rev 3 states AI 43 R9-300 + 27 R9-301; the sealed rows give "
                          "42 + 28 because both SVD-hit AI clips (02c540565af3, 031b5af1fa49) "
                          "have B7 SUCCESS. decided_ai 2/72, abstained_ai 70/72, observed_tp 2 "
                          "and every REAL figure match the plan. Repository wins (AGENTS.md).")},
            REF_CF: {"inputs": "svd = None; persisted face_manipulation + lip_forensics rows",
                     "expected_r18_dev": REF_EXPECTED[REF_CF]},
            "r19_t4_cohorts": f"svd, face and lip are {NOT_SCORED} -> evaluate_v5(None, None, "
                              "None)"},
        "frame_pooling": {
            "input": f"the 8 sealed {CLIPDET} unit_scores[*].ai_positive_score, "
                     "u(1) <= ... <= u(8) sorted",
            POOL_MEAN: "mean(u(1..8)) == the persisted score (asserted)",
            POOL_TRIM1: "mean(u(1..7)) (drops the single highest frame)",
            POOL_ORD6: "u(6) (3rd-highest of 8)",
            POOL_MED: "(u(4) + u(5)) / 2"},
        "quality_measurements": {
            "frames": "DETERMINISTIC_UNIFORM_8_PNG (r19_t2_integrate.extract_uniform_frames, "
                      "r19-mac-cpu-eval-v1 image ffmpeg), decoded in a model-free --network none "
                      "container with the corpus mounted read-only",
            "sharpness_lap_var": ("median over the sampled frames of var(L), L = 3x3 discrete "
                                  "Laplacian [[0,1,0],[1,-4,1],[0,1,0]] (cv2.Laplacian ksize=1, "
                                  "BORDER_REFLECT_101, float64) of the BT.601 luma "
                                  "0.299R + 0.587G + 0.114B (float64) of the canonical 224x224 "
                                  "evaluation crop (torchvision Resize(224, BICUBIC) + "
                                  "CenterCrop(224), the CLIPDET input geometry); var with ddof 0"),
            "bpp": "bitrate_bps / (width * height * fps); bitrate = video stream bit_rate, else "
                   "format bit_rate (ffprobe)",
            "unmeasurable": "a clip whose sharpness or bpp cannot be measured FAILS every "
                            "quality gate (abstains)"},
        "quality_gates": {
            "derivation_population": "R18-DEV VERIFIED_REAL only (83 clips); no VERIFIED_AI "
                                     "measurement is read by the floor derivation",
            "percentile": "np.percentile(values, 5, method='linear')",
            QG_BLUR: {"q_sharp": "P5(sharpness_lap_var | R18-DEV REAL)", "q_bpp": 0,
                      "pass": "sharpness_lap_var >= q_sharp", "fail_reason":
                          "ABSTAIN_LOW_QUALITY_BLUR"},
            QG_JOINT: {"q_sharp": "P5(sharpness_lap_var | R18-DEV REAL)",
                       "q_bpp": "P5(bpp | R18-DEV REAL)",
                       "pass": "sharpness_lap_var >= q_sharp and bpp >= q_bpp",
                       "fail_reason": "ABSTAIN_LOW_QUALITY_BLUR_OR_BPP"}},
        "threshold_rules": {
            "label": EXPL,
            TAU_R18: "nextafter(max{s(r): r in R18-DEV REAL, Q(r) = PASS}, +inf)",
            TAU_CLEAN: "nextafter(max{s(r): r in R18-DEV REAL u HN_LOWLIGHT_SENSOR_NOISE u "
                       "HN_SOCIAL_RECOMPRESS_CRF34, Q(r) = PASS}, +inf)",
            TAU_ALL: "nextafter(max{s(r): r in R18-DEV REAL u R19-HN-DEV primary (4 domains, "
                     "251), Q(r) = PASS}, +inf)",
            "specialists": "B7 and LIP: TAU_R18_DEV_0FP over R18-DEV REAL with status SUCCESS "
                           "(persisted score; LIP score = sigmoid of the mean window logit as "
                           "persisted)",
            "comparator": "a reading is a hit iff s >= tau"},
        "candidates": [dict(c, rule=CANDIDATE_RULES[c["id"]]) for c in CANDIDATES],
        "hinge": {"S": "z_trim1 + 0.50 * I[B7 == SUCCESS] * max(0, (s_B7 - p90_B7) / sigma_B7)",
                  "z_trim1": "(POOL_TRIM_TOP1 - mean) / std over R18-DEV REAL POOL_TRIM_TOP1 "
                             "(np.mean, np.std ddof 0)",
                  "p90_B7": "np.percentile(R18-DEV REAL B7 SUCCESS scores, 90, linear) "
                            f"(asserted == {B7_P90_REAL_PLAN})",
                  "sigma_B7": "np.std(R18-DEV REAL B7 SUCCESS scores, ddof 0)",
                  "missing": f"B7 not SUCCESS or {NOT_SCORED} adds 0.0 (never penalises or "
                             "clears)"},
        "outcomes": {DETECTED: "decided positive", NEGATIVE: "decided negative",
                     ABSTAIN_Q: "INCONCLUSIVE, input-quality gate failed",
                     ABSTAIN_U: "INCONCLUSIVE, deciding detector unavailable / coverage "
                                "incomplete"},
        "metrics": {
            "per_view": ["total_real", "decided_real", "abstained_real_low_quality",
                         "abstained_real_detector_unavailable", "real_decision_coverage",
                         "real_abstention_rate", "b7_status_counts", "lip_status_counts",
                         "observed_fp", "conditional_fpr_on_decided_real (+ exact "
                         "Clopper-Pearson 95% CI; null + NOT_EVALUABLE if decided_real == 0)",
                         "unconditional_fp_rate", "total_ai", "decided_ai",
                         "abstained_ai_low_quality", "abstained_ai_detector_unavailable",
                         "ai_decision_coverage", "ai_abstention_rate", "observed_tp",
                         "conditional_tpr_on_decided_ai (+ CP and cluster-bootstrap CI)",
                         "unconditional_end_to_end_ai_recall = observed_tp / total_ai (+ CP and "
                         "cluster-bootstrap CI)"],
            "views": {R18_DEV: "155 (72 AI / 83 REAL)", "M1/M2/M3": "R19-FMT-DEV per profile",
                      EXT: "43 NFI AI vs the 83 R18-DEV REAL controls",
                      "HN domains": "each R19-HN-DEV domain separately",
                      HN_PRIMARY_ROLLUP: "the 4 primary domains (251)",
                      HN_STRESS_ROLLUP: "HN_BEAUTY_BILATERAL_FILTER (51)",
                      HN_STANDIN: "reported separately, excluded from every rollup"},
            "bootstrap": {"replicates": N_BOOTSTRAP, "seed": SEED, "ci": "percentile 2.5/97.5",
                          "unit": "whole source_cluster_id clusters (R19-EXT-AI-DEV: the "
                                  "provider group, == source_cluster_id)"},
            "lineage": ("lineage_root_sha256 = parent_sha256 or sha256; derivatives carry the "
                        "parent's source_cluster_id and partition_unit_id; derivative cohorts are "
                        "evaluated per cohort/domain and as paired transitions against their "
                        "R18-DEV parent, never pooled with R18-DEV as independent observations")},
        "gates": {
            "G_DEV_1": "R18-DEV: decided_real == 0 -> NOT_EVALUABLE FAIL; else observed_fp == 0",
            "G_DEV_2": "coverage: R18-DEV REAL >= 0.85, R18-DEV AI >= 0.85, HN_LOWLIGHT + "
                       "HN_CRF34 REAL >= 0.85, HN primary rollup REAL >= 0.65, R19-EXT-AI-DEV AI "
                       ">= 0.80",
            "G_DEV_3": "decided_real == 0 in the primary rollup, HN_LOWLIGHT, HN_CRF34 or "
                       "HN_BEAUTY -> NOT_EVALUABLE FAIL; else observed_fp == 0 on HN_LOWLIGHT, "
                       "HN_CRF34 and HN_BEAUTY AND rollup observed_fp <= 4 AND rollup "
                       "observed_fp / decided_real <= 0.020 (checked independently)",
            "G_DEV_4": "each of M1..M3: decided_real == 0 -> NOT_EVALUABLE FAIL; else "
                       "observed_fp <= 1 AND observed_fp / decided_real <= 1/59 AND "
                       "unconditional_end_to_end_ai_recall >= 0.30",
            "G_DEV_5": "R18-DEV AI observed_tp >= 18 (of 72) AND R19-EXT-AI-DEV observed_tp >= 3 "
                       "(of 43)",
            "arithmetic": "ratios compared in exact integer arithmetic"},
        "ranking": ["1 ascending HN primary rollup conditional_fpr_on_decided_real (round 6)",
                    "2 descending R18-DEV unconditional_end_to_end_ai_recall",
                    "3 descending R19-EXT-AI-DEV unconditional_end_to_end_ai_recall",
                    "4 descending mean M1..M3 unconditional_end_to_end_ai_recall",
                    "5 descending HN primary rollup real_decision_coverage",
                    "6 family A < B < C < D < E, then ascending candidate number"],
        "forwarding": {"max_forwarded_challengers": MAX_FORWARDED,
                       "rule": "best-ranked qualifier of each distinct family in rank order up "
                               "to 3, then fill by overall rank",
                       "fail_closed": "0 qualifiers -> forwarded_challengers = [], verdict "
                                      "NO_VIABLE_CHALLENGER"},
        "no_automatic_authorization": ("Forwarding only makes a challenger eligible for the "
                                       "R19-T6 VAL gate. Nothing here changes production, "
                                       "r9-v5.0.0 or any threshold in use."),
    }


CANDIDATE_RULES = {
    "C_R19_01_CLIPDET_MEAN_R18_0FP": "DETECTED iff POOL_MEAN >= tau; decided iff CLIPDET SUCCESS",
    "C_R19_02_CLIPDET_MEAN_ALL_HN_0FP": "as C_R19_01 with TAU_R18_PLUS_ALL_PRIMARY_HN_0FP",
    "C_R19_03_CLIPDET_TRIM1_R18_0FP": "DETECTED iff POOL_TRIM_TOP1 >= tau",
    "C_R19_04_CLIPDET_TRIM1_CLEAN_HN_0FP": "DETECTED iff POOL_TRIM_TOP1 >= tau",
    "C_R19_05_CLIPDET_ORDER6_R18_0FP": "DETECTED iff POOL_ORDER6_P75 >= tau",
    "C_R19_06_CLIPDET_MEDIAN_R18_0FP": "DETECTED iff POOL_MEDIAN >= tau",
    "C_R19_07_CLIPDET_MEAN_QBLUR_ALL_HN_0FP": "Q fail -> ABSTAIN_LOW_QUALITY_BLUR; else "
                                              "DETECTED iff POOL_MEAN >= tau",
    "C_R19_08_CLIPDET_TRIM1_QBLUR_ALL_HN_0FP": "Q fail -> ABSTAIN_LOW_QUALITY_BLUR; else "
                                               "DETECTED iff POOL_TRIM_TOP1 >= tau",
    "C_R19_09_CLIPDET_TRIM1_QJOINT_ALL_HN_0FP": "Q fail -> ABSTAIN_LOW_QUALITY_BLUR_OR_BPP; "
                                                "else DETECTED iff POOL_TRIM_TOP1 >= tau",
    "C_R19_10_OR_CLIPDET_TRIM1_B7_MEAN_R18_0FP": (
        "DETECTED iff POOL_TRIM_TOP1 >= tau_clip OR (B7 SUCCESS and B7 >= tau_b7); decided iff "
        "CLIPDET SUCCESS or a hit; signals never averaged"),
    "C_R19_11_OR_CLIPDET_TRIM1_QJOINT_B7_LIP_0FP": (
        "DETECTED iff (Q PASS and POOL_TRIM_TOP1 >= tau_clip) OR (B7 SUCCESS and B7 >= tau_b7) "
        "OR (LIP SUCCESS and LIP >= tau_lip); decided iff (Q PASS and CLIPDET SUCCESS) or a hit; "
        "Q fail and no hit -> ABSTAIN_LOW_QUALITY_BLUR_OR_BPP (a quiet specialist never clears)"),
    "C_R19_12_CORROBORATED_ZCLIP_B7_HINGE_R18_0FP": (
        "DETECTED iff S >= tau (hinge below); decided iff CLIPDET SUCCESS"),
}


def build_spec():
    body = spec_body()
    body["spec_sha256"] = t2.canonical_sha256(body, key="spec_sha256")
    return body


def freeze_spec(path=None):
    """Seal the preregistered spec; refuse to overwrite a different one."""
    path = path or SPEC
    payload = build_spec()
    text = t1.dumps(payload)
    if Path(path).exists() and Path(path).read_text() != text:
        raise Refusal("a different preregistered spec is already sealed; refusing to overwrite")
    Path(path).write_text(text)
    return payload["spec_sha256"]


def verify_spec(path=None):
    """The sealed spec must exist, verify, and equal what this code would evaluate."""
    path = path or SPEC
    if not Path(path).exists():
        raise Refusal("preregistered spec not sealed: run freeze-spec before anything else")
    sealed = json.loads(Path(path).read_text())
    if t2.canonical_sha256(sealed, key="spec_sha256") != sealed.get("spec_sha256"):
        raise Refusal("preregistered spec seal does not verify")
    if sealed != build_spec():
        raise Refusal("code differs from the sealed preregistered spec")
    return sealed["spec_sha256"]


# --- upstream integrity (Step 0) -----------------------------------------------------------------

def verify_upstream(repo=REPO, table=UPSTREAM):
    out = {}
    for rel, key, want, pub in table:
        raw = (Path(repo) / rel).read_bytes()
        if key == "file_sha256":
            got, ok = t1.sha256_bytes(raw), True
        else:
            payload = json.loads(raw)
            got = payload.get(key)
            ok = not t3.verify_freeze(payload) if key == "manifest_sha256" else \
                mp.seal_ok(payload, key)
            ok = ok and (pub is None or payload.get("publication_sha256") == pub)
        if got != want or not ok:
            raise Refusal(f"{rel}: {key} does not verify against the task packet")
        out[rel] = {key: got, **({"publication_sha256": pub} if pub else {})}
    return out


def free_gib(path="/"):
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize / 2 ** 30


def check_disk():
    free = free_gib()
    if free < DISK_STOP_GIB:
        raise Refusal(f"free disk {free:.1f} GiB < {DISK_STOP_GIB} GiB")
    return round(free, 1)


# --- cases (DEV only, lineage preserved) ---------------------------------------------------------

def require_dev(records):
    bad = [r.get("sha256", "?")[:12] for r in records if r.get("split") != DEV]
    if bad:
        raise Refusal(f"non-DEV record refused (fail-closed split guard): {bad[:5]}")
    return records


def _specialist(row, score_field, count_field):
    if row is None:
        return {"status": NOT_SCORED}
    return {"status": row["status"], "provider_version": row.get("provider_version"),
            "score": row.get("score"),
            "count": (row.get("evidence") or {}).get(count_field), "score_field": score_field}


def _clip(det):
    d = det[CLIPDET]
    return {"status": d["status"], "score": d.get("score"),
            "units": [u["ai_positive_score"] for u in d.get("unit_scores") or []]}


def load_cases(repo=REPO):
    """Every DEV case with its sealed readings; refuses anything that is not DEV."""
    t3s = json.loads((Path(repo) / R19_T3_SCORES).read_text())
    t4s = json.loads((Path(repo) / R19_T4_SCORES).read_text())
    r18 = {c["sha256"]: c for c in json.loads((Path(repo) / R18_T4_SCORES).read_text())["cases"]}
    if t4s.get("scored_splits") != [DEV]:
        raise Refusal("R19-T4 scores claim a non-DEV scored split")
    parts = {r["sha256"]: r for r in require_dev(
        t3c.load_dev_partition(Path(repo) / R18_FREEZE))}
    require_dev(t3s["cases"])
    require_dev(t4s["cases"])
    if set(parts) != {c["sha256"] for c in t3s["cases"]} or set(parts) != set(r18):
        raise Refusal("R18-DEV case sets differ across the freeze and the score files")
    cases = []
    for c in t3s["cases"]:
        det = r18[c["sha256"]]["detectors"]
        cases.append({
            "sha256": c["sha256"], "canonical_path": c["canonical_path"], "split": c["split"],
            "cohort": R18_DEV, "domain": R18_DEV, "truth": c["ground_truth"],
            "eligibility": "ELIGIBLE_PRIMARY_BINARY", "is_derivative": False,
            "parent_sha256": None, "lineage_root_sha256": c["sha256"],
            "source_cluster_id": c["source_cluster_id"],
            "partition_unit_id": parts[c["sha256"]]["partition_unit_id"],
            "source_collection_id": c["source_collection_id"],
            "capture_domain": c["capture_domain"], "face_present": c["face_present"],
            "generator_family": c["generator_family"], "clip": _clip(c["detectors"]),
            "svd": _specialist(det.get("synthetic_video"), "probability", "total_clips"),
            "b7": _specialist(det.get("face_manipulation"), "mean", "frames_scored"),
            "lip": _specialist(det.get("lip_forensics"), "sigmoid_mean_logit",
                               "windows_scored")})
    for c in t4s["cases"]:
        cases.append({
            "sha256": c["sha256"], "canonical_path": c["canonical_path"], "split": c["split"],
            "cohort": c["cohort"], "domain": c["domain"], "truth": c["ground_truth"],
            "eligibility": c["binary_eval_eligibility"], "is_derivative": c["is_derivative"],
            "parent_sha256": c["parent_sha256"],
            "lineage_root_sha256": c["parent_sha256"] or c["sha256"],
            "source_cluster_id": c["source_cluster_id"],
            "partition_unit_id": c["partition_unit_id"],
            "source_collection_id": c["source_collection_id"],
            "capture_domain": c["capture_domain"], "face_present": c["face_present"],
            "generator_family": c["generator_family"], "clip": _clip(c["detectors"]),
            "svd": {"status": NOT_SCORED}, "b7": {"status": NOT_SCORED},
            "lip": {"status": NOT_SCORED}})
    check_lineage(cases)
    return require_dev(cases)


def check_lineage(cases):
    by = {c["sha256"]: c for c in cases if c["cohort"] == R18_DEV}
    for c in cases:
        if not c["is_derivative"]:
            continue
        p = by.get(c["parent_sha256"])
        if p is None:
            raise Refusal(f"{c['sha256'][:12]}: derivative parent is not an R18-DEV case")
        if (c["source_cluster_id"], c["partition_unit_id"], c["truth"]) != (
                p["source_cluster_id"], p["partition_unit_id"], p["truth"]):
            raise Refusal(f"{c['sha256'][:12]}: derivative lineage differs from its parent")
    return True


# --- views ---------------------------------------------------------------------------------------

def views(cases):
    """view -> list of cases; R19-EXT-AI-DEV is its 43 AI against the 83 R18-DEV REAL."""
    v = defaultdict(list)
    for c in cases:
        if c["cohort"] == R18_DEV:
            v[R18_DEV].append(c)
            if c["truth"] == REAL:
                v[EXT].append(c)
        elif c["cohort"] == FMT:
            v[M_OF[c["domain"]]].append(c)
        elif c["cohort"] == EXT:
            v[EXT].append(c)
        elif c["cohort"] == HN:
            v[c["domain"]].append(c)
            if c["domain"] in HN_PRIMARY:
                v[HN_PRIMARY_ROLLUP].append(c)
            if c["domain"] in (HN_LOWLIGHT, HN_CRF34):
                v[HN_CLEAN].append(c)
            if c["domain"] == HN_BEAUTY:
                v[HN_STRESS_ROLLUP].append(c)
        else:
            raise Refusal(f"unknown cohort {c['cohort']!r}")
    sizes = {k: (sum(c["truth"] == AI for c in x), sum(c["truth"] == REAL for c in x))
             for k, x in v.items()}
    if sizes != EXPECTED_SIZES:
        raise Refusal(f"view sizes differ from the frozen DEV partition: {sizes}")
    return dict(v)


# --- pooling, quality, thresholds ----------------------------------------------------------------

def pool(name, units):
    if len(units) != 8:
        raise Refusal(f"{CLIPDET} record has {len(units)} unit scores, not 8")
    u = sorted(units)
    if name == POOL_MEAN:
        return float(np.mean(units))
    if name == POOL_TRIM1:
        return float(np.mean(u[:7]))
    if name == POOL_ORD6:
        return float(u[5])
    if name == POOL_MED:
        return (u[3] + u[4]) / 2
    raise Refusal(f"unknown pool {name}")


def quality_floors(cases, quality):
    """QG floors from R18-DEV REAL only; AI measurements are never read here."""
    real = [c["sha256"] for c in cases if c["cohort"] == R18_DEV and c["truth"] == REAL]
    if len(real) != 83:
        raise Refusal(f"quality floors need the 83 R18-DEV REAL clips, got {len(real)}")
    sharp = [quality[s]["sharpness_lap_var"] for s in real]
    bpp = [quality[s]["bpp"] for s in real]
    if any(x is None for x in sharp + bpp):
        raise Refusal("an R18-DEV REAL clip has no quality measurement")
    q_sharp = float(np.percentile(sharp, 5, method="linear"))
    q_bpp = float(np.percentile(bpp, 5, method="linear"))
    return {QG_BLUR: {"q_sharp": q_sharp, "q_bpp": 0.0},
            QG_JOINT: {"q_sharp": q_sharp, "q_bpp": q_bpp},
            "derivation": {"population": "R18-DEV VERIFIED_REAL", "n": len(real),
                           "ai_measurements_read": 0, "percentile": 5, "method": "linear"}}


def quality_pass(gate, q, floors):
    if gate is None:
        return True
    s, b = (q or {}).get("sharpness_lap_var"), (q or {}).get("bpp")
    f = floors[gate]
    if s is None or (gate == QG_JOINT and b is None):
        return False  # unmeasurable media fails closed
    return s >= f["q_sharp"] and (gate == QG_BLUR or b >= f["q_bpp"])


def tau_population(cases, rule):
    def member(c):
        if c["truth"] != REAL:
            return False
        if c["cohort"] == R18_DEV:
            return True
        if c["cohort"] != HN:
            return False
        if rule == TAU_CLEAN:
            return c["domain"] in (HN_LOWLIGHT, HN_CRF34)
        return rule == TAU_ALL and c["domain"] in HN_PRIMARY
    return [c for c in cases if member(c)]


def zero_fp_tau(scores):
    if not scores:
        raise Refusal("0-FP threshold over an empty population")
    return float(np.nextafter(max(scores), np.inf))


def _specialist_ok(sig):
    return sig["status"] == SUCCESS and isinstance(sig.get("score"), (int, float))


def derive_thresholds(cases, quality, floors):
    """Every preregistered candidate's numeric parameters (EXPLORATORY_DEV_SELECTION_CRITERION)."""
    r18_real = [c for c in cases if c["cohort"] == R18_DEV and c["truth"] == REAL]
    b7 = [c["b7"]["score"] for c in r18_real if _specialist_ok(c["b7"])]
    lip = [c["lip"]["score"] for c in r18_real if _specialist_ok(c["lip"])]
    trim = [pool(POOL_TRIM1, c["clip"]["units"]) for c in r18_real]
    hinge = {"z_mean": float(np.mean(trim)), "z_std": float(np.std(trim)),
             "b7_p90": float(np.percentile(b7, 90, method="linear")), "b7_sigma":
                 float(np.std(b7)), "weight": HINGE_WEIGHT, "n_real_clip": len(trim),
             "n_real_b7": len(b7)}
    if hinge["b7_p90"] != B7_P90_REAL_PLAN:
        raise Refusal(f"B7 REAL p90 {hinge['b7_p90']!r} differs from the plan's verified value")
    spec_tau = {"B7": zero_fp_tau(b7), "LIP": zero_fp_tau(lip)}
    out = {}
    for c in CANDIDATES:
        pop = [r for r in tau_population(cases, c["tau_rule"])
               if quality_pass(c["quality_gate"], quality.get(r["sha256"]), floors)]
        if c["kind"] == "HINGE":
            s = [hinge_score(r, hinge) for r in pop]
        else:
            s = [pool(c["pool"], r["clip"]["units"]) for r in pop]
        p = {"tau_clip": zero_fp_tau(s), "tau_population_n": len(pop), "label": EXPL}
        if "B7" in c["specialists"] and c["kind"] == "OR":
            p["tau_b7"] = spec_tau["B7"]
        if "LIP" in c["specialists"]:
            p["tau_lip"] = spec_tau["LIP"]
        if c["kind"] == "HINGE":
            p["hinge"] = hinge
        if c["quality_gate"]:
            p["quality_floor"] = floors[c["quality_gate"]]
        out[c["id"]] = p
    return out, spec_tau, hinge


def hinge_score(c, h):
    z = (pool(POOL_TRIM1, c["clip"]["units"]) - h["z_mean"]) / h["z_std"]
    if _specialist_ok(c["b7"]):
        z += h["weight"] * max(0.0, (c["b7"]["score"] - h["b7_p90"]) / h["b7_sigma"])
    return float(z)


# --- decisions -----------------------------------------------------------------------------------

def load_engine(repo=REPO):
    return r17.load_risk_engine(Path(repo) / RISK_ENGINE)


def check_engine(re_mod):
    got = (re_mod.D_TOTAL_V5, re_mod.SVD_T_HIGH, re_mod.FACE_T_HIGH, re_mod.LIP_T_HIGH)
    if got != (D_TOTAL_V5, SVD_T_HIGH, FACE_T_HIGH, LIP_T_HIGH):
        raise Refusal(f"risk engine constants differ from the plan: {got}")
    return True


def _evidence(re_mod, sig, kind):
    if sig["status"] == NOT_SCORED:
        return None
    if kind == "svd":
        return re_mod.SvdEvidence(re_mod.SVD_PROVIDER, re_mod.SVD_SIGNAL_TYPE, sig["status"],
                                  sig["provider_version"], sig["score"], sig["count"])
    if kind == "face":
        return re_mod.FaceEvidence(re_mod.FACE_PROVIDER, re_mod.FACE_SIGNAL_TYPE, sig["status"],
                                   sig["provider_version"], sig["score"], sig["count"])
    return re_mod.LipEvidence(re_mod.LIP_PROVIDER, re_mod.LIP_SIGNAL_TYPE, sig["status"],
                              sig["provider_version"], sig["score"], sig["count"])


def decide_reference(re_mod, ref, c):
    svd = None if ref == REF_CF else _evidence(re_mod, c["svd"], "svd")
    d = re_mod.evaluate_v5(svd=svd, face=_evidence(re_mod, c["b7"], "face"),
                           lip=_evidence(re_mod, c["lip"], "lip"))
    out = {re_mod.VERDICT_MANIPULATION_DETECTED: DETECTED, re_mod.VERDICT_NO_SIGNAL: NEGATIVE,
           re_mod.VERDICT_INCONCLUSIVE: ABSTAIN_U}[d.risk_level]
    return out, d.rule_id


def decide(cand, c, params, quality, floors):
    """(outcome, reason) for one preregistered challenger on one case."""
    clip_ok = c["clip"]["status"] == SUCCESS
    q_ok = quality_pass(cand["quality_gate"], quality.get(c["sha256"]), floors)
    gate_reason = {QG_BLUR: "ABSTAIN_LOW_QUALITY_BLUR",
                   QG_JOINT: "ABSTAIN_LOW_QUALITY_BLUR_OR_BPP"}.get(cand["quality_gate"])
    hits = []
    if cand["kind"] == "OR":
        if "B7" in cand["specialists"] and _specialist_ok(c["b7"]) and \
                c["b7"]["score"] >= params["tau_b7"]:
            hits.append("B7")
        if "LIP" in cand["specialists"] and _specialist_ok(c["lip"]) and \
                c["lip"]["score"] >= params["tau_lip"]:
            hits.append("LIP")
    if clip_ok and q_ok:
        s = hinge_score(c, params["hinge"]) if cand["kind"] == "HINGE" else \
            pool(cand["pool"], c["clip"]["units"])
        if s >= params["tau_clip"]:
            hits.insert(0, CLIPDET)
    if hits:
        return DETECTED, "+".join(hits)
    if not clip_ok:
        return ABSTAIN_U, f"{CLIPDET}_{c['clip']['status']}"
    if not q_ok:
        return ABSTAIN_Q, gate_reason
    return NEGATIVE, "BELOW_ALL_THRESHOLDS"


def decide_all(cases, params, quality, floors, re_mod):
    """{candidate_or_reference: {sha256: (outcome, reason)}}."""
    out = {r: {c["sha256"]: decide_reference(re_mod, r, c) for c in cases} for r in REFERENCES}
    for cand in CANDIDATES:
        out[cand["id"]] = {c["sha256"]: decide(cand, c, params[cand["id"]], quality, floors)
                           for c in cases}
    return out


def check_reference_parity(cases, decisions):
    for ref, want in REF_EXPECTED.items():
        got = {y: dict(Counter(decisions[ref][c["sha256"]][1] for c in cases
                               if c["cohort"] == R18_DEV and c["truth"] == y)) for y in (REAL, AI)}
        if got != want:
            raise Refusal(f"{ref}: evaluate_v5 replay differs from the plan census: {got}")
    return True


# --- metrics -------------------------------------------------------------------------------------

def clopper_pearson(k, n):
    return r18t5.clopper_pearson(k, n, CI_LEVEL)


def _rate(k, n):
    return k / n if n else None


def ai_bootstrap(rows):
    """Cluster bootstrap over whole AI source clusters: unconditional and conditional recall."""
    clusters = [c["source_cluster_id"] for c, _ in rows]
    det = np.array([o == DETECTED for _, o in rows])
    dec = np.array([o in DECIDED for _, o in rows])
    labels = [1] * len(rows)
    unc = t4.bootstrap(labels, clusters, lambda i: {"v": float(det[i].mean())},
                       n=N_BOOTSTRAP, seed=SEED)

    def cond(i):
        d = dec[i].sum()
        return {"v": float(det[i].sum() / d) if d else None}
    con = t4.bootstrap(labels, clusters, cond, n=N_BOOTSTRAP, seed=SEED)
    pick = lambda b: {"ci": b["intervals"].get("v"), "valid_replicates": b["valid_replicate_count"]}
    return pick(unc), pick(con)


def view_metrics(rows):
    """rows: [(case, outcome)] for one candidate on one view."""
    real = [(c, o) for c, o in rows if c["truth"] == REAL]
    ai = [(c, o) for c, o in rows if c["truth"] == AI]
    m = {}
    if real:
        dr = sum(o in DECIDED for _, o in real)
        fp = sum(o == DETECTED for _, o in real)
        m.update({
            "total_real": len(real), "decided_real": dr,
            "abstained_real_low_quality": sum(o == ABSTAIN_Q for _, o in real),
            "abstained_real_detector_unavailable": sum(o == ABSTAIN_U for _, o in real),
            "real_decision_coverage": _rate(dr, len(real)),
            "real_abstention_rate": _rate(len(real) - dr, len(real)),
            "observed_fp": fp, "conditional_fpr_on_decided_real": _rate(fp, dr),
            "fpr_status": "EVALUABLE" if dr else NOT_EVALUABLE,
            "fpr_cp95": clopper_pearson(fp, dr), "unconditional_fp_rate": _rate(fp, len(real)),
            "b7_status_counts": dict(sorted(Counter(c["b7"]["status"] for c, _ in real).items())),
            "lip_status_counts": dict(sorted(Counter(c["lip"]["status"] for c, _ in real)
                                             .items())),
            "label": EXPL})
    if ai:
        da = sum(o in DECIDED for _, o in ai)
        tp = sum(o == DETECTED for _, o in ai)
        unc_bs, con_bs = ai_bootstrap(ai)
        m.update({
            "total_ai": len(ai), "decided_ai": da,
            "abstained_ai_low_quality": sum(o == ABSTAIN_Q for _, o in ai),
            "abstained_ai_detector_unavailable": sum(o == ABSTAIN_U for _, o in ai),
            "ai_decision_coverage": _rate(da, len(ai)),
            "ai_abstention_rate": _rate(len(ai) - da, len(ai)),
            "observed_tp": tp, "conditional_tpr_on_decided_ai": _rate(tp, da),
            "tpr_status": "EVALUABLE" if da else NOT_EVALUABLE,
            "conditional_tpr_cp95": clopper_pearson(tp, da),
            "conditional_tpr_cluster_bootstrap95": con_bs if da else None,
            "unconditional_end_to_end_ai_recall": tp / len(ai),
            "unconditional_recall_cp95": clopper_pearson(tp, len(ai)),
            "unconditional_recall_cluster_bootstrap95": unc_bs,
            "ai_b7_status_counts": dict(sorted(Counter(c["b7"]["status"] for c, _ in ai).items())),
            "ai_lip_status_counts": dict(sorted(Counter(c["lip"]["status"] for c, _ in ai)
                                                .items()))})
    return m


def all_metrics(view_map, decisions):
    return {cid: {v: view_metrics([(c, decisions[cid][c["sha256"]][0]) for c in rows])
                  for v, rows in sorted(view_map.items())}
            for cid in list(REFERENCES) + [c["id"] for c in CANDIDATES]}


def subgroups(cases, decisions):
    """R18-DEV subgroup counts per candidate (face_present, generator, collection, domain)."""
    r18 = [c for c in cases if c["cohort"] == R18_DEV]
    out = {}
    for cid, dec in decisions.items():
        g = {}
        for key in ("face_present", "generator_family", "source_collection_id", "capture_domain"):
            groups = defaultdict(list)
            for c in r18:
                groups[f"{c['truth']}|{c[key]}"].append(dec[c["sha256"]][0])
            g[key] = {k: {"total": len(v), "decided": sum(o in DECIDED for o in v),
                          "detected": sum(o == DETECTED for o in v)}
                      for k, v in sorted(groups.items())}
        out[cid] = g
    return out


def paired_deltas(cases, decisions, bases=(REF_OBS, REF_CF, CANDIDATES[0]["id"])):
    """R18-DEV paired comparison of every candidate against each base, cluster bootstrap CI."""
    r18 = [c for c in cases if c["cohort"] == R18_DEV]
    labels = [1 if c["truth"] == AI else 0 for c in r18]
    clusters = [c["source_cluster_id"] for c in r18]
    y = np.array(labels)
    out = {}
    for base in bases:
        b = np.array([decisions[base][c["sha256"]][0] == DETECTED for c in r18])
        per = {}
        for cand in CANDIDATES:
            d = np.array([decisions[cand["id"]][c["sha256"]][0] == DETECTED for c in r18])

            def stat(i, d=d):
                ai, rl = i[y[i] == 1], i[y[i] == 0]
                return {"delta_recall": float(d[ai].mean() - b[ai].mean()),
                        "delta_unconditional_fp_rate": float(d[rl].mean() - b[rl].mean())}
            bs = t4.bootstrap(labels, clusters, stat, n=N_BOOTSTRAP, seed=SEED)
            per[cand["id"]] = {
                "ai_gained": int((d & ~b & (y == 1)).sum()),
                "ai_lost": int((~d & b & (y == 1)).sum()),
                "real_fp_added": int((d & ~b & (y == 0)).sum()),
                "real_fp_removed": int((~d & b & (y == 0)).sum()),
                "delta_tp": int(d[y == 1].sum() - b[y == 1].sum()),
                "delta_fp": int(d[y == 0].sum() - b[y == 0].sum()),
                "delta_recall": float(d[y == 1].mean() - b[y == 1].mean()),
                "cluster_bootstrap95": bs["intervals"]}
        out[base] = per
    return out


def lineage_transitions(cases, decisions):
    """Derivative vs its own R18-DEV parent, same candidate: (parent -> derivative) counts."""
    by = {c["sha256"]: c for c in cases}
    out = {}
    for cid, dec in decisions.items():
        t = defaultdict(Counter)
        for c in cases:
            if c["is_derivative"]:
                v = M_OF.get(c["domain"], c["domain"])
                t[f"{v}|{c['truth']}"][f"{dec[c['parent_sha256']][0]}->{dec[c['sha256']][0]}"] += 1
                assert by[c["parent_sha256"]]["cohort"] == R18_DEV
        out[cid] = {k: dict(sorted(v.items())) for k, v in sorted(t.items())}
    return out


# --- gates, ranking, forwarding (plan section 4) ------------------------------------------------------

def _cov(m, side, num, den):
    n, d = (m["decided_real"], m["total_real"]) if side == REAL else (m["decided_ai"],
                                                                         m["total_ai"])
    return n * den >= num * d


def gates(m):
    """m: {view: metrics} for one candidate -> {gate: {pass, status, detail}}."""
    r18, rr, ext = m[R18_DEV], m[HN_PRIMARY_ROLLUP], m[EXT]
    g = {}
    g["G_DEV_1"] = ({"pass": False, "status": NOT_EVALUABLE} if r18["decided_real"] == 0 else
                    {"pass": r18["observed_fp"] == 0, "status": "EVALUATED"})
    g["G_DEV_1"]["label"] = EXPL
    cov = {"r18_real_ge_0.85": _cov(r18, REAL, 85, 100), "r18_ai_ge_0.85": _cov(r18, AI, 85, 100),
           "hn_clean_real_ge_0.85": _cov(m[HN_CLEAN], REAL, 85, 100),
           "hn_primary_real_ge_0.65": _cov(rr, REAL, 65, 100),
           "ext_ai_ge_0.80": _cov(ext, AI, 80, 100)}
    g["G_DEV_2"] = {"pass": all(cov.values()), "status": "EVALUATED", "checks": cov}
    req = (HN_PRIMARY_ROLLUP, HN_LOWLIGHT, HN_CRF34, HN_BEAUTY)
    if any(m[v]["decided_real"] == 0 for v in req):
        g["G_DEV_3"] = {"pass": False, "status": NOT_EVALUABLE,
                        "not_evaluable": [v for v in req if m[v]["decided_real"] == 0]}
    else:
        chk = {"zero_fp_lowlight": m[HN_LOWLIGHT]["observed_fp"] == 0,
               "zero_fp_crf34": m[HN_CRF34]["observed_fp"] == 0,
               "zero_fp_beauty": m[HN_BEAUTY]["observed_fp"] == 0,
               "rollup_fp_le_4": rr["observed_fp"] <= 4,
               "rollup_fpr_le_0.020": rr["observed_fp"] * 1000 <= 20 * rr["decided_real"]}
        g["G_DEV_3"] = {"pass": all(chk.values()), "status": "EVALUATED", "checks": chk}
    g4, ne = {}, []
    for v in ("M1", "M2", "M3"):
        x = m[v]
        if x["decided_real"] == 0:
            ne.append(v)
            g4[v] = False
            continue
        g4[v] = (x["observed_fp"] <= 1 and x["observed_fp"] * 59 <= x["decided_real"]
                 and x["observed_tp"] * 10 >= 3 * x["total_ai"])
    g["G_DEV_4"] = {"pass": all(g4.values()), "status": NOT_EVALUABLE if ne else "EVALUATED",
                    "checks": g4, **({"not_evaluable": ne} if ne else {})}
    chk5 = {"r18_tp_ge_18": r18["observed_tp"] >= 18, "ext_tp_ge_3": ext["observed_tp"] >= 3}
    g["G_DEV_5"] = {"pass": all(chk5.values()), "status": "EVALUATED", "checks": chk5}
    return g


def rank_key(cid, m):
    mm = m[cid]
    fpr = mm[HN_PRIMARY_ROLLUP]["conditional_fpr_on_decided_real"]
    fmt = sum(mm[v]["unconditional_end_to_end_ai_recall"] for v in ("M1", "M2", "M3")) / 3
    return (round(fpr, 6) if fpr is not None else math.inf,
            -mm[R18_DEV]["unconditional_end_to_end_ai_recall"],
            -mm[EXT]["unconditional_end_to_end_ai_recall"], -fmt,
            -mm[HN_PRIMARY_ROLLUP]["real_decision_coverage"],
            FAMILY_ORDER.index(CAND_BY_ID[cid]["family"]), int(cid.split("_")[2]))


def select(gate_results, m):
    """Ranking trace and up to 3 family-diverse forwarded challengers (fail-closed)."""
    qualified = [cid for cid in CAND_BY_ID if all(g["pass"] for g in gate_results[cid].values())]
    ranked = sorted(qualified, key=lambda cid: rank_key(cid, m))
    chosen, families = [], set()
    for cid in ranked:
        if len(chosen) < MAX_FORWARDED and CAND_BY_ID[cid]["family"] not in families:
            chosen.append(cid)
            families.add(CAND_BY_ID[cid]["family"])
    for cid in ranked:
        if len(chosen) < MAX_FORWARDED and cid not in chosen:
            chosen.append(cid)
    chosen.sort(key=ranked.index)
    return {"qualified": qualified, "ranking": [{"rank": i + 1, "id": cid,
                                                 "key": [None if k == math.inf else k
                                                         for k in rank_key(cid, m)]}
                                                for i, cid in enumerate(ranked)],
            "forwarded_challengers": chosen,
            "verdict": "FORWARDED" if chosen else "NO_VIABLE_CHALLENGER"}


# --- quality measurement (model-free container) ------------------------------------------------------

def measurement_list(cases):
    return sorted(({"sha256": c["sha256"], "path": c["canonical_path"]} for c in cases),
                  key=lambda x: x["sha256"])


def frame_sharpness(rgb):
    import cv2
    rgb = np.asarray(rgb, dtype=np.float64)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return float(cv2.Laplacian(luma, cv2.CV_64F, ksize=1).var())


def worker_quality(chunk, of):
    """In-container: sha256 check, uniform-8 frames, 224x224 sharpness, ffprobe bpp."""
    import tempfile
    from PIL import Image
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Resize
    crop = Compose([Resize(224, interpolation=InterpolationMode.BICUBIC), CenterCrop((224, 224))])
    corpus = Path(os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS))
    clips = measurement_list(load_cases())[chunk::of]

    def one(c):
        p = corpus / c["path"]
        if t2.sha256_file(p) != c["sha256"]:
            return c["sha256"], {"error": "sha256 mismatch"}
        with tempfile.TemporaryDirectory() as wd:
            try:
                frames, meta = t2.extract_uniform_frames(p, wd)
                sharp = [frame_sharpness(crop(Image.open(png).convert("RGB")))
                         for png, _, _ in frames]
            except Exception as e:  # recorded; the clip then fails every quality gate
                return c["sha256"], {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        pr = t4v.probe_summary(p)
        w, h, fps, br = pr["width"], pr["height"], pr["fps"], pr["bitrate_bps"]
        bpp = br / (w * h * fps) if br and w and h and fps else None
        return c["sha256"], {"sharpness_lap_var": float(np.median(sharp)),
                             "frame_sharpness": sharp, "frames": len(sharp),
                             "mode": meta["mode"], "bitrate_bps": br, "width": w, "height": h,
                             "fps": fps, "bpp": bpp, "error": None}
    with ThreadPoolExecutor(4) as ex:
        out = dict(ex.map(one, clips))
    t4v.emit({"isolation": mp.check_mac_network_isolation(),
              "ffmpeg": mp._run(["ffmpeg", "-version"]).stdout.splitlines()[0],
              "chunk": chunk, "of": of, "quality": out})


def quality_command(chunk, of, name):
    cmd = mp.isolated_prefix(name, corpus=CORPUS, cache=t3c.PROFILE) + [
        "-m", MODULE, "_quality-worker", "--chunk", str(chunk), "--of", str(of)]
    mp.assert_mac_isolated_command(cmd)
    if any("sealed-media" in a for a in cmd):
        raise Refusal("the sealed VAL/TEST media directory may never be mounted")
    return cmd


def measure_quality(work=WORK, launch_fn=mp.run_container, image_check=mp.image_id_of):
    verify_spec()
    verify_upstream()
    check_disk()
    if image_check(t3c.MAC_IMAGE) != t3c.MAC_IMAGE_ID:
        raise Refusal("eval image differs from the sealed r19-mac-cpu-eval-v1 contract")
    cases = load_cases()
    Path(work).mkdir(parents=True, exist_ok=True)
    merged, runs = {}, []
    for k in range(QUALITY_CHUNKS):
        part = Path(work) / f"quality_chunk_{k}.json"
        if not part.exists():
            name = f"r19t5-quality-{k}"
            got, err, wall = launch_fn(quality_command(k, QUALITY_CHUNKS, name), name,
                                       t3c.CONTAINER_TIMEOUT_S)
            if got is None:
                raise Refusal(f"{name}: {err}")
            got["wall_s"] = wall
            part.write_text(t1.dumps(got))
        got = json.loads(part.read_text())
        runs.append({k2: got[k2] for k2 in ("chunk", "of", "ffmpeg", "isolation", "wall_s")})
        merged.update(got["quality"])
    if set(merged) != {c["sha256"] for c in cases}:
        raise Refusal("quality measurements do not cover exactly the DEV cases")
    out = {"image": t3c.MAC_IMAGE, "image_id": t3c.MAC_IMAGE_ID, "runs": runs,
           "quality": dict(sorted(merged.items()))}
    (Path(work) / "quality.json").write_text(t1.dumps(out))
    return out


def load_quality(work=WORK):
    p = Path(work) / "quality.json"
    if not p.exists():
        raise Refusal("quality measurements missing: run measure-quality first")
    return json.loads(p.read_text())


# --- sealing (original first, then the redacted publication copy) ------------------------------------

def load_sealed(name, seals=SEALS):
    raw = (Path(seals) / name).read_bytes()
    if t1.sha256_bytes(raw) != t3c.read_sums(seals).get(name):
        raise Refusal(f"sealed original {name} differs from its SHA256SUMS entry")
    payload = json.loads(raw)
    if t2.canonical_sha256(payload, key=SEAL_KEY[name]) != payload[SEAL_KEY[name]]:
        raise Refusal(f"sealed original {name}: {SEAL_KEY[name]} does not verify")
    return raw, payload


def publish(name, payload, seals=SEALS, out=None, home=None, repo=None):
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


# --- evaluate -----------------------------------------------------------------------------------------

def evaluate(work=WORK, seals=SEALS, out_dir=None):
    spec_sha = verify_spec()  # Fix 5: nothing is computed before the sealed spec verifies
    upstream = verify_upstream()
    free = check_disk()
    re_mod = load_engine()
    check_engine(re_mod)
    cases = load_cases()
    view_map = views(cases)
    qrun = load_quality(work)
    quality = qrun["quality"]
    floors = quality_floors(cases, quality)
    params, spec_tau, hinge = derive_thresholds(cases, quality, floors)
    for c in cases:  # POOL_MEAN is the persisted score
        if c["clip"]["status"] == SUCCESS and pool(POOL_MEAN, c["clip"]["units"]) != \
                c["clip"]["score"]:
            raise Refusal(f"{c['sha256'][:12]}: POOL_MEAN differs from the persisted score")
    decisions = decide_all(cases, params, quality, floors, re_mod)
    check_reference_parity(cases, decisions)
    metrics = all_metrics(view_map, decisions)
    gate_results = {cid: gates(metrics[cid]) for cid in CAND_BY_ID}
    selection = select(gate_results, metrics)
    plan_check = {
        "C_R19_01_CLIPDET_MEAN_R18_0FP": params["C_R19_01_CLIPDET_MEAN_R18_0FP"]["tau_clip"],
        "C_R19_02_CLIPDET_MEAN_ALL_HN_0FP": params["C_R19_02_CLIPDET_MEAN_ALL_HN_0FP"]["tau_clip"],
        "B7": spec_tau["B7"], "LIP": spec_tau["LIP"]}
    plan_check = {k: {"derived": v, "plan_stated": PLAN_STATED_TAU[k],
                      "matches": v == PLAN_STATED_TAU[k]} for k, v in plan_check.items()}
    q_census = {v: {"QG_BLUR_P05_fail": sum(not quality_pass(QG_BLUR, quality.get(c["sha256"]),
                                                             floors) for c in rows),
                    "QG_BLUR_BPP_JOINT_fail": sum(not quality_pass(
                        QG_JOINT, quality.get(c["sha256"]), floors) for c in rows),
                    "total": len(rows)} for v, rows in sorted(view_map.items())}
    registry = {
        "schema": SCHEMA_REGISTRY, "task_id": TASK_ID, "authority": AUTHORITY, "label": EXPL,
        "spec_sha256": spec_sha, "spec_sealed_before_evaluation": True,
        "upstream_verified": upstream, "free_gib_at_start": free,
        "zero_new_detector_inference": True, "dev_only": True,
        "quality_measurement": {"image": qrun["image"], "image_id": qrun["image_id"],
                                "runs": qrun["runs"], "model_free": True},
        "quality_floors": floors, "quality_gate_fail_census": q_census,
        "plan_stated_threshold_check": plan_check,
        "candidates": [{**c, "rule": CANDIDATE_RULES[c["id"]], "parameters": params[c["id"]],
                        "gates": gate_results[c["id"]],
                        "passes_all_dev_gates": all(g["pass"] for g in
                                                    gate_results[c["id"]].values()),
                        "ELIGIBLE_FOR_R19_T6_VAL_GATE": c["id"] in
                            selection["forwarded_challengers"]} for c in CANDIDATES],
        "references": {r: {"engine": f"{RISK_ENGINE}::evaluate_v5", "ruleset": "r9-v5.0.0",
                           "r18_dev_rule_census": REF_EXPECTED[r], "parity_verified": True}
                       for r in REFERENCES},
        "selection": selection, "max_forwarded_challengers": MAX_FORWARDED,
        "no_automatic_authorization": spec_body()["no_automatic_authorization"]}
    registry["registry_sha256"] = t2.canonical_sha256(registry, key="registry_sha256")
    per_case = [{"sha256": c["sha256"], "view": M_OF.get(c["domain"], c["domain"]),
                 "cohort": c["cohort"], "truth": c["truth"],
                 "lineage_root_sha256": c["lineage_root_sha256"],
                 "source_cluster_id": c["source_cluster_id"],
                 "partition_unit_id": c["partition_unit_id"],
                 "quality": {k: quality[c["sha256"]].get(k) for k in
                             ("sharpness_lap_var", "bpp", "error")},
                 "b7_status": c["b7"]["status"], "lip_status": c["lip"]["status"],
                 "outcomes": {cid: list(decisions[cid][c["sha256"]]) for cid in decisions}}
                for c in sorted(cases, key=lambda x: (x["cohort"], x["domain"], x["sha256"]))]
    metrics_payload = {
        "schema": SCHEMA_METRICS, "task_id": TASK_ID, "authority": AUTHORITY, "label": EXPL,
        "spec_sha256": spec_sha, "registry_sha256": registry["registry_sha256"],
        "bootstrap": {"replicates": N_BOOTSTRAP, "seed": SEED, "ci_level": CI_LEVEL},
        "view_sizes": {v: dict(zip(("ai", "real"), n)) for v, n in EXPECTED_SIZES.items()},
        "metrics": metrics, "r18_dev_subgroups": subgroups(cases, decisions),
        "r18_dev_paired_deltas": paired_deltas(cases, decisions),
        "derivative_vs_parent_transitions": lineage_transitions(cases, decisions),
        "case_outcomes": per_case}
    metrics_payload["metrics_sha256"] = t2.canonical_sha256(metrics_payload, key="metrics_sha256")
    checks = {}
    for name, payload in ((REGISTRY_NAME, registry), (METRICS_NAME, metrics_payload)):
        out = Path(out_dir) / name if out_dir else None
        checks[name] = publish(name, payload, seals, out)
    return registry, metrics_payload, checks


# --- CLI ----------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog=MODULE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze-spec")
    sub.add_parser("measure-quality")
    sub.add_parser("evaluate")
    w = sub.add_parser("_quality-worker")
    w.add_argument("--chunk", type=int, required=True)
    w.add_argument("--of", type=int, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "freeze-spec":
        verify_upstream()
        print(json.dumps({"spec_sha256": freeze_spec()}))
    elif a.cmd == "measure-quality":
        q = measure_quality()
        print(json.dumps({"measured": len(q["quality"]),
                          "errors": sum(1 for v in q["quality"].values() if v["error"])}))
    elif a.cmd == "evaluate":
        reg, _, checks = evaluate()
        print(json.dumps({"registry_sha256": reg["registry_sha256"],
                          "selection": reg["selection"], "publication_checks": checks},
                         indent=1, default=str))
    else:
        worker_quality(a.chunk, a.of)


if __name__ == "__main__":
    main()

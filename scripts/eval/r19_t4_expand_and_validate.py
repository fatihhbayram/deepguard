"""R19-T4: hard-negative REAL expansion and format-confound validation (DEV only).

    python3 -m scripts.eval.r19_t4_expand_and_validate freeze-methodology  # Fix 4/6 seal, first
    python3 -m scripts.eval.r19_t4_expand_and_validate verify-preflight    # seals, ai-shared, schema
    python3 -m scripts.eval.r19_t4_expand_and_validate diagnose-fp         # top-10 DEV REAL, read only
    python3 -m scripts.eval.r19_t4_expand_and_validate build-dataset --stage {sources,derive,fetch,
                                                         sheets,descriptors,freeze}
    python3 -m scripts.eval.r19_t4_expand_and_validate smoke-preflight     # 3-clip bit-identical gate
    python3 -m scripts.eval.r19_t4_expand_and_validate score-dev           # R19 DEV records only
    python3 -m scripts.eval.r19_t4_expand_and_validate analyze             # preregistered metrics
    python3 -m scripts.eval.r19_t4_expand_and_validate report              # docs/ai report

Applies `r19_t4_implementation_plan.md` (Rev 3, Architect Fixes 1-6) and the Architect
external-source ruling of 2026-11-30: only NetherlandsForensicInstitute/synthetic-portrait-videos
@ 53f07ed3 is approved for download (provider-level source grouping); VCD1 TH-OB/TH-BB and the
NZC415 Wan 2.1 collection are not approved; transformed DEV clips get no exemption from the
perceptual cross-split check (unresolved matches are quarantined); the background-blur control is a
labelled diagnostic stand-in, not person segmentation; descriptors are read from the frozen
`frame_hashes` key.

R18 VAL / LOCKED_TEST media are never opened: leakage checks against them use only the frozen
records and the 306 frozen 8-frame dHash descriptors. R19 VAL / TEST records stay SEALED_UNSCORED.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t4_expand_and_validate`
    sys.path.insert(0, str(_SCRIPTS))

from eval import r18_t3_freeze_split as t3  # noqa: E402
from eval import r18_t4_characterize as t4  # noqa: E402
from eval import r19_t1_admit as t1  # noqa: E402
from eval import r19_t2_integrate as t2  # noqa: E402
from eval import r19_t2_mac_pilot as mp  # noqa: E402
from eval import r19_t3_characterize as t3c  # noqa: E402

REPO = t2.REPO
MODULE = "scripts.eval.r19_t4_expand_and_validate"
TASK_ID = "R19-T4"
AUTHORITY = ("r19_t4_implementation_plan.md (Rev 3, Architect PASS WITH FIXES 1-6) + Architect "
             "R19-T4 external-source ruling 2026-11-30")
DATASET = "r19_eval_v1"
SCHEMA_METHODOLOGY = "r19-t4-preregistered-methodology-1"
SCHEMA_SOURCES = "r19-t4-sources-1"
SCHEMA_FREEZE = "r19-t4-dataset-freeze-1"
SCHEMA_SCORES = "r19-t4-dev-validation-scores-1"
SCHEMA_METRICS = "r19-t4-dev-validation-metrics-1"
EVAL_CONTRACT_ID = t3c.EVAL_CONTRACT_ID
D3, CLIPDET, CORVI = t2.D3, t2.CLIPDET, t2.CORVI
SCORED = t3c.SCORED
PRIMARY = CLIPDET  # the plan's reference thresholds are CLIPDET's sealed R19-T3 operating points
SUCCESS = t2.SUCCESS
AI, REAL = t3.VERIFIED_AI, t3.VERIFIED_REAL
DEV, VAL, TEST = "DEV", "VAL", "TEST"
R18_SPLIT_OF = {DEV: t3.DEV, VAL: t3.VAL, TEST: t3.LOCKED_TEST}
SEED = t4.SEED

# --- paths --------------------------------------------------------------------------------------

SPECS, BASELINES = t2.SPECS, t2.BASELINES
METHODOLOGY = SPECS / "r19_t4_preregistered_methodology.json"
SOURCES = SPECS / "r19_t4_sources.json"
FREEZE_NAME = "r19_t4_dataset_freeze.json"
SCORES_NAME = "r19_t4_dev_validation_scores.json"
METRICS_NAME = "r19_t4_dev_validation_metrics.json"
SEAL_KEY = {FREEZE_NAME: "freeze_sha256", SCORES_NAME: "scores_sha256",
            METRICS_NAME: "metrics_sha256"}
PUBLISHED = {FREEZE_NAME: SPECS / FREEZE_NAME, SCORES_NAME: BASELINES / SCORES_NAME,
             METRICS_NAME: BASELINES / METRICS_NAME}
REPORT = REPO / "docs/ai/r19_t4_hard_negative_and_confound_report.md"
CORPUS = t3c.CORPUS
PROFILE = t3c.PROFILE
SEALS = Path.home() / "deepguard-private-archive/r19-t4-original-seals"
WORK = Path.home() / "deepguard-r19-t4-work"
SEALED_MEDIA = Path.home() / "deepguard-r19-t4-sealed-media"  # R19 VAL/TEST media, never mounted
FMT_DIR, HN_DIR, EXT_DIR = "r19_t4_fmt_dev", "r19_t4_hn_dev", "r19_t4_ext_ai_dev"
STAGE_EXT = "ext_ai_staging"
OUT_MOUNT = "/r19t4_out"

# --- sealed inputs (task packet values) ---------------------------------------------------------

ANCHORS_SHA256 = "94684effede12e147d396decef758be7f3581285b64d44577bbb9fcc18dece53"
ADJUDICATIONS_SHA256 = "ab6f0a49830dcdbf0493e70ed75d3edd38fa534fce5d996c9b722ec59768e46f"
R19_T3_SCORES_SEAL = "da4d65ca497bb1b0df41fbc5880068434cdcdb70d2ba11ec75460de17d03d504"
R19_T3_SCORES_PUB = "7f62a18a2756733635496f925eb98e58fd51e87b4cc8e1f3c91646070a9fe241"
R19_T3_METRICS_SEAL = "44f2213e7a90292869345a689d2c767b93a500d2e0664e4d87fd6c327b3df857"
R19_T3_METRICS_PUB = "9731ae6139b0cdfde69d9101e8e7ff3dcf547fd7d79d62892e66a666a5be7937"
R19_T3_SCORES = BASELINES / "r19_t3_dev_detector_scores.json"
R19_T3_METRICS = BASELINES / "r19_t3_dev_characterization_metrics.json"
ADJUDICATIONS = SPECS / "r18_t3_perceptual_adjudications.json"
ANCHORS = SPECS / "r18_t2_verified_anchors.json"
FREEZE_R18 = t2.FREEZE

# --- budgets and gates --------------------------------------------------------------------------

MEDIA_BUDGET_BYTES = 5 * 2 ** 30
DISK_STOP_GIB, DISK_START_GIB = 160.0, 165.0
DHASH_BITS = t3.CANDIDATE_THRESHOLD  # <= 10 bits
T_ZERO_FP, T_FPR5 = 0.7775131724774839, -0.3615196235477924  # sealed R19-T3 CLIPDET points
D3_T_ZERO_FP, D3_T_FPR5 = -0.407875508069992, -0.6058886051177977  # sealed R19-T3 D3 points
REFERENCE_THRESHOLDS = {CLIPDET: {"t3_0fp": T_ZERO_FP, "t3_le5pct_fpr": T_FPR5},
                        D3: {"t3_0fp": D3_T_ZERO_FP, "t3_le5pct_fpr": D3_T_FPR5}}
DEV_AI, DEV_REAL = 72, 83
CHUNK = 19
FAILED_SHARE = 0.05
TOP10 = ("c185dca29a5b", "3ae8c04c0b7e", "83b295486c11", "afc56c567906", "74bac1d8aef2",
         "eca098368c0c", "025161ab0603", "97ce00f120dc", "04b8f7cf29f9", "5763e32c08f7")

EXPL = "EXPLORATORY_HEURISTIC_NOT_VALIDATED_SAFETY_CRITERION"
NOT_AUTHORIZED = ("No category in any outcome dimension automatically authorizes production "
                  "promotion, threshold selection, R19-T5 execution or any production change. "
                  "Advancing to R19-T5 requires an explicit post-T4 Architect review and ruling.")
CONFOUND_CAVEAT = ("Post-hoc H.264, frame-rate, duration, and resolution matching tests "
                   "sensitivity to delivery-format disparities; it does NOT eliminate upstream "
                   "camera sensor, ISP, scene composition, or first-generation publisher-encoding "
                   "confounds.")
STANDIN_LABEL = ("DIAGNOSTIC STAND-IN: fixed centre-ellipse sharp region over a Gaussian-blurred "
                 "frame. It is NOT person segmentation and NOT genuine background-blur "
                 "conferencing footage (Architect ruling 2026-11-30, item 5).")

# --- Fix 1 taxonomy -----------------------------------------------------------------------------

CAMERA, SYNTHETIC, SCREEN = "CAMERA_CAPTURED", "SYNTHETIC_GENERATED", "SCREEN_CAPTURED_CAMERA"
MIXED, UNKNOWN = "MIXED_COMPOSITE", "UNKNOWN"
CAPTURE_ORIGINS = (CAMERA, SYNTHETIC, SCREEN, MIXED, UNKNOWN)
NONE_STD, CODEC, SIGNAL = ("NONE_OR_STANDARD_DELIVERY", "CODEC_TRANSCODE_OR_RESCALE",
                           "SIGNAL_DEGRADATION_TRANSFORM")
BG_SEG, BEAUTY, VFX, INTERP = ("BACKGROUND_SEGMENTATION_COMPOSITE", "BEAUTY_OR_SKIN_FILTER",
                               "VFX_OR_CGI_COMPOSITE", "FRAME_INTERPOLATION_SYNTHESIS")
POST_CLASSES = (NONE_STD, CODEC, SIGNAL, BG_SEG, BEAUTY, VFX, INTERP)
PRIMARY_BIN, STRESS, EXCLUDED = ("ELIGIBLE_PRIMARY_BINARY", "ELIGIBLE_STRESS_TRACK_ONLY",
                                 "EXCLUDED_AMBIGUOUS_HYBRID")
ELIGIBILITIES = (PRIMARY_BIN, STRESS, EXCLUDED)


class Refusal(t3c.Refusal):
    """A stop condition: nothing further runs."""


def eligibility(capture_origin, post_class):
    """Fix 1: pre-admission binary-evaluation eligibility from origin and post-processing."""
    if capture_origin not in CAPTURE_ORIGINS or post_class not in POST_CLASSES:
        raise Refusal(f"unknown capture_origin / post_processing_class {capture_origin!r} "
                      f"{post_class!r}")
    if capture_origin in (MIXED, UNKNOWN) or post_class in (VFX, INTERP):
        return EXCLUDED
    if capture_origin == SCREEN or post_class in (BG_SEG, BEAUTY):
        return STRESS
    if capture_origin == SYNTHETIC:
        return PRIMARY_BIN
    return PRIMARY_BIN  # CAMERA_CAPTURED with NONE / CODEC / SIGNAL


def primary_binary(records):
    """Only ELIGIBLE_PRIMARY_BINARY records enter AUROC / AUPRC / primary FPR denominators."""
    return [r for r in records if r["binary_eval_eligibility"] == PRIMARY_BIN]


# --- transform profiles (Fix 2, Pillar 2-3) -------------------------------------------------------

PAD = "pad=ceil(iw/2)*2:ceil(ih/2)*2"


def short_side(n):
    return f"scale='if(lte(iw,ih),{n},-2)':'if(lte(iw,ih),-2,{n})':flags=bicubic"


ENCODE = ["-an", "-sn", "-dn", "-map_metadata", "-1", "-c:v", "libx264", "-preset", "medium",
          "-pix_fmt", "yuv420p", "-threads", "2", "-bitexact", "-movflags", "+faststart"]
BG_STANDIN = (f"[0:v]{PAD},split[a][b];[b]gblur=sigma=12[bl];[a]format=yuva444p,"
              "geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':"
              "a='if(lte(pow((X-W/2)/(0.30*W),2)+pow((Y-0.45*H)/(0.45*H),2),1),255,0)'[fg];"
              "[bl][fg]overlay=format=auto,format=yuv420p[v]")
PROFILES = {
    "FMT_SYM_5S_24FPS_NATIVE_CRF18": {
        "family": "FMT", "cohort": "M1", "parents": "DEV_ALL", "trim_s": 5.0,
        "vf": f"fps=24,{PAD}", "rate": ["-crf", "18"], "post": CODEC,
        "describe": "0-5 s, 24 fps, native resolution (even pad), H.264 CRF 18"},
    "FMT_SYM_5S_24FPS_540P_CRF23": {
        "family": "FMT", "cohort": "M2", "parents": "DEV_ALL", "trim_s": 5.0,
        "vf": f"fps=24,{short_side(540)}", "rate": ["-crf", "23"], "post": CODEC,
        "describe": "0-5 s, 24 fps, short side 540 (bicubic), H.264 CRF 23"},
    "FMT_SYM_5S_30FPS_720P_CRF23": {
        "family": "FMT", "cohort": "M3", "parents": "DEV_ALL", "trim_s": 5.0,
        "vf": f"fps=30,{short_side(720)}", "rate": ["-crf", "23"], "post": CODEC,
        "describe": "0-5 s, 30 fps, short side 720 (bicubic), H.264 CRF 23"},
    "HN_SOCIAL_RECOMPRESS_CRF34": {
        "family": "HN", "parents": "DEV_REAL", "trim_s": None, "vf": short_side(720),
        "rate": ["-crf", "34"], "post": CODEC,
        "describe": "full duration, native fps, short side 720, H.264 CRF 34"},
    "HN_LOW_BITRATE_400K": {
        "family": "HN", "parents": "DEV_REAL", "trim_s": None, "vf": PAD,
        "rate": ["-b:v", "400k", "-maxrate", "400k", "-bufsize", "800k"], "post": CODEC,
        "describe": "full duration, native resolution, H.264 single pass 400 kbit/s cap"},
    "HN_MOTION_DEFOCUS_BLUR": {
        "family": "HN", "parents": "DEV_REAL", "trim_s": None, "vf": f"gblur=sigma=2.5,{PAD}",
        "rate": ["-crf", "23"], "post": SIGNAL,
        "describe": "full duration, Gaussian blur sigma 2.5, H.264 CRF 23"},
    "HN_LOWLIGHT_SENSOR_NOISE": {
        "family": "HN", "parents": "DEV_REAL", "trim_s": None,
        "vf": f"eq=brightness=-0.15:contrast=0.85,noise=alls=12:allf=t+u:all_seed={SEED},{PAD}",
        "rate": ["-crf", "23"], "post": SIGNAL,
        "describe": "full duration, darken (brightness -0.15, contrast 0.85) + seeded temporal "
                    "uniform noise (alls 12), H.264 CRF 23"},
    "HN_BEAUTY_BILATERAL_FILTER": {
        "family": "HN", "parents": "DEV_REAL_FACE", "trim_s": None,
        "vf": f"bilateral=sigmaS=10:sigmaR=0.1:planes=7,{PAD}", "rate": ["-crf", "23"],
        "post": BEAUTY,
        "describe": "full duration, full-frame bilateral smoothing (sigmaS 10, sigmaR 0.1, all "
                    "planes; not face-localised), H.264 CRF 23"},
    "HN_DIAGNOSTIC_STANDIN_CENTER_ELLIPSE_BG_BLUR": {
        "family": "HN", "parents": "DEV_REAL_FACE", "trim_s": None, "filter_complex": BG_STANDIN,
        "rate": ["-crf", "23"], "post": BG_SEG, "diagnostic_stand_in": True,
        "describe": "full duration, sharp centre ellipse (0.30 W x 0.45 H radii, centre at "
                    "0.45 H) over Gaussian blur sigma 12, H.264 CRF 23. " + STANDIN_LABEL},
}
FMT_PROFILES = tuple(p for p, s in PROFILES.items() if s["family"] == "FMT")
HN_PROFILES = tuple(p for p, s in PROFILES.items() if s["family"] == "HN")
COHORTS = ("M0",) + tuple(PROFILES[p]["cohort"] for p in FMT_PROFILES)


def ffmpeg_args(profile_id, src, dst):
    p = PROFILES[profile_id]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(src)]
    if p["trim_s"]:
        cmd += ["-t", f"{p['trim_s']}"]
    if "filter_complex" in p:
        cmd += ["-filter_complex", p["filter_complex"], "-map", "[v]"]
    else:
        cmd += ["-map", "0:v:0", "-vf", p["vf"]]
    return cmd + ENCODE + p["rate"] + [str(dst)]


def post_ops(profile_id):
    p = PROFILES[profile_id]
    return {"profile_id": profile_id, "description": p["describe"],
            "ffmpeg": ffmpeg_args(profile_id, "<parent>", "<derivative>")}


# --- NFI (the one approved external source) ------------------------------------------------------

NFI_REPO = "NetherlandsForensicInstitute/synthetic-portrait-videos"
NFI_REV = "53f07ed31127fa21c2bd7db4e043dd1770f9a921"
NFI_PROVIDERS = {"KlingAI_SYN": "Kling", "Luma_SYN": "Luma", "Pika_SYN": "Pika",
                 "PixVerse_SYN": "PixVerse", "Runway_SYN": "Runway", "Sora_SYN": "Sora"}
NFI_COLLECTION = "NetherlandsForensicInstitute/synthetic-portrait-videos"
NFI_LICENSE = "CC-BY-SA-4.0"
NFI_CITATION = ("van Lierop, de Wit, Pronk, Geradts. 'Do deepfakes have a heartbeat? Detecting "
                "deepfake videos using remote photoplethysmography.' Forensic Science "
                "International: Reports 14 (2026) 100509. doi:10.1016/j.fsir.2026.100509")
NFI_MAX_CLIPS = 127
SPLIT_GROUPS = {DEV: 3, VAL: 1, TEST: 2}  # 50 / 20 / 30 of the 6 provider groups


def nfi_group(provider_dir):
    return f"nfi_t2v_provider_{NFI_PROVIDERS[provider_dir].lower()}"


def assign_group_splits(groups, seed=SEED):
    """Deterministic provider-group split: order by sha256(f'{seed}:{group}'), then 3/1/2."""
    order = sorted(groups, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    if len(order) != sum(SPLIT_GROUPS.values()):
        raise Refusal(f"expected {sum(SPLIT_GROUPS.values())} provider groups, got {len(order)}")
    out, i = {}, 0
    for split in (DEV, VAL, TEST):
        for g in order[i:i + SPLIT_GROUPS[split]]:
            out[g] = split
        i += SPLIT_GROUPS[split]
    return out


NOT_ADMITTED_SOURCES = [
    {"item_id": "candidate:microsoft-vcd1-th-ob-th-bb", "class": "NOT_APPROVED",
     "source_uri": "https://vcdpublic.blob.core.windows.net/vcd1/mp4/{th-ob,th-bb}/",
     "publisher_or_owner": "Microsoft (VCD dataset)", "license_or_usage_basis":
         "CDLA-Permissive-2.0 (github.com/microsoft/VCD @ e4c6598cb349 LICENSE-DATA)",
     "download_method": "not_downloaded",
     "reason": "Architect ruling 2026-11-30 item 1: subject independence across R18 partitions "
               "is unresolved (VCD1 file IDs are per clip, not per person); Content-MD5 on only "
               "51/80 blobs"},
    {"item_id": "candidate:hf-nzc415-wan2.1-t2v-14b-2k", "class": "NOT_APPROVED",
     "source_uri": "https://huggingface.co/datasets/NZC415/wan2.1_t2v_14b_2k@c7401796d384",
     "publisher_or_owner": "individual uploader (self-asserted generation records)",
     "license_or_usage_basis": "Apache-2.0 (declared)", "download_method": "not_downloaded",
     "reason": "Architect ruling 2026-11-30 item 3"},
    {"item_id": "archive:r15-t2-owner-iphone-img2679-2684", "class": "CANDIDATE_ONLY",
     "download_method": "not_extracted",
     "reason": "digests only in an off-repo SHA256SUMS; outside the R18-T1/T2 trust-anchor "
               "allowlist; a new provenance ruling would be required"},
    {"item_id": "archive:r18-t2-ytugc-ambiguous-88", "class": "NOT_READMITTED",
     "download_method": "not_extracted",
     "reason": "R18-T2 AMBIGUOUS (scene cuts, screencasts, overlays); re-admission would relax "
               "the frozen R18-T2 screens"},
    {"item_id": "archive:r16-owner-pilot-derivatives-and-edits", "class": "NOT_READMITTED",
     "download_method": "not_extracted",
     "reason": "R18-T1: LABEL_PRESENT_BUT_GT_INSUFFICIENT / AMBIGUOUS (MANIPULATED_OTHER)"},
    {"item_id": "metadata-audit:other-hf-generator-repos-and-scraper-sets",
     "class": "CANDIDATE_ONLY", "download_method": "not_downloaded",
     "reason": "mochi/Allegro (1-2 promo files), LTX (licence 'other'), datapointai (3 previews), "
               "KlingTeam benchmark sets (real or UE-rendered CGI), scraper re-uploads (licence "
               "declared by the collector) - see docs/ai/r19_t4_external_source_shortlist.md"},
]

# --- preregistered methodology (Fix 4 / Fix 6) ------------------------------------------------------


def _b(name, value, meaning):
    return {"name": name, "value": value, "boundary_nature": EXPL, "meaning": meaning}


DIMENSIONS = {
    "FORMAT_CONFOUND_OUTCOME": {
        "evaluated_on": f"{PRIMARY} (primary); cohorts M0..M3",
        "boundaries": [
            _b("min_usable_ai_per_cohort", DEV_AI, "every cohort must keep all 72 DEV AI parents"),
            _b("min_usable_real_per_cohort", DEV_REAL,
               "every cohort must keep all 83 DEV REAL parents"),
            _b("relative_low_fpr_recall_drop", 0.5, "TPR_Mk(<=1% FPR) < 0.5 x TPR_M0"),
            _b("median_shift_share_of_m0_gap", 0.25,
               "max |median paired delta| >= 0.25 x (median AI - median REAL) at M0"),
            _b("auroc_ci_lower_chance", 0.5, "95% cluster-bootstrap AUROC CI lower bound")],
        "rules": [
            {"order": 1, "category": "INSUFFICIENT_EVIDENCE",
             "condition": "any cohort M0..M3 has < 72 usable AI or < 83 usable REAL, OR the M0 "
                          "median gap <= 0, OR any cohort's AUROC bootstrap has "
                          "valid_replicate_count == 0"},
            {"order": 2, "category": "DOMINATED_BY_FORMAT_CONFOUND",
             "condition": "rule 1 false AND some Mk (k=1..3) has AUROC CI lower <= 0.5 OR "
                          "TPR at cohort-own <=1% FPR == 0.0"},
            {"order": 3, "category": "PARTIALLY_FORMAT_SENSITIVE",
             "condition": "rules 1-2 false AND some Mk has TPR(<=1%) < 0.5 x TPR_M0(<=1%) OR "
                          "max(|median dAI_k|, |median dREAL_k|) >= 0.25 x M0 median gap"},
            {"order": 4, "category": "FORMAT_ROBUST_SEPARATION", "condition": "else"}]},
    "NON_RAPIDATA_AI_OUTCOME": {
        "evaluated_on": f"{PRIMARY}; R19-EXT-AI-DEV vs the 83 R18-DEV REAL (sealed R19-T3 scores)",
        "boundaries": [_b("N_ext_min", 15, "usable non-Rapidata DEV clips"),
                       _b("K_ext_min", 5, "independent non-Rapidata DEV source groups"),
                       _b("auroc_ci_lower_chance", 0.5, "95% cluster-bootstrap AUROC CI lower")],
        "rules": [
            {"order": 1, "category": "INSUFFICIENT_EVIDENCE",
             "condition": "N_ext < 15 OR K_ext < 5 OR the AUROC bootstrap is undefined"},
            {"order": 2, "category": "FAILS_ON_NON_RAPIDATA_AI",
             "condition": "rule 1 false AND AUROC CI lower <= 0.5"},
            {"order": 3, "category": "SEPARATES_BUT_SHIFTED_OPERATING_POINT",
             "condition": "rules 1-2 false AND recall at 0.777513 == 0.0"},
            {"order": 4, "category": "GENERALIZES_TO_NON_RAPIDATA_AI", "condition": "else"}]},
    "HARD_NEGATIVE_REAL_OUTCOME": {
        "evaluated_on": f"{PRIMARY}; per hard-negative domain; rolled up separately for "
                        "ELIGIBLE_PRIMARY_BINARY and ELIGIBLE_STRESS_TRACK_ONLY domains "
                        "(diagnostic stand-in domains are reported but excluded from rollups)",
        "boundaries": [_b("flag_rate_at_t3_0fp", 0.20, "share of domain clips >= 0.777513"),
                       _b("median_score_zero", 0.0, "domain median LLR")],
        "rules": [
            {"order": 1, "category": "INSUFFICIENT_EVIDENCE", "condition": "N_d == 0"},
            {"order": 2, "category": "SYSTEMATIC_FALSE_POSITIVE_DOMAIN",
             "condition": "rule 1 false AND (median >= 0.0 OR flag rate at 0.777513 >= 20%)"},
            {"order": 3, "category": "TAIL_BREACH_ABOVE_T3_MAX_REAL",
             "condition": "rules 1-2 false AND max > 0.777513"},
            {"order": 4, "category": "BOUNDED_BELOW_T3_MAX_REAL", "condition": "else"}],
        "rollup_precedence": ["SYSTEMATIC_FALSE_POSITIVE_DOMAIN", "TAIL_BREACH_ABOVE_T3_MAX_REAL",
                              "INSUFFICIENT_EVIDENCE", "BOUNDED_BELOW_T3_MAX_REAL"],
        "rollup_empty_group": "INSUFFICIENT_EVIDENCE"},
    "R19_T5_EVIDENCE_SUFFICIENCY": {
        "evaluated_on": "synthesis of dimensions 1-3; descriptive, for Architect review only",
        "boundaries": [],
        "rules": [
            {"order": 1, "category": "INSUFFICIENT_EVIDENCE",
             "condition": "leakage audit status != CLEAN OR dimension 1 == INSUFFICIENT_EVIDENCE "
                          "OR every ELIGIBLE_PRIMARY_BINARY hard-negative domain is "
                          "INSUFFICIENT_EVIDENCE"},
            {"order": 2, "category": "CONFOUNDED_OR_NON_GENERALIZING_EVIDENCE",
             "condition": "rule 1 false AND (dimension 1 == DOMINATED_BY_FORMAT_CONFOUND OR "
                          "dimension 2 == FAILS_ON_NON_RAPIDATA_AI)"},
            {"order": 3, "category": "CAVEATED_EVIDENCE_REQUIRES_ARCHITECT_RULING",
             "condition": "rules 1-2 false AND (dimension 1 == PARTIALLY_FORMAT_SENSITIVE OR "
                          "dimension 2 in {INSUFFICIENT_EVIDENCE, "
                          "SEPARATES_BUT_SHIFTED_OPERATING_POINT} OR any ELIGIBLE_PRIMARY_BINARY "
                          "hard-negative domain in {INSUFFICIENT_EVIDENCE, "
                          "SYSTEMATIC_FALSE_POSITIVE_DOMAIN, TAIL_BREACH_ABOVE_T3_MAX_REAL})"},
            {"order": 4, "category": "UNCONFOUNDED_DEV_EVIDENCE_FOR_ARCHITECT_T5_REVIEW",
             "condition": "else"}]},
}


def methodology_body():
    """Everything frozen before any R19-T4 intake, transformation or scoring."""
    return {
        "schema": SCHEMA_METHODOLOGY, "task_id": TASK_ID, "authority": AUTHORITY,
        "dataset_name": DATASET, "eval_contract_id": EVAL_CONTRACT_ID,
        "candidates": {"primary_classification": PRIMARY, "descriptive_secondary": D3,
                       "not_runnable": {CORVI: t3c.CORVI_CODE}},
        "fix1_ground_truth": {
            "r18_labels": "all 306 r18_t3_freeze.json labels preserved; nothing relabelled",
            "capture_origin": list(CAPTURE_ORIGINS), "post_processing_class": list(POST_CLASSES),
            "binary_eval_eligibility": {
                PRIMARY_BIN: "SYNTHETIC_GENERATED, or CAMERA_CAPTURED with NONE_OR_STANDARD_"
                             "DELIVERY / CODEC_TRANSCODE_OR_RESCALE / SIGNAL_DEGRADATION_TRANSFORM",
                STRESS: "SCREEN_CAPTURED_CAMERA, BACKGROUND_SEGMENTATION_COMPOSITE or "
                        "BEAUTY_OR_SKIN_FILTER: separate per-domain stress tables only, never in "
                        "the primary REAL denominator",
                EXCLUDED: "MIXED_COMPOSITE, UNKNOWN, VFX_OR_CGI_COMPOSITE or FRAME_INTERPOLATION_"
                          "SYNTHESIS: excluded from every binary metric"},
            "assigned": "before admission, from capture_origin and post_processing_class only"},
        "fix2_format_confound": {
            "profiles": {p: post_ops(p) for p in PROFILES},
            "cohorts": {"M0": "original DEV AI (72) vs original DEV REAL (83), sealed R19-T3 "
                              "r19-mac-cpu-eval-v1 scores (not re-scored)",
                        **{PROFILES[p]["cohort"]: p for p in FMT_PROFILES}},
            "reporting_blocks": ["(a) paired original vs transformed REAL score deltas",
                                 "(b) paired original vs transformed AI score deltas",
                                 "(c) matched-cohort AUROC, AUPRC, dAUROC vs M0 (paired cluster "
                                 "bootstrap), TPR at cohort-own FPR 0 / 0.01 / 0.05 and at the "
                                 "fixed R19-T3 reference thresholds"],
            "lineage": "every derivative carries parent_sha256 and inherits split DEV, "
                       "source_cluster_id, partition_unit_id and subject_id (known or null)",
            "independence": "one transform_profile_id per cohort or domain calculation (at most "
                            "1 derivative per parent); bootstrap resamples whole parent "
                            "source_cluster_id clusters",
            "caveat": CONFOUND_CAVEAT},
        "hard_negative_domains": {
            "primary_binary": [p for p in HN_PROFILES if PROFILES[p]["post"] in (CODEC, SIGNAL)],
            "stress_track": [p for p in HN_PROFILES if PROFILES[p]["post"] in (BEAUTY, BG_SEG)
                             and not PROFILES[p].get("diagnostic_stand_in")],
            "diagnostic_stand_in": [p for p in HN_PROFILES
                                    if PROFILES[p].get("diagnostic_stand_in")],
            "stand_in_label": STANDIN_LABEL,
            "parents": {"DEV_REAL": "the 83 frozen R18-DEV REAL clips",
                        "DEV_REAL_FACE": "the frozen R18-DEV REAL clips with face_present true"},
            "external_real": "none approved (VCD1 TH-OB/TH-BB not approved; no archive clip "
                             "passes the frozen R18 trust-anchor rules)"},
        "external_ai": {
            "approved_source": f"{NFI_REPO} @ {NFI_REV}", "max_clips": NFI_MAX_CLIPS,
            "license": NFI_LICENSE, "digest": "HF Git-LFS SHA-256 per file at the pinned revision",
            "admission_gates": ["sha256 equals the publisher LFS oid at the pinned revision",
                                "ffprobe INSPECTABLE video stream",
                                "executing-agent visual review PASS: synthetic portrait / "
                                "talking-head subject relevant to the target, no real-camera "
                                "composite evident",
                                "not a byte or <=10-bit perceptual duplicate across splits"],
            "source_grouping": "conservative: one source group per generator provider directory "
                               "(6 groups). No prompt-level provenance exists, so clips are NOT "
                               "treated as independent clusters (Architect ruling item 2).",
            "split_rule": "groups ordered by sha256(f'20261021:{group}'); first 3 DEV, next 1 VAL, "
                          "last 2 TEST",
            "not_approved": [s["item_id"] for s in NOT_ADMITTED_SOURCES]},
        "fix3_fix5_leakage": {
            "r18_inputs": "r18_t3_freeze.json records (sha256, source_cluster_id, "
                          "partition_unit_id, subject_id, split) and r18_t3_perceptual_"
                          "adjudications.json frame_hashes[<sha256>].frames only",
            "media_access": "R18 VAL and LOCKED_TEST media are never extracted, opened, decoded, "
                            "probed, scored or inspected",
            "schema": "'subject_id' key must be present (missing key -> STOP); null is an "
                      "explicitly unknown subject",
            "known_subject": "0 cross-split overlap for normalised non-null subject_id values",
            "all_records": "0 cross-split sha256, source_cluster_id and partition_unit_id overlap; "
                           "8-frame dHash min Hamming distance <= 10 bits checked for every record",
            "null_subject": "never joined on null and never evidence of independence",
            "perceptual_resolution": "any cross-split pair at <= 10 bits involving an R19 record "
                                     "is UNRESOLVED (no media may be opened to adjudicate it) and "
                                     "the R19 record is quarantined before the freeze. Derivatives "
                                     "get no exemption (Architect ruling item 4); the frozen R18-T3 "
                                     "adjudication of the parent is recorded for information only",
            "r19_val_test": "SEALED_UNSCORED; media kept outside the scoring corpus mount"},
        "outcome_dimensions": DIMENSIONS,
        "precedence": "deterministic top-to-bottom, first matching rule wins; rule 4 is the else "
                      "branch, so the categories are mutually exclusive and collectively "
                      "exhaustive",
        "boundary_nature": EXPL,
        "no_automatic_authorization": NOT_AUTHORIZED,
        "statistics": {"seed": SEED, "bootstrap_replicates": t4.N_BOOTSTRAP,
                       "ci_level": t4.CI_LEVEL, "target_fprs": list(t4.TARGET_FPRS),
                       "bootstrap": "class-stratified source-cluster bootstrap "
                                    "(r18_t4_characterize.bootstrap); dAUROC pairs Mk with M0 on "
                                    "the same resampled parents",
                       "reference_thresholds": REFERENCE_THRESHOLDS,
                       "comparator": "score >= threshold",
                       "metric_population": "status == SUCCESS only"},
        "diagnose_fp": {
            "clips": list(TOP10), "frames": "DETERMINISTIC_UNIFORM_8_PNG (r19_t2_integrate."
                                            "extract_uniform_frames) and the 224x224 bicubic "
                                            "Resize + CenterCrop of each",
            "descriptors": ["laplacian_var", "sobel_energy_ratio", "blockiness_8x8",
                            "flat_block_fraction", "dominant_color_fraction",
                            "crop_area_retention", "bitrate_bps", "bits_per_pixel"],
            "llr": "from the sealed R19-T3 unit_scores: peak frame, max - median spike, positive-"
                   "frame count",
            "reference": "percentile of each clip-level median descriptor among the 83 DEV REAL",
            "indicator_rule": "HIGH_<d> at percentile >= 90, LOW_<d> at <= 10; primary = most "
                              "extreme, secondary = next; descriptive only, no re-scoring"},
        "budgets": {"new_media_bytes_max": MEDIA_BUDGET_BYTES, "disk_free_stop_gib": DISK_STOP_GIB,
                    "rss_ceiling_mb": t3c.RSS_CEILING_MB, "failed_share_limit": FAILED_SHARE,
                    "smoke_preflight": "3 sealed clips, D3 and CLIPDET, max_abs_diff == 0.0"},
    }


def build_methodology():
    payload = methodology_body()
    payload["methodology_sha256"] = t2.canonical_sha256(payload, key="methodology_sha256")
    return payload


def freeze_methodology(path=METHODOLOGY):
    payload = build_methodology()
    path = Path(path)
    if path.exists():
        return verify_methodology(path)
    path.write_text(t1.dumps(payload))
    return payload["methodology_sha256"]


def verify_methodology(path=METHODOLOGY):
    """Score and analyze refuse to run unless the sealed methodology is present and unchanged."""
    path = Path(path)
    if not path.exists():
        raise Refusal("preregistered methodology is not sealed; run freeze-methodology first")
    m = json.loads(path.read_text())
    if t2.canonical_sha256(m, key="methodology_sha256") != m.get("methodology_sha256"):
        raise Refusal("methodology_sha256 does not verify: the methodology was modified")
    if m["methodology_sha256"] != build_methodology()["methodology_sha256"]:
        raise Refusal("sealed methodology differs from the preregistered code definition")
    return m["methodology_sha256"]


# --- outcome classification (pure) ----------------------------------------------------------------

def _dim1_insufficient(x):
    return (any(c["usable_ai"] < DEV_AI or c["usable_real"] < DEV_REAL for c in x["cohorts"].values())
            or x["m0_gap"] is None or x["m0_gap"] <= 0
            or any(c["valid_replicates"] == 0 for c in x["cohorts"].values()))


def _dim1_dominated(x):
    return any(c["ci_low"] is not None and c["ci_low"] <= 0.5 or c["tpr_le1"] == 0.0
               for k, c in x["cohorts"].items() if k != "M0")


def _dim1_partial(x):
    m0 = x["cohorts"]["M0"]["tpr_le1"]
    return any(c["tpr_le1"] < 0.5 * m0 or
               max(abs(c["median_delta_ai"]), abs(c["median_delta_real"])) >= 0.25 * x["m0_gap"]
               for k, c in x["cohorts"].items() if k != "M0")


DIM1_RULES = [("INSUFFICIENT_EVIDENCE", _dim1_insufficient),
              ("DOMINATED_BY_FORMAT_CONFOUND", _dim1_dominated),
              ("PARTIALLY_FORMAT_SENSITIVE", _dim1_partial),
              ("FORMAT_ROBUST_SEPARATION", lambda x: True)]


DIM2_RULES = [
    ("INSUFFICIENT_EVIDENCE", lambda x: x["n_ext"] < 15 or x["k_ext"] < 5 or x["ci_low"] is None),
    ("FAILS_ON_NON_RAPIDATA_AI", lambda x: x["ci_low"] <= 0.5),
    ("SEPARATES_BUT_SHIFTED_OPERATING_POINT", lambda x: x["recall_t3_0fp"] == 0.0),
    ("GENERALIZES_TO_NON_RAPIDATA_AI", lambda x: True)]
DIM3_RULES = [
    ("INSUFFICIENT_EVIDENCE", lambda x: x["n"] == 0),
    ("SYSTEMATIC_FALSE_POSITIVE_DOMAIN", lambda x: x["median"] >= 0.0 or x["flag_rate"] >= 0.20),
    ("TAIL_BREACH_ABOVE_T3_MAX_REAL", lambda x: x["max"] > T_ZERO_FP),
    ("BOUNDED_BELOW_T3_MAX_REAL", lambda x: True)]
ROLLUP = DIMENSIONS["HARD_NEGATIVE_REAL_OUTCOME"]["rollup_precedence"]


def first_match(rules, x):
    """Deterministic precedence: rules are tried top to bottom, lazily, and the first match wins
    (later predicates never see inputs an earlier rule already classified); the last is `else`."""
    for cat, pred in rules:
        if pred(x):
            return cat
    raise AssertionError("unreachable: the last rule is the else branch")


def classify_dim1(x):
    return first_match(DIM1_RULES, x)


def classify_dim2(x):
    return first_match(DIM2_RULES, x)


def classify_dim3(x):
    return first_match(DIM3_RULES, x)


def rollup(categories):
    """Worst case by the preregistered precedence; an empty group is INSUFFICIENT_EVIDENCE."""
    if not categories:
        return "INSUFFICIENT_EVIDENCE"
    return min(categories, key=ROLLUP.index)


def classify_dim4(leakage_status, d1, d2, primary_domains):
    p = list(primary_domains)
    if leakage_status != "CLEAN" or d1 == "INSUFFICIENT_EVIDENCE" or \
            all(c == "INSUFFICIENT_EVIDENCE" for c in p):
        return "INSUFFICIENT_EVIDENCE"
    if d1 == "DOMINATED_BY_FORMAT_CONFOUND" or d2 == "FAILS_ON_NON_RAPIDATA_AI":
        return "CONFOUNDED_OR_NON_GENERALIZING_EVIDENCE"
    if d1 == "PARTIALLY_FORMAT_SENSITIVE" or d2 in (
            "INSUFFICIENT_EVIDENCE", "SEPARATES_BUT_SHIFTED_OPERATING_POINT") or any(
            c in ("INSUFFICIENT_EVIDENCE", "SYSTEMATIC_FALSE_POSITIVE_DOMAIN",
                  "TAIL_BREACH_ABOVE_T3_MAX_REAL") for c in p):
        return "CAVEATED_EVIDENCE_REQUIRES_ARCHITECT_RULING"
    return "UNCONFOUNDED_DEV_EVIDENCE_FOR_ARCHITECT_T5_REVIEW"


# --- R18 descriptors and the leakage audit (Fix 3 / Fix 5) ------------------------------------------

R18_REQUIRED = ("sha256", "source_cluster_id", "partition_unit_id", "split")


def load_r18_descriptors(freeze_path=FREEZE_R18, adj_path=ADJUDICATIONS):
    """All 306 frozen R18 descriptors, read from JSON only (no media, no load_partition)."""
    raw_f, raw_a = Path(freeze_path).read_bytes(), Path(adj_path).read_bytes()
    if t1.sha256_bytes(raw_f) != mp.R18_T3_FILE_SHA256 or \
            t1.sha256_bytes(raw_a) != ADJUDICATIONS_SHA256:
        raise Refusal("R18-T3 freeze or perceptual adjudications differ from the sealed files")
    freeze, adj = json.loads(raw_f), json.loads(raw_a)
    if freeze["manifest_sha256"] != mp.R18_T3_MANIFEST_SHA256 or t3.verify_freeze(freeze):
        raise Refusal("R18-T3 freeze manifest does not verify")
    return check_r18_schema(freeze["records"], adj["frame_hashes"]), adj


def valid_frames(frames):
    return (isinstance(frames, list) and len(frames) == 8 and
            all(isinstance(h, str) and len(h) == 16 and all(c in "0123456789abcdef" for c in h)
                for h in frames))


def check_r18_schema(records, frame_hashes):
    """STOP on any missing mandatory descriptor or missing 'subject_id' key; null is valid."""
    problems = []
    for r in records:
        tag = str(r.get("sha256"))[:12]
        problems += [f"{tag}: {k} missing" for k in R18_REQUIRED if not r.get(k)]
        if "subject_id" not in r:
            problems.append(f"{tag}: 'subject_id' key missing (schema defect)")
        if not valid_frames((frame_hashes.get(r.get("sha256")) or {}).get("frames")):
            problems.append(f"{tag}: no 8-frame dHash descriptor in frame_hashes")
    if problems:
        raise Refusal(f"Fix 3/5 descriptor gate: {problems[:5]} ({len(problems)} problems)")
    out = []
    for r in records:
        out.append({"sha256": r["sha256"], "split": {t3.DEV: DEV, t3.VAL: VAL,
                                                       t3.LOCKED_TEST: TEST}[r["split"]],
                    "source_cluster_id": r["source_cluster_id"],
                    "partition_unit_id": r["partition_unit_id"], "subject_id": r["subject_id"],
                    "frames": frame_hashes[r["sha256"]]["frames"], "origin": "R18"})
    return out


def subject_census(records):
    known = sum(t3.normalise_subject(r["subject_id"]) is not None for r in records)
    return {"records": len(records), "known_subject": known, "null_subject": len(records) - known}


def identity_conflicts(records):
    """Cross-split overlaps on sha256, cluster, unit and known (non-null) subject; null never joins."""
    out = {}
    for key in ("sha256", "source_cluster_id", "partition_unit_id", "subject_id"):
        splits = defaultdict(set)
        for r in records:
            if "subject_id" not in r:
                raise Refusal(f"{r['sha256'][:12]}: 'subject_id' key missing (schema defect)")
            v = t3.normalise_subject(r[key]) if key == "subject_id" else r[key]
            if v is not None:
                splits[v].add(r["split"])
        out[key] = sorted(v for v, s in splits.items() if len(s) > 1)
    return out


def perceptual_matches(r19, others, threshold=DHASH_BITS):
    """Every cross-split pair (R19 record vs any other record) at <= threshold bits."""
    out = []
    for r in r19:
        for o in others:
            if o["sha256"] == r["sha256"] or o["split"] == r["split"]:
                continue
            d = t3.min_distance(r["frames"], o["frames"])
            if d <= threshold:
                out.append({"r19_sha256": r["sha256"], "other_sha256": o["sha256"],
                            "other_origin": o["origin"], "other_split": o["split"],
                            "r19_split": r["split"], "distance": d})
    return out


def parent_adjudication(adj, parent, other):
    """The frozen R18-T3 state for (parent, other), for information only (never an exemption)."""
    if parent is None:
        return None
    pid = t3.pair_id(parent, other)
    for c in adj["candidates"]:
        if c["pair_id"] == pid:
            return c["adjudication_state"]
    return "NOT_A_R18_T3_CANDIDATE"


def leakage_audit(r18, r19, adj):
    """Quarantine every R19 record in an unresolved cross-split perceptual match, then verify the
    admitted set has 0 identity overlaps and 0 cross-split matches."""
    for r in r19:
        if "subject_id" not in r:
            raise Refusal(f"{r['sha256'][:12]}: 'subject_id' key missing (schema defect)")
        if not valid_frames(r["frames"]):
            raise Refusal(f"{r['sha256'][:12]}: no 8-frame dHash descriptor")
    ident = identity_conflicts(r18 + r19)
    if any(ident.values()):
        raise Refusal(f"cross-split identity overlap: {ident}")
    matches = perceptual_matches(r19, r18 + r19)
    parents = {r["sha256"]: r.get("parent_sha256") for r in r19}
    for m in matches:
        m["resolution"] = "UNRESOLVED_QUARANTINE_R19"
        m["parent_r18_t3_adjudication_info_only"] = (
            parent_adjudication(adj, parents[m["r19_sha256"]], m["other_sha256"])
            if m["other_origin"] == "R18" else None)
    quarantined = sorted({m["r19_sha256"] for m in matches})
    admitted = [r for r in r19 if r["sha256"] not in set(quarantined)]
    after_ident = identity_conflicts(r18 + admitted)
    after = perceptual_matches(admitted, r18 + admitted)
    status = "CLEAN" if not any(after_ident.values()) and not after else "NOT_CLEAN"
    by = Counter((m["other_origin"], m["other_split"]) for m in matches)
    return {
        "status": status, "admitted": admitted, "quarantined_sha256": quarantined,
        "matches": matches,
        "summary": {
            "r18_records": len(r18), "r19_candidates": len(r19), "r19_admitted": len(admitted),
            "r19_quarantined": len(quarantined),
            "r18_subjects": subject_census(r18), "r19_subjects": subject_census(r19),
            "cross_split_overlap_after": {k: len(v) for k, v in after_ident.items()},
            "cross_split_perceptual_matches_before": len(matches),
            "cross_split_perceptual_matches_after": len(after),
            "matches_by_other": {f"{o}-{s}": n for (o, s), n in sorted(by.items())},
            "distance_buckets": {f"{a}-{b}": sum(a <= m["distance"] <= b for m in matches)
                                 for a, b in t3.DISTANCE_BUCKETS},
            "r18_val_or_locked_test_media_opened": 0,
            "null_subject_rule": "never joined, never evidence of independence"}}


# --- containers -----------------------------------------------------------------------------------

def ro_command(name, sub, args, corpus=CORPUS):
    cmd = mp.isolated_prefix(name, corpus=corpus, cache=PROFILE) + ["-m", MODULE, sub, *args]
    mp.assert_mac_isolated_command(cmd)
    return cmd


def rw_command(name, sub, args, corpus, out):
    """Model-free transform container: the R19-T2-MAC isolation plus exactly one writable mount."""
    cmd = mp.isolated_prefix(name, corpus=corpus, cache=PROFILE)
    i = cmd.index("-w")
    cmd[i:i] = ["-v", f"{Path(out).resolve()}:{OUT_MOUNT}"]
    cmd += ["-m", MODULE, sub, *args]
    assert_rw_command(cmd)
    return cmd


def assert_rw_command(cmd):
    mounts = [(i, cmd[i + 1]) for i, a in enumerate(cmd[:-1]) if a == "-v"]
    rw = [(i, m) for i, m in mounts if not m.endswith(":ro")]
    if len(rw) != 1 or not rw[0][1].endswith(f":{OUT_MOUNT}"):
        raise Refusal(f"transform container must have exactly one writable mount at {OUT_MOUNT}")
    i = rw[0][0]
    mp.assert_mac_isolated_command(cmd[:i] + cmd[i + 2:])
    return True


def launch(cmd, name, timeout_s=t3c.CONTAINER_TIMEOUT_S):
    got, err, wall = mp.run_container(cmd, name, timeout_s)
    if got is None:
        raise Refusal(f"{name}: container failed: {err}")
    return got, wall


def emit(payload):
    print(mp.RESULT_MARK + json.dumps(payload, sort_keys=True), flush=True)


def worker_transform(jobs_file):
    """In-container: ffmpeg jobs from /r19t4_out/<jobs_file>; outputs under /r19t4_out."""
    corpus, out = Path(os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS)), Path(OUT_MOUNT)
    jobs = json.loads((out / jobs_file).read_text())

    def run(job):
        dst = out / job["dst"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.stem + ".part.mp4")
        r = mp._run(ffmpeg_args(job["profile_id"], corpus / job["src"], part))
        if r.returncode == 0:
            part.replace(dst)
        return {"dst": job["dst"], "returncode": r.returncode, "stderr": r.stderr[-300:]}
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(run, jobs))
    emit({"isolation": mp.check_mac_network_isolation(),
          "ffmpeg": mp._run(["ffmpeg", "-version"]).stdout.splitlines()[0], "results": results})


def probe_summary(path):
    probe, err = t3.t1.run_ffprobe(path)
    status, reason, prof = t3.t1.technical_profile(probe, err)
    tags = {}
    if probe:
        for s in [probe.get("format") or {}] + list(probe.get("streams") or []):
            tags.update({k: v for k, v in (s.get("tags") or {}).items()
                         if k.lower() in ("encoder", "comment", "handler_name", "creation_time",
                                          "major_brand", "compatible_brands", "description")})
    v = (prof or {}).get("video") or {}
    fmt = (probe or {}).get("format") or {}
    stream = next((s for s in (probe or {}).get("streams") or []
                   if s.get("codec_type") == "video"), {})
    br = stream.get("bit_rate") or fmt.get("bit_rate")
    return {"status": status, "reason": reason, "duration_s": (prof or {}).get("duration_s"),
            "codec": v.get("codec"), "width": v.get("width"), "height": v.get("height"),
            "fps": v.get("fps"), "has_audio": (prof or {}).get("has_audio"),
            "bitrate_bps": int(br) if br not in (None, "N/A") else None,
            "container": (prof or {}).get("container"), "tags": tags}


def worker_descriptors(clips_json):
    """In-container: 8-frame dHash (R18-T3 DHASH_SPEC) and ffprobe summary per clip."""
    corpus = Path(os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS))
    clips = json.loads(Path(OUT_MOUNT, clips_json).read_text())

    def one(c):
        p = corpus / c["path"]
        try:
            d = t3.clip_dhashes(p)
            frames, err = d["frames"], None
        except SystemExit as e:
            frames, err = None, str(e)
        return c["path"], {"frames": frames, "error": err, "probe": probe_summary(p)}
    with ThreadPoolExecutor(6) as ex:
        out = dict(ex.map(one, clips))
    emit({"isolation": mp.check_mac_network_isolation(), "descriptors": out})


def frame_descriptors(bgr):
    import cv2
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    bx = (np.arange(dx.shape[1]) % 8) == 7
    by = (np.arange(dy.shape[0]) % 8) == 7
    boundary = np.concatenate([dx[:, bx].ravel(), dy[by, :].ravel()])
    inner = np.concatenate([dx[:, ~bx].ravel(), dy[~by, :].ravel()])
    h, w = (gray.shape[0] // 8) * 8, (gray.shape[1] // 8) * 8
    blocks = gray[:h, :w].reshape(h // 8, 8, w // 8, 8).std(axis=(1, 3))
    flat = bgr.reshape(-1, 3)
    _, counts = np.unique(flat[:, 0].astype(np.int64) << 16 | flat[:, 1].astype(np.int64) << 8 |
                          flat[:, 2].astype(np.int64), return_counts=True)
    return {"laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "sobel_energy_ratio": float(np.mean(gx ** 2 + gy ** 2) / (gray.var() + 1e-9)),
            "blockiness_8x8": float(boundary.mean() / (inner.mean() + 1e-9)),
            "flat_block_fraction": float((blocks < 1.0).mean()),
            "dominant_color_fraction": float(np.sort(counts)[-16:].sum() / len(flat))}


def worker_diagnose(clips_json):
    """In-container, model-free: descriptors on the 8 scored frames and their 224x224 crops."""
    import tempfile
    import cv2
    from PIL import Image
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Resize
    crop_tf = Compose([Resize(224, interpolation=InterpolationMode.BICUBIC), CenterCrop((224, 224))])
    corpus = Path(os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS))
    out = {}
    for c in json.loads(clips_json):
        p = corpus / c["path"]
        with tempfile.TemporaryDirectory() as wd:
            frames, meta = t2.extract_uniform_frames(p, wd)
            rows = []
            for png, ts, fi in frames:
                img = Image.open(png).convert("RGB")
                w, h = img.size
                crop = np.asarray(crop_tf(img))[:, :, ::-1].copy()
                short = min(w, h)
                rows.append({"frame_index": fi, "frame": frame_descriptors(cv2.imread(str(png))),
                             "crop": frame_descriptors(crop),
                             "crop_area_retention": (short * short) / (w * h)})
        out[c["sha256"]] = {"frames": rows, "probe": probe_summary(p),
                            "frames_decoded": meta["frames_decoded"]}
    emit({"isolation": mp.check_mac_network_isolation(), "clips": out})


def worker_sheets(clips_json):
    """In-container: 4-frame contact sheets (10/35/60/85%) for executing-agent visual review."""
    import cv2
    corpus = Path(os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS))
    clips = json.loads(clips_json)
    written = []
    for i in range(0, len(clips), 8):
        rows = []
        for c in clips[i:i + 8]:
            p = corpus / c["path"]
            dur = probe_summary(p)["duration_s"] or 1.0
            tiles = []
            for f in (0.10, 0.35, 0.60, 0.85):
                img = t3.grab_frame(p, round(dur * f, 3))
                img = np.zeros((180, 320, 3), np.uint8) if img is None else img
                hh, ww = img.shape[:2]
                tile = cv2.resize(img, (int(ww * 180 / hh), 180), interpolation=cv2.INTER_AREA)
                tile = cv2.copyMakeBorder(tile, 0, 0, 0, max(0, 330 - tile.shape[1]),
                                          cv2.BORDER_CONSTANT)[:, :330]
                tiles.append(tile)
            row = np.hstack(tiles)
            cv2.putText(row, c["label"], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            rows.append(row)
        name = f"sheet_{i // 8:02d}.png"
        cv2.imwrite(str(Path(OUT_MOUNT) / name), np.vstack(rows))
        written.append(name)
    emit({"isolation": mp.check_mac_network_isolation(), "sheets": written})


# --- host helpers ---------------------------------------------------------------------------------

def file_sha(p):
    return t2.sha256_file(p)


def free_gib(path="/"):
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize / 2 ** 30


def media_bytes():
    roots = [CORPUS / FMT_DIR, CORPUS / HN_DIR, CORPUS / EXT_DIR, SEALED_MEDIA, WORK / STAGE_EXT,
             WORK / "quarantined_derivatives", WORK / "derive_stage"]
    return sum(p.stat().st_size for r in roots if r.exists() for p in r.rglob("*")
               if p.is_file())


def check_budget():
    used, free = media_bytes(), free_gib()
    if used > MEDIA_BUDGET_BYTES:
        raise Refusal(f"new R19-T4 media {used / 2**30:.2f} GiB exceeds the 5.0 GiB budget")
    if free < DISK_STOP_GIB:
        raise Refusal(f"free disk {free:.1f} GiB < {DISK_STOP_GIB} GiB")
    return {"new_media_gib": round(used / 2 ** 30, 3), "free_gib": round(free, 1)}


def read_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(t1.dumps(payload))


def dev_parents():
    return t3c.load_dev_partition()


def r19_t3_scores():
    """Sealed R19-T3 DEV scores (publication copy, seal and publication hash verified)."""
    pub = json.loads(R19_T3_SCORES.read_text())
    if not mp.seal_ok(pub, "scores_sha256") or pub["scores_sha256"] != R19_T3_SCORES_SEAL or \
            pub["publication_sha256"] != R19_T3_SCORES_PUB:
        raise Refusal("R19-T3 DEV scores do not verify")
    return pub


# --- verify-preflight -----------------------------------------------------------------------------

def verify_preflight(run=mp._run, image_check=mp.image_id_of):
    rec = t3c.verify_preflight(run, image_check)
    for p, want in ((ANCHORS, ANCHORS_SHA256), (ADJUDICATIONS, ADJUDICATIONS_SHA256)):
        if file_sha(p) != want:
            raise Refusal(f"{p.name} differs from the sealed file")
    t3s = r19_t3_scores()
    met = json.loads(R19_T3_METRICS.read_text())
    if not mp.seal_ok(met, "metrics_sha256") or met["metrics_sha256"] != R19_T3_METRICS_SEAL or \
            met["publication_sha256"] != R19_T3_METRICS_PUB:
        raise Refusal("R19-T3 DEV metrics do not verify")
    r18, _ = load_r18_descriptors()
    census = Counter(r["split"] for r in r18)
    subj = subject_census(r18)
    if dict(census) != {DEV: 155, VAL: 60, TEST: 91} or subj != {
            "records": 306, "known_subject": 136, "null_subject": 170}:
        raise Refusal(f"R18 descriptor census differs: {dict(census)} {subj}")
    dev = {r["sha256"] for r in r18 if r["split"] == DEV}
    foreign = [str(p) for p in CORPUS.rglob("*") if p.is_file()
               and not str(p.relative_to(CORPUS)).startswith(("r19_t4_",))
               and file_sha(p) not in dev]
    if foreign:
        raise Refusal(f"corpus holds non-DEV R18 files: {foreign[:3]}")
    free = free_gib()
    if free < DISK_START_GIB:
        raise Refusal(f"free disk {free:.1f} GiB < {DISK_START_GIB} GiB")
    return {**rec, "r19_t3_scores_sha256": t3s["scores_sha256"],
            "r18_descriptor_census": dict(census), "r18_subjects": subj,
            "corpus_non_dev_r18_files": 0, "free_gib": round(free, 1)}


# --- diagnose-fp ----------------------------------------------------------------------------------

DESCRIPTORS = ("laplacian_var", "sobel_energy_ratio", "blockiness_8x8", "flat_block_fraction",
               "dominant_color_fraction")


def llr_trajectory(units):
    v = np.array([u["ai_positive_score"] for u in units], float)
    return {"peak_frame": int(v.argmax()), "max": float(v.max()), "median": float(np.median(v)),
            "min": float(v.min()), "std": float(v.std()),
            "spike_max_minus_median": float(v.max() - np.median(v)),
            "positive_frames": int((v > 0).sum()), "frames": len(v)}


def clip_features(d):
    f = {}
    for scope in ("frame", "crop"):
        for k in DESCRIPTORS:
            f[f"{scope}.{k}"] = float(np.median([r[scope][k] for r in d["frames"]]))
    f["crop_area_retention"] = float(np.median([r["crop_area_retention"] for r in d["frames"]]))
    pr = d["probe"]
    f["bitrate_bps"] = pr["bitrate_bps"]
    f["bits_per_pixel"] = (pr["bitrate_bps"] / (pr["width"] * pr["height"] * pr["fps"])
                           if pr["bitrate_bps"] and pr["fps"] else None)
    return f


def percentile_rank(value, ref):
    ref = [x for x in ref if x is not None]
    if value is None or not ref:
        return None
    return 100.0 * (sum(x < value for x in ref) + 0.5 * sum(x == value for x in ref)) / len(ref)


def diagnose_indicators(features, real_features, ai_features):
    out = []
    for k, v in features.items():
        pct = percentile_rank(v, [f[k] for f in real_features])
        if pct is None or 10 < pct < 90:
            continue
        ai_med = np.median([f[k] for f in ai_features if f[k] is not None])
        re_med = np.median([f[k] for f in real_features if f[k] is not None])
        out.append({"indicator": f"{'HIGH' if pct >= 90 else 'LOW'}_{k}", "value": v,
                    "real_percentile": pct,
                    "toward_ai_median": bool(abs(v - ai_med) < abs(v - re_med))})
    out.sort(key=lambda x: (-abs(x["real_percentile"] - 50), x["indicator"]))
    return out


def diagnose_fp(launch_fn=mp.run_container, work=WORK):
    verify_methodology()
    dev = dev_parents()
    t3s = {c["sha256"]: c for c in r19_t3_scores()["cases"]}
    clips = [{"sha256": r["sha256"], "path": r["canonical_path"]} for r in dev]
    name, raw = "r19t4-diagnose", Path(work) / "diagnose_raw.json"
    cached = read_json(raw)
    if cached:
        got, err, wall = cached["got"], None, cached["wall"]
    else:
        got, err, wall = launch_fn(ro_command(name, "_diagnose", ["--clips", json.dumps(clips)]),
                                   name, t3c.CONTAINER_TIMEOUT_S)
    if got is None or set(got["clips"]) != {r["sha256"] for r in dev}:
        raise Refusal(f"diagnose container failed: {err}")
    write_json(raw, {"got": got, "wall": wall})
    feats = {s: clip_features(d) for s, d in got["clips"].items()}
    truth = {r["sha256"]: r["ground_truth"] for r in dev}
    real_f = [feats[s] for s in feats if truth[s] == REAL]
    ai_f = [feats[s] for s in feats if truth[s] == AI]
    real_llr = [llr_trajectory(t3s[s]["detectors"][CLIPDET]["unit_scores"])["spike_max_minus_median"]
                for s in feats if truth[s] == REAL]
    top = []
    for prefix in TOP10:
        sha = next(s for s in feats if s.startswith(prefix))
        c = t3s[sha]
        traj = llr_trajectory(c["detectors"][CLIPDET]["unit_scores"])
        ind = diagnose_indicators(feats[sha], real_f, ai_f)
        sp = percentile_rank(traj["spike_max_minus_median"], real_llr)
        if sp is not None and sp >= 90:
            ind.insert(0, {"indicator": "HIGH_llr_spike_max_minus_median",
                           "value": traj["spike_max_minus_median"], "real_percentile": sp,
                           "toward_ai_median": None})
        top.append({"sha256": sha, "clipdet_score": c["detectors"][CLIPDET]["video_score"],
                    "d3_score": c["detectors"][D3]["video_score"],
                    "source_collection_id": c["source_collection_id"],
                    "capture_domain": c["capture_domain"], "face_present": c["face_present"],
                    "llr_trajectory": traj, "features": feats[sha],
                    "per_frame": got["clips"][sha]["frames"],
                    "primary_indicator": ind[0]["indicator"] if ind else "NONE_OUTSIDE_P10_P90",
                    "secondary_indicator": ind[1]["indicator"] if len(ind) > 1 else None,
                    "indicators": ind})
    ref = {k: {"real_median": float(np.median([f[k] for f in real_f if f[k] is not None])),
               "ai_median": float(np.median([f[k] for f in ai_f if f[k] is not None]))}
           for k in real_f[0]}
    payload = {"task_id": TASK_ID, "label": "DESCRIPTIVE_DIAGNOSTIC_NO_RESCORING",
               "isolation": got["isolation"], "container_wall_s": wall, "top10": top,
               "dev_reference_medians": ref, "reference_population": "83 DEV REAL / 72 DEV AI",
               "r19_t3_artifacts_modified": False}
    write_json(Path(work) / "diagnose_fp.json", payload)
    return payload


# --- build-dataset: sources, derive, fetch, sheets, descriptors, freeze -----------------------------

def hf_get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def nfi_listing(get=hf_get):
    files = []
    for d in NFI_PROVIDERS:
        rows = json.loads(get(f"https://huggingface.co/api/datasets/{NFI_REPO}/tree/{NFI_REV}/"
                              f"fake/{d}"))
        for e in rows:
            if e.get("type") == "file" and e["path"].lower().endswith(".mp4"):
                lfs = e.get("lfs") or {}
                if not lfs.get("oid"):
                    raise Refusal(f"{e['path']}: no publisher LFS sha256 at {NFI_REV}")
                files.append({"path": e["path"], "provider_dir": d, "size": lfs["size"],
                              "sha256": lfs["oid"]})
    files.sort(key=lambda f: f["path"])
    if len(files) > NFI_MAX_CLIPS:
        raise Refusal(f"listing has {len(files)} clips > the approved {NFI_MAX_CLIPS}")
    return files


def author_sources(listing=None, review=None, path=SOURCES):
    """r19_t4_sources.json: transform specs + 7-field external entries + non-admitted sources."""
    verify_methodology()
    listing = listing if listing is not None else nfi_listing()
    review = review if review is not None else read_json(WORK / "ext_ai_visual_review.json", {})
    entries = []
    for f in listing:
        prov = NFI_PROVIDERS[f["provider_dir"]]
        entries.append({
            "item_id": f"nfi:{f['path']}",
            "source_uri": f"https://huggingface.co/datasets/{NFI_REPO}/resolve/{NFI_REV}/{f['path']}",
            "publisher_or_owner": "Netherlands Forensic Institute (generated and published)",
            "provenance_evidence": f"Dataset card @ {NFI_REV}: AI-generated text-to-video "
                                   f"portrait videos for the study cited; directory fake/"
                                   f"{f['provider_dir']} = {prov}. {NFI_CITATION}",
            "license_or_usage_basis": f"{NFI_LICENSE} (dataset card licence field @ {NFI_REV}), "
                                      "granted by the party that generated and published the "
                                      "videos; media not redistributed, scores only",
            "license_id": NFI_LICENSE, "download_method": "direct_http_urllib (HF resolve @ rev)",
            "source_cluster": nfi_group(f["provider_dir"]), "expected_truth": AI,
            "expected_digest": {"algorithm": "sha256", "value": f["sha256"],
                                "basis": "HF Git-LFS oid"}, "expected_size": f["size"],
            "generator_family": prov, "capture_origin": SYNTHETIC,
            "post_processing_class": NONE_STD,
            "post_processing_ops": {"profile_id": None, "description": "as published by NFI"},
            "binary_eval_eligibility": eligibility(SYNTHETIC, NONE_STD),
            "visual_review": review.get(f["sha256"])})
    payload = {
        "schema": SCHEMA_SOURCES, "task_id": TASK_ID, "authority": AUTHORITY,
        "methodology_sha256": verify_methodology(),
        "mandatory_fields": json.loads((SPECS / "r18_t2_sources.json").read_text())[
            "mandatory_fields"],
        "transform_profiles": {p: dict(post_ops(p), family=PROFILES[p]["family"],
                                       parents=PROFILES[p]["parents"],
                                       capture_origin="inherited from the parent",
                                       post_processing_class=PROFILES[p]["post"],
                                       diagnostic_stand_in=bool(
                                           PROFILES[p].get("diagnostic_stand_in")))
                               for p in PROFILES},
        "approved_external": {"source": NFI_REPO, "revision": NFI_REV, "license": NFI_LICENSE,
                              "citation": NFI_CITATION, "entries": entries,
                              "source_grouping": methodology_body()["external_ai"][
                                  "source_grouping"]},
        "not_admitted": NOT_ADMITTED_SOURCES,
        "confound_caveat": CONFOUND_CAVEAT}
    write_json(path, payload)
    return payload


def derivative_jobs(dev):
    jobs = []
    for p in PROFILES:
        family_dir = FMT_DIR if PROFILES[p]["family"] == "FMT" else HN_DIR
        for r in sorted(dev, key=lambda r: r["sha256"]):
            want = PROFILES[p]["parents"]
            if want == "DEV_REAL" and r["ground_truth"] != REAL:
                continue
            if want == "DEV_REAL_FACE" and not (r["ground_truth"] == REAL and r["face_present"]):
                continue
            jobs.append({"profile_id": p, "src": r["canonical_path"],
                         "parent_sha256": r["sha256"],
                         "dst": f"{family_dir}/{p}/{p}__{r['sha256'][:16]}.mp4"})
    return jobs


def derive(launch_fn=mp.run_container, work=WORK, corpus=CORPUS):
    """Deterministic derivatives of the 155 R18-DEV parents, one container per profile."""
    verify_methodology()
    check_budget()
    dev = dev_parents()
    stage = Path(work) / "derive_stage"
    stage.mkdir(parents=True, exist_ok=True)
    log = read_json(Path(work) / "derive_log.json", {})
    for p in PROFILES:
        todo = [j for j in derivative_jobs(dev) if j["profile_id"] == p and
                not (Path(corpus) / j["dst"]).is_file()]
        if not todo:
            continue
        (stage / f"jobs_{p}.json").write_text(json.dumps(todo))
        name = f"r19t4-derive-{p.lower().replace('_', '-')[:40]}"
        got, err, wall = launch_fn(rw_command(name, "_transform", ["--jobs", f"jobs_{p}.json"],
                                              corpus, stage), name, 4 * 3600)
        if got is None:
            raise Refusal(f"{p}: transform container failed: {err}")
        bad = [r for r in got["results"] if r["returncode"]]
        if bad:
            raise Refusal(f"{p}: {len(bad)} ffmpeg failures, e.g. {bad[0]}")
        for j in todo:
            src, dst = stage / j["dst"], Path(corpus) / j["dst"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dst)
        log[p] = {"clips": len(todo), "container_wall_s": wall, "ffmpeg": got["ffmpeg"],
                  "isolation": got["isolation"]}
        write_json(Path(work) / "derive_log.json", log)
        print(f"{p}: {len(todo)} derivatives ({wall:.0f} s); budget {check_budget()}", flush=True)
    return log


def fetch_ext(work=WORK, get=hf_get, listing=None):
    """Download the approved NFI clips at the pinned revision; verify each publisher sha256."""
    verify_methodology()
    listing = listing if listing is not None else json.loads(SOURCES.read_text())[
        "approved_external"]["entries"]
    stage = Path(work) / STAGE_EXT
    stage.mkdir(parents=True, exist_ok=True)
    out = []
    for e in listing:
        rel = e["item_id"].split(":", 1)[1]
        dest = stage / rel
        want = e["expected_digest"]["value"]
        if not (dest.is_file() and file_sha(dest) == want):
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = get(e["source_uri"], timeout=300)
            if t1.sha256_bytes(data) != want or len(data) != e["expected_size"]:
                raise Refusal(f"PIN_MISMATCH_SHA256: {rel}")
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(data)
            part.replace(dest)
        out.append({"path": rel, "sha256": want, "verified": True})
        check_budget()
    write_json(Path(work) / "fetch_log.json", {"revision": NFI_REV, "clips": out})
    return out


def sheets(launch_fn=mp.run_container, work=WORK):
    stage = Path(work) / STAGE_EXT
    clips = [{"path": e["item_id"].split(":", 1)[1],
              "label": f"{e['generator_family']} {e['expected_digest']['value'][:12]}"}
             for e in json.loads(SOURCES.read_text())["approved_external"]["entries"]]
    out = Path(work) / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    name = "r19t4-sheets"
    got, err, _ = launch_fn(rw_command(name, "_sheets", ["--clips", json.dumps(clips)], stage, out),
                            name, 3600)
    if got is None:
        raise Refusal(f"sheets container failed: {err}")
    return [str(out / s) for s in got["sheets"]]


def descriptor_run(clips, corpus, name, launch_fn, work):
    out = Path(work) / "desc_stage" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "clips.json").write_text(json.dumps(clips))
    got, err, wall = launch_fn(rw_command(name, "_descriptors", ["--clips", "clips.json"], corpus,
                                          out), name, 4 * 3600)
    if got is None:
        raise Refusal(f"{name}: descriptor container failed: {err}")
    return got


def descriptors(launch_fn=mp.run_container, work=WORK, corpus=CORPUS):
    """8-frame dHash + ffprobe for every R19 candidate (derivatives and staged NFI clips)."""
    verify_methodology()
    dev = dev_parents()
    jobs = derivative_jobs(dev)
    der = [{"path": j["dst"]} for j in jobs]
    ext = [{"path": e["item_id"].split(":", 1)[1]}
           for e in json.loads(SOURCES.read_text())["approved_external"]["entries"]]
    res = {"derivatives": descriptor_run(der, corpus, "r19t4-desc-derivatives", launch_fn, work),
           "external": descriptor_run(ext, Path(work) / STAGE_EXT, "r19t4-desc-ext", launch_fn,
                                      work)}
    write_json(Path(work) / "descriptors.json", res)
    return res


def candidate_records(dev, desc, sources, review, corpus=CORPUS, work=WORK):
    """Every R19 candidate with Fix 1 metadata assigned before admission."""
    by_sha = {r["sha256"]: r for r in dev}
    recs = []
    dd = desc["derivatives"]["descriptors"]
    for j in derivative_jobs(dev):
        par, p = by_sha[j["parent_sha256"]], PROFILES[j["profile_id"]]
        d = dd[j["dst"]]
        if d["frames"] is None or d["probe"]["status"] != t3.t1.INSPECTABLE:
            raise Refusal(f"{j['dst']}: derivative not inspectable: {d['error']}")
        cohort = "R19-FMT-DEV" if p["family"] == "FMT" else "R19-HN-DEV"
        here = Path(corpus) / j["dst"]
        if not here.is_file():  # a derivative quarantined by an earlier freeze attempt
            here = Path(work) / "quarantined_derivatives" / j["dst"]
        recs.append({
            "sha256": file_sha(here), "canonical_path": j["dst"],
            "storage_root": "scoring_corpus", "split": DEV, "cohort": cohort,
            "domain": j["profile_id"], "transform_profile_id": j["profile_id"],
            "is_derivative": True, "parent_sha256": par["sha256"],
            "ground_truth": par["ground_truth"],
            "capture_origin": CAMERA if par["ground_truth"] == REAL else SYNTHETIC,
            "post_processing_class": p["post"], "post_processing_ops": post_ops(j["profile_id"]),
            "binary_eval_eligibility": eligibility(
                CAMERA if par["ground_truth"] == REAL else SYNTHETIC, p["post"]),
            "diagnostic_stand_in": bool(p.get("diagnostic_stand_in")),
            "source_cluster_id": par["source_cluster_id"],
            "partition_unit_id": par["partition_unit_id"], "subject_id": par["subject_id"],
            "source_collection_id": par["source_collection_id"],
            "generator_family": par["generator_family"], "face_present": par["face_present"],
            "capture_domain": par["capture_domain"], "frames": d["frames"], "media": d["probe"],
            "origin": "R19",
            "provenance": {"derived_from": "R18-DEV frozen parent (r18_t3_freeze.json)",
                           "transform": "deterministic ffmpeg 7.1.5 in "
                                        f"{t3c.MAC_IMAGE} {t3c.MAC_IMAGE_ID}"}})
    de = desc["external"]["descriptors"]
    splits = assign_group_splits(sorted({nfi_group(d) for d in NFI_PROVIDERS}))
    for e in sources["approved_external"]["entries"]:
        rel = e["item_id"].split(":", 1)[1]
        d, sha = de[rel], e["expected_digest"]["value"]
        v = review.get(sha) or {}
        gates = {"publisher_sha256": file_sha(Path(work) / STAGE_EXT / rel) == sha,
                 "inspectable": d["frames"] is not None and
                 d["probe"]["status"] == t3.t1.INSPECTABLE,
                 "visual_review_pass": v.get("verdict") == "PASS"}
        group = e["source_cluster"]
        recs.append({
            "sha256": sha, "canonical_path": f"{EXT_DIR}/{rel}",
            "storage_root": "scoring_corpus" if splits[group] == DEV else "sealed_media",
            "split": splits[group],
            "cohort": f"R19-EXT-AI-{splits[group]}", "domain": "NFI_T2V_PORTRAIT",
            "transform_profile_id": None, "is_derivative": False, "parent_sha256": None,
            "ground_truth": AI, "capture_origin": SYNTHETIC, "post_processing_class": NONE_STD,
            "post_processing_ops": e["post_processing_ops"],
            "binary_eval_eligibility": e["binary_eval_eligibility"], "diagnostic_stand_in": False,
            "source_cluster_id": group, "partition_unit_id": group, "subject_id": None,
            "source_collection_id": NFI_COLLECTION, "generator_family": e["generator_family"],
            "face_present": v.get("face_present"), "capture_domain": "t2v_synthetic_portrait",
            "frames": d["frames"], "media": d["probe"], "admission_gates": gates, "origin": "R19",
            "visual_review": v or None,
            "provenance": {k: e[k] for k in ("source_uri", "publisher_or_owner",
                                             "provenance_evidence", "license_or_usage_basis",
                                             "download_method", "source_cluster",
                                             "expected_truth")}})
    return recs


def freeze_dataset(work=WORK, corpus=CORPUS, seals=SEALS, out=None):
    """Leakage audit, admission, media placement, then seal original first and publish."""
    msha = verify_methodology()
    sources_raw = SOURCES.read_bytes()
    sources = json.loads(sources_raw)
    if sources["methodology_sha256"] != msha:
        raise Refusal("sources spec was authored under a different methodology")
    review = read_json(Path(work) / "ext_ai_visual_review.json")
    if review is None:
        raise Refusal("external visual review missing: review the contact sheets first")
    r18, adj = load_r18_descriptors()
    dev = dev_parents()
    desc = read_json(Path(work) / "descriptors.json")
    cands = candidate_records(dev, desc, sources, review, corpus, work)
    gate_fail = [r for r in cands if r.get("admission_gates") and
                 not all(r["admission_gates"].values())]
    gated = [r for r in cands if r not in gate_fail]
    audit = leakage_audit(r18, gated, adj)
    if audit["status"] != "CLEAN":
        raise Refusal("leakage audit not CLEAN after quarantine")
    admitted = audit["admitted"]
    q = set(audit["quarantined_sha256"])
    # place external media: DEV into the scoring corpus, VAL/TEST outside any mount (0700)
    for r in admitted:
        if r["is_derivative"]:
            continue
        src = Path(work) / STAGE_EXT / r["canonical_path"][len(EXT_DIR) + 1:]
        root = Path(corpus) if r["split"] == DEV else SEALED_MEDIA
        dst = root / r["canonical_path"]
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if file_sha(dst) != r["sha256"]:
            raise Refusal(f"{dst.name}: placed copy fails sha256")
    if SEALED_MEDIA.exists():
        os.chmod(SEALED_MEDIA, 0o700)
    # quarantined derivatives leave the scoring corpus so they cannot be scored by accident
    qdir = Path(work) / "quarantined_derivatives"
    for r in gated:
        if r["sha256"] in q and r["is_derivative"]:
            src = Path(corpus) / r["canonical_path"]
            if src.is_file():
                (qdir / r["canonical_path"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), qdir / r["canonical_path"])
    for r in admitted:
        r["scoring_state"] = "TO_SCORE_DEV" if r["split"] == DEV else "SEALED_UNSCORED"
    counts = Counter((r["cohort"], r["domain"], r["ground_truth"], r["binary_eval_eligibility"])
                     for r in admitted)
    payload = {
        "schema": SCHEMA_FREEZE, "dataset_name": DATASET, "task_id": TASK_ID,
        "authority": AUTHORITY, "methodology_sha256": msha,
        "sources_file_sha256": t1.sha256_bytes(sources_raw),
        "r18_freeze": {"file_sha256": mp.R18_T3_FILE_SHA256,
                       "manifest_sha256": mp.R18_T3_MANIFEST_SHA256,
                       "perceptual_adjudications_sha256": ADJUDICATIONS_SHA256,
                       "descriptor_key": "frame_hashes[<sha256>].frames",
                       "labels_preserved": 306},
        "records": sorted(admitted, key=lambda r: (r["cohort"], r["domain"], r["sha256"])),
        "admission_gate_failures": [{"sha256": r["sha256"], "canonical_path": r["canonical_path"],
                                     "gates": r["admission_gates"]} for r in gate_fail],
        "quarantined": [{k: r[k] for k in ("sha256", "canonical_path", "cohort", "domain",
                                           "split", "parent_sha256", "ground_truth")}
                        for r in gated if r["sha256"] in q],
        "leakage_audit": {"status": audit["status"], "summary": audit["summary"],
                          "matches": audit["matches"]},
        "external_split": assign_group_splits(sorted({nfi_group(d) for d in NFI_PROVIDERS})),
        "partition_summary": [{"cohort": c, "domain": d, "ground_truth": g, "eligibility": e,
                               "count": n} for (c, d, g, e), n in sorted(counts.items())],
        "media_budget": check_budget(), "confound_caveat": CONFOUND_CAVEAT,
        "stand_in_label": STANDIN_LABEL, "no_automatic_authorization": NOT_AUTHORIZED}
    payload["freeze_sha256"] = t2.canonical_sha256(payload, key="freeze_sha256")
    check = publish(FREEZE_NAME, payload, seals, out)
    return payload, check


def load_freeze(seals=SEALS):
    _, f = load_sealed(FREEZE_NAME, seals)
    if f["methodology_sha256"] != verify_methodology():
        raise Refusal("freeze was built under a different methodology")
    return f


def dev_records(freeze):
    """The R19 DEV records to score; any VAL/TEST record is refused here."""
    out = [r for r in freeze["records"] if r["scoring_state"] == "TO_SCORE_DEV"]
    if any(r["split"] != DEV or r["storage_root"] != "scoring_corpus" for r in out):
        raise Refusal("a non-DEV record is marked for scoring")
    return out


# --- sealing (original first, then the redacted publication copy) -----------------------------------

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
    Path(out or PUBLISHED[name]).write_text(t1.dumps(pub))
    return check


# --- smoke-preflight and score-dev --------------------------------------------------------------------

def smoke_preflight(launch_fn=mp.run_container, work=WORK):
    verify_methodology()
    load_freeze()
    rec = t3c.smoke_preflight(launch_fn, CORPUS, PROFILE, work)
    rec["implementation"] = "r19_t3_characterize.smoke_preflight (sealed, unchanged), R19-T4 gate"
    write_json(Path(work) / "smoke_preflight.json", rec)
    return rec


def score_candidate(cid, pending, launch_fn, work, corpus, failed_limit):
    """Resumable chunks, one container each, append-only JSONL per candidate."""
    log = Path(work) / "score" / f"{cid}.jsonl"
    entries = t3c.read_jsonl(log)
    done = {r["sha256"] for r in entries if r["kind"] == "result"}
    chunk_no = 1 + sum(r["kind"] == "chunk" for r in entries)
    failed = sum(r["kind"] == "result" and r["status"] == t2.FAILED for r in entries)
    todo = [c for c in pending if c["sha256"] not in done]
    for i in range(0, len(todo), CHUNK):
        part = todo[i:i + CHUNK]
        name = f"r19t4-{cid.lower().replace('_', '-')}-c{chunk_no}"
        cmd = t3c.command(cid, part, name, corpus, PROFILE)
        got, err, wall = launch_fn(cmd, name, t3c.CONTAINER_TIMEOUT_S)
        info = {"kind": "chunk", "chunk": chunk_no, "clips": [c["sha256"] for c in part],
                "container_wall_s": wall, "docker_command_prefix": t3c.command_prefix(cmd),
                "error": err}
        try:
            info["peak_rss_mb"] = t3c.check_container(cid, got, err)
        except t3c.Refusal:
            t3c.append_jsonl(log, [info])
            raise
        info.update(isolation=got["isolation"], environment=got["environment"],
                    model_load_s=got["model_load_s"], memory=got["memory"])
        rows = [dict(r, kind="result", chunk=chunk_no) for r in got["results"]]
        t3c.append_jsonl(log, rows + [info])
        failed += sum(r["status"] == t2.FAILED for r in rows)
        if failed > failed_limit:
            raise Refusal(f"{cid}: {failed} FAILED clips > {failed_limit}; stopping")
        print(f"{cid} chunk {chunk_no}: {len(part)} clips {wall:.0f} s, RSS "
              f"{info['peak_rss_mb']} MB", flush=True)
        chunk_no += 1
    entries = t3c.read_jsonl(log)
    return ([r for r in entries if r["kind"] == "result"],
            [r for r in entries if r["kind"] == "chunk"])


CASE_KEYS = ("sha256", "canonical_path", "split", "cohort", "domain", "transform_profile_id",
             "is_derivative", "parent_sha256", "ground_truth", "capture_origin",
             "post_processing_class", "binary_eval_eligibility", "diagnostic_stand_in",
             "source_cluster_id", "partition_unit_id", "subject_id", "source_collection_id",
             "generator_family", "face_present", "capture_domain")


def score_dev(launch_fn=mp.run_container, work=WORK, corpus=CORPUS, seals=SEALS, out=None,
              preflight=None):
    msha = verify_methodology()
    freeze = load_freeze(seals)
    recs = dev_records(freeze)
    for r in recs:
        if file_sha(Path(corpus) / r["canonical_path"]) != r["sha256"]:
            raise Refusal(f"{r['canonical_path']}: fails its frozen sha256")
    preflight = preflight or read_json(Path(work) / "smoke_preflight.json")
    if not preflight or preflight["verdict"] != "PASS":
        raise Refusal(f"{t3c.SMOKE_MISMATCH}: smoke preflight has not passed")
    pending = [{"canonical_path": r["canonical_path"], "sha256": r["sha256"], "role": r["cohort"]}
               for r in sorted(recs, key=lambda r: r["sha256"])]
    limit = math.ceil(FAILED_SHARE * len(pending))
    results, chunks = {}, {}
    for cid in SCORED:
        results[cid], chunks[cid] = score_candidate(cid, pending, launch_fn, work, corpus, limit)
        if {r["sha256"] for r in results[cid]} != {r["sha256"] for r in recs}:
            raise Refusal(f"{cid}: scored clips are not exactly the R19 DEV records")
    by = {cid: {r["sha256"]: r for r in results[cid]} for cid in SCORED}
    cases = []
    for r in sorted(recs, key=lambda r: r["sha256"]):
        dets = {cid: t3c.detector_entry(by[cid][r["sha256"]], str(by[cid][r["sha256"]]["chunk"]))
                for cid in SCORED}
        dets[CORVI] = dict(t3c.CORVI_ENTRY, error_detail="Not launched in R19-T4 (carried "
                           "R19-T3 Option A: exit 137 under the unchanged 6 GB cap).")
        cases.append(dict({k: r[k] for k in CASE_KEYS}, detectors=dets, media_metadata=r["media"]))
    execution = {cid: {"containers": len(chunks[cid]),
                       "peak_rss_mb": max(c["peak_rss_mb"] for c in chunks[cid]),
                       "rss_ceiling_mb": t3c.RSS_CEILING_MB[cid],
                       "within_ceiling": max(c["peak_rss_mb"] for c in chunks[cid]) <=
                       t3c.RSS_CEILING_MB[cid], "failed_limit": limit, "chunks": chunks[cid]}
                 for cid in SCORED}
    payload = {
        "schema": SCHEMA_SCORES, "task_id": TASK_ID, "authority": AUTHORITY,
        "eval_contract_id": EVAL_CONTRACT_ID, "platform_lineage": t3c.PLATFORM_LINEAGE,
        "methodology_sha256": msha, "freeze_sha256": freeze["freeze_sha256"],
        "smoke_preflight": {"verdict": preflight["verdict"], "candidates": {
            cid: {"reference": preflight["candidates"][cid]["reference"],
                  "comparison": preflight["candidates"][cid]["comparison"],
                  "peak_rss_mb": preflight["candidates"][cid]["peak_rss_mb"]} for cid in SCORED}},
        "eval_contract": {"image": t3c.MAC_IMAGE, "image_id": t3c.MAC_IMAGE_ID,
                          "resource_flags": mp.RESOURCE_FLAGS,
                          "worker": "r19_t2_mac_pilot._worker (sealed, unchanged)",
                          "cache_mount": f"{PROFILE}:{t2.CONTAINER_CACHE}:ro", "chunk_size": CHUNK},
        "corvi": {"status": t2.NOT_RUNNABLE, "error_code": t3c.CORVI_CODE,
                  "container_launched": False},
        "execution": execution, "cases": cases,
        "scored_splits": [DEV], "r19_val_test_scored": 0, "r18_val_locked_test_loaded": False}
    payload["scores_sha256"] = t2.canonical_sha256(payload, key="scores_sha256")
    publish(SCORES_NAME, payload, seals, out)
    return payload


# --- analyze (pure) ---------------------------------------------------------------------------------

def ok_score(entry):
    return entry["video_score"] if entry["status"] == SUCCESS else None


def stats(values):
    d = t4.describe(values)
    if values:
        d["max_abs"] = float(np.max(np.abs(values)))
    return d


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0]) if len(x) >= 3 and len(set(x)) > 1 and len(set(y)) > 1 \
        else None


def paired_rows(originals, derived, det, truth):
    """(parent, orig score, derived score, cluster) for SUCCESS pairs of one profile."""
    rows = []
    for c in derived:
        if c["ground_truth"] != truth:
            continue
        o = originals[c["parent_sha256"]]
        a, b = ok_score(o["detectors"][det]), ok_score(c["detectors"][det])
        if a is not None and b is not None:
            rows.append({"parent": c["parent_sha256"], "orig": a, "new": b,
                         "cluster": o["source_cluster_id"]})
    return rows


def assert_one_per_parent(cases):
    n = Counter(c["parent_sha256"] for c in cases)
    if any(v > 1 for v in n.values()):
        raise Refusal("more than one derivative of the same parent in one calculation")


def paired_block(rows, det, kind):
    th = REFERENCE_THRESHOLDS[det]
    d = [r["new"] - r["orig"] for r in rows]
    out = {"pairs": len(rows), "delta": stats(d),
           "spearman_orig_vs_new": spearman([r["orig"] for r in rows], [r["new"] for r in rows])}
    for k, t in th.items():
        before = sum(r["orig"] >= t for r in rows)
        after = sum(r["new"] >= t for r in rows)
        key = "false_positives" if kind == "REAL" else "true_positives"
        out[f"{key}_at_{k}"] = {"threshold": t, "original": before, "transformed": after,
                                "change": after - before}
        if kind == "AI":
            out[f"recall_at_{k}"] = {"original": before / len(rows) if rows else None,
                                     "transformed": after / len(rows) if rows else None}
    return out


def cohort_metrics(ai, real, ai_cl, real_cl, det):
    """AUROC/AUPRC with cluster-bootstrap CI, cohort-own and fixed-threshold TPR."""
    rows = [{"score": s, "y": 1, "cluster": c} for s, c in zip(ai, ai_cl)] + \
           [{"score": s, "y": 0, "cluster": c} for s, c in zip(real, real_cl)]
    disc = t4.discrimination(rows, det)
    boot = disc.get("bootstrap") or {}
    iv = (boot.get("intervals") or {}).get("auroc")
    out = {"usable_ai": len(ai), "usable_real": len(real), "auroc": disc["auroc"],
           "auprc": disc["auprc"], "auroc_ci": iv, "auprc_ci": (boot.get("intervals") or {}).get(
               "auprc"), "valid_replicates": boot.get("valid_replicate_count", 0),
           "median_ai": float(np.median(ai)) if ai else None,
           "median_real": float(np.median(real)) if real else None}
    if ai and real:
        out["cohort_own_fpr_points"] = [t4.fixed_fpr_point(ai, real, a) for a in t4.TARGET_FPRS]
        out["at_reference_thresholds"] = {k: t4.fixed_threshold_point(ai, real, t)
                                          for k, t in REFERENCE_THRESHOLDS[det].items()}
    return out


def tpr_le1(cm):
    pts = cm.get("cohort_own_fpr_points") or []
    p = next((p for p in pts if p["target_fpr"] == 0.01), None)
    return p["tpr_at_achievable_fpr"] if p else 0.0


def paired_delta_auroc(m0, mk):
    """dAUROC (Mk - M0) on common parents; bootstrap resamples the same parent clusters."""
    common = sorted(set(m0) & set(mk))
    y = np.array([m0[p]["y"] for p in common], int)
    a = np.array([m0[p]["score"] for p in common], float)
    b = np.array([mk[p]["score"] for p in common], float)
    cl = [m0[p]["cluster"] for p in common]
    if not common or y.min() == y.max():
        return {"common_parents": len(common), "delta_auroc": None, "ci": None}

    def stat(idx):
        ya = y[idx]
        x, z = t4.auroc(b[idx][ya == 1], b[idx][ya == 0]), t4.auroc(a[idx][ya == 1], a[idx][ya == 0])
        return {"d": None if x is None or z is None else x - z}
    boot = t4.bootstrap(y, cl, stat)
    return {"common_parents": len(common),
            "delta_auroc": t4.auroc(b[y == 1], b[y == 0]) - t4.auroc(a[y == 1], a[y == 0]),
            "ci": boot["intervals"].get("d"), "valid_replicates": boot["valid_replicate_count"]}


def block_a(cases, originals, det):
    out = {"caveat": CONFOUND_CAVEAT, "profiles": {}, "cohorts": {}}
    m0_ai = [(s, c["source_cluster_id"]) for s, c in originals.items()
             if c["ground_truth"] == AI and ok_score(c["detectors"][det]) is not None]
    m0_re = [(s, c["source_cluster_id"]) for s, c in originals.items()
             if c["ground_truth"] == REAL and ok_score(c["detectors"][det]) is not None]
    sc = lambda s: ok_score(originals[s]["detectors"][det])  # noqa: E731
    out["cohorts"]["M0"] = cohort_metrics([sc(s) for s, _ in m0_ai], [sc(s) for s, _ in m0_re],
                                          [c for _, c in m0_ai], [c for _, c in m0_re], det)
    out["cohorts"]["M0"]["parents"] = {"ai": DEV_AI, "real": DEV_REAL}
    m0_map = {s: {"y": int(originals[s]["ground_truth"] == AI), "score": sc(s),
                  "cluster": originals[s]["source_cluster_id"]} for s, _ in m0_ai + m0_re}
    for p in FMT_PROFILES + HN_PROFILES:
        sub = [c for c in cases if c["transform_profile_id"] == p]
        assert_one_per_parent(sub)
        entry = {"family": PROFILES[p]["family"], "admitted_derivatives": len(sub),
                 "real": paired_block(paired_rows(originals, sub, det, REAL), det, "REAL")}
        if PROFILES[p]["family"] == "FMT":
            entry["ai"] = paired_block(paired_rows(originals, sub, det, AI), det, "AI")
            ok = [c for c in sub if ok_score(c["detectors"][det]) is not None]
            ai = [c for c in ok if c["ground_truth"] == AI]
            re = [c for c in ok if c["ground_truth"] == REAL]
            cm = cohort_metrics([ok_score(c["detectors"][det]) for c in ai],
                                [ok_score(c["detectors"][det]) for c in re],
                                [c["source_cluster_id"] for c in ai],
                                [c["source_cluster_id"] for c in re], det)
            cm["delta_vs_m0"] = paired_delta_auroc(
                m0_map, {c["parent_sha256"]: {"y": int(c["ground_truth"] == AI),
                                              "score": ok_score(c["detectors"][det]),
                                              "cluster": c["source_cluster_id"]} for c in ok})
            cm["profile_id"] = p
            out["cohorts"][PROFILES[p]["cohort"]] = cm
        out["profiles"][p] = entry
    return out


def dim1_inputs(a):
    m0 = a["cohorts"]["M0"]
    gap = (m0["median_ai"] - m0["median_real"]) if m0["median_ai"] is not None else None
    cohorts = {}
    for k, c in a["cohorts"].items():
        prof = c.get("profile_id")
        pa = a["profiles"][prof] if prof else None
        cohorts[k] = {"usable_ai": c["usable_ai"], "usable_real": c["usable_real"],
                      "valid_replicates": c["valid_replicates"],
                      "ci_low": c["auroc_ci"][0] if c["auroc_ci"] else None,
                      "tpr_le1": tpr_le1(c),
                      "median_delta_ai": (pa["ai"]["delta"].get("median") or 0.0) if pa else 0.0,
                      "median_delta_real": (pa["real"]["delta"].get("median") or 0.0) if pa
                      else 0.0}
    return {"m0_gap": gap, "cohorts": cohorts}


def block_b(cases, originals, det):
    ext = [c for c in cases if c["cohort"] == "R19-EXT-AI-DEV"]
    ok = [c for c in ext if ok_score(c["detectors"][det]) is not None]
    real = [(ok_score(c["detectors"][det]), c["source_cluster_id"]) for c in originals.values()
            if c["ground_truth"] == REAL and ok_score(c["detectors"][det]) is not None]
    ai = [ok_score(c["detectors"][det]) for c in ok]
    cm = cohort_metrics(ai, [s for s, _ in real], [c["source_cluster_id"] for c in ok],
                        [c for _, c in real], det)
    th = REFERENCE_THRESHOLDS[det]
    by = defaultdict(list)
    for c in ok:
        by[c["generator_family"]].append(ok_score(c["detectors"][det]))
    return {"total": len(ext), "n_ext": len(ok), "k_ext": len({c["source_cluster_id"] for c in ok}),
            "source_groups": sorted({c["source_cluster_id"] for c in ok}),
            "vs_r18_dev_real": cm,
            "recall": {k: (sum(s >= t for s in ai) / len(ai) if ai else None)
                       for k, t in th.items()},
            "per_generator": {g: {"n": len(v), "distribution": t4.describe(v),
                                  "recall": {k: sum(s >= t for s in v) / len(v)
                                             for k, t in th.items()}}
                              for g, v in sorted(by.items())},
            "grouping": methodology_body()["external_ai"]["source_grouping"]}


def domain_stats(scores, det):
    th = REFERENCE_THRESHOLDS[det]
    if not scores:
        return {"n": 0, "median": None, "max": None, "flag_rate": None}
    return {"n": len(scores), "median": float(np.median(scores)), "max": float(np.max(scores)),
            "flag_rate": sum(s >= th["t3_0fp"] for s in scores) / len(scores),
            "flag_rate_le5pct": sum(s >= th["t3_le5pct_fpr"] for s in scores) / len(scores),
            "distribution": t4.describe(scores)}


def block_c(cases, originals, det):
    out = {"primary_binary": {}, "stress_track": {}, "diagnostic_stand_in": {},
           "excluded_from_binary": []}
    ref = [ok_score(c["detectors"][det]) for c in originals.values()
           if c["ground_truth"] == REAL and ok_score(c["detectors"][det]) is not None]
    out["reference_r18_dev_real"] = domain_stats(ref, det)
    for p in HN_PROFILES:
        sub = [c for c in cases if c["transform_profile_id"] == p]
        assert_one_per_parent(sub)
        s = [ok_score(c["detectors"][det]) for c in sub if ok_score(c["detectors"][det]) is not None]
        e = dict(domain_stats(s, det), total=len(sub), post_processing_class=PROFILES[p]["post"])
        if det == PRIMARY:
            e["outcome"] = classify_dim3(e)
        elig = {c["binary_eval_eligibility"] for c in sub} or {
            eligibility(CAMERA, PROFILES[p]["post"])}
        if PROFILES[p].get("diagnostic_stand_in"):
            out["diagnostic_stand_in"][p] = dict(e, label=STANDIN_LABEL)
        elif elig == {PRIMARY_BIN}:
            out["primary_binary"][p] = e
        elif elig == {STRESS}:
            out["stress_track"][p] = e
        else:
            raise Refusal(f"{p}: mixed or excluded eligibility {elig}")
    out["excluded_from_binary"] = [c["sha256"] for c in cases
                                   if c["binary_eval_eligibility"] == EXCLUDED]
    if det == PRIMARY:
        out["rollup"] = {
            PRIMARY_BIN: rollup([e["outcome"] for e in out["primary_binary"].values()]),
            STRESS: rollup([e["outcome"] for e in out["stress_track"].values()])}
    return out


def analyze(scores, freeze, t3_scores, diagnose):
    if scores.get("schema") != SCHEMA_SCORES or scores.get("eval_contract_id") != EVAL_CONTRACT_ID:
        raise Refusal("not R19-T4 DEV scores under r19-mac-cpu-eval-v1")
    if scores["freeze_sha256"] != freeze["freeze_sha256"] or \
            scores["methodology_sha256"] != freeze["methodology_sha256"]:
        raise Refusal("scores, freeze and methodology seals do not chain")
    want = {r["sha256"] for r in freeze["records"] if r["scoring_state"] == "TO_SCORE_DEV"}
    if {c["sha256"] for c in scores["cases"]} != want or any(
            c["split"] != DEV for c in scores["cases"]):
        raise Refusal("scores are not exactly the frozen R19 DEV records")
    originals = {c["sha256"]: c for c in t3_scores["cases"]}
    cases = sorted(scores["cases"], key=lambda c: c["sha256"])
    per = {}
    for det in SCORED:
        per[det] = {"role": "primary_classification" if det == PRIMARY else
                    "descriptive_secondary", "reference_thresholds": REFERENCE_THRESHOLDS[det],
                    "block_a_format_confound": block_a(cases, originals, det),
                    "block_b_non_rapidata_ai": block_b(cases, originals, det),
                    "block_c_hard_negative_real": block_c(cases, originals, det),
                    "census": {cid_status: n for cid_status, n in sorted(Counter(
                        c["detectors"][det]["status"] for c in cases).items())}}
    p = per[PRIMARY]
    d1in = dim1_inputs(p["block_a_format_confound"])
    d1 = classify_dim1(d1in)
    b = p["block_b_non_rapidata_ai"]
    ci = b["vs_r18_dev_real"]["auroc_ci"]
    d2in = {"n_ext": b["n_ext"], "k_ext": b["k_ext"], "ci_low": ci[0] if ci else None,
            "recall_t3_0fp": b["recall"]["t3_0fp"]}
    d2 = classify_dim2(d2in)
    c = p["block_c_hard_negative_real"]
    d3 = {"per_domain": {k: e["outcome"] for grp in ("primary_binary", "stress_track",
                                                    "diagnostic_stand_in")
                         for k, e in c[grp].items()}, "rollup": c["rollup"]}
    d4 = classify_dim4(freeze["leakage_audit"]["status"], d1, d2,
                       [e["outcome"] for e in c["primary_binary"].values()])
    payload = {
        "schema": SCHEMA_METRICS, "task_id": TASK_ID, "authority": AUTHORITY,
        "eval_contract_id": EVAL_CONTRACT_ID, "platform_lineage": t3c.PLATFORM_LINEAGE,
        "methodology_sha256": freeze["methodology_sha256"],
        "freeze_sha256": freeze["freeze_sha256"], "scores_sha256": scores["scores_sha256"],
        "r19_t3_scores_sha256": t3_scores["scores_sha256"],
        "evaluation_stage": "EXPLORATORY_DEV_VALIDATION", "boundary_nature": EXPL,
        "no_automatic_authorization": NOT_AUTHORIZED, "confound_caveat": CONFOUND_CAVEAT,
        "candidates": per,
        "block_d": {"top10_real_fp_diagnostic": diagnose,
                    "outcome_classification": {
                        "evaluated_on": PRIMARY, "boundary_nature": EXPL,
                        "FORMAT_CONFOUND_OUTCOME": {"category": d1, "inputs": d1in},
                        "NON_RAPIDATA_AI_OUTCOME": {"category": d2, "inputs": d2in},
                        "HARD_NEGATIVE_REAL_OUTCOME": d3,
                        "R19_T5_EVIDENCE_SUFFICIENCY": {
                            "category": d4, "leakage_status": freeze["leakage_audit"]["status"]},
                        "no_automatic_authorization": NOT_AUTHORIZED}},
        "partition_isolation": {"scored_splits": [DEV], "r19_val_test_scored": 0,
                                "r18_val_locked_test_loaded": False},
    }
    payload["metrics_sha256"] = t2.canonical_sha256(payload, key="metrics_sha256")
    return payload


def run_analyze(seals=SEALS, work=WORK, out=None):
    verify_methodology()
    freeze = load_freeze(seals)
    _, scores = load_sealed(SCORES_NAME, seals)
    diag = read_json(Path(work) / "diagnose_fp.json")
    if diag is None:
        raise Refusal("diagnose-fp has not run")
    m = analyze(scores, freeze, r19_t3_scores(), diag)
    check = publish(METRICS_NAME, m, seals, out)
    return m, check


# --- report ---------------------------------------------------------------------------------------

_f, table = t3c._f, t3c.table


def _ci(iv):
    return f"[{_f(iv[0])}, {_f(iv[1])}]" if iv else "—"


def render_report(m, s, f, pub, git):
    L = []
    a = L.append
    oc = m["block_d"]["outcome_classification"]
    a("# R19-T4 — Hard-Negative REAL Expansion & Format-Confound Validation (DEV only)\n")
    a(f"Git `{git}`. Contract `{EVAL_CONTRACT_ID}`. Methodology `{m['methodology_sha256']}` "
      "(sealed before any intake, transformation or scoring).\n")
    a(f"**Boundary nature: `{EXPL}`.** {NOT_AUTHORIZED}\n")
    a(f"**Confound caveat (Fix 2).** {CONFOUND_CAVEAT}\n")
    a("## Preregistered outcome classification (CLIPDET, first matching rule wins)\n")
    L += table(["dimension", "category"], [
        ["FORMAT_CONFOUND_OUTCOME", f"**{oc['FORMAT_CONFOUND_OUTCOME']['category']}**"],
        ["NON_RAPIDATA_AI_OUTCOME", f"**{oc['NON_RAPIDATA_AI_OUTCOME']['category']}**"],
        ["HARD_NEGATIVE_REAL_OUTCOME (primary rollup)",
         f"**{oc['HARD_NEGATIVE_REAL_OUTCOME']['rollup'][PRIMARY_BIN]}**"],
        ["HARD_NEGATIVE_REAL_OUTCOME (stress rollup)",
         f"**{oc['HARD_NEGATIVE_REAL_OUTCOME']['rollup'][STRESS]}**"],
        ["R19_T5_EVIDENCE_SUFFICIENCY", f"**{oc['R19_T5_EVIDENCE_SUFFICIENCY']['category']}**"]])
    d1 = oc["FORMAT_CONFOUND_OUTCOME"]["inputs"]
    a(f"\nDimension 1 inputs: M0 median gap {_f(d1['m0_gap'])}; per cohort usable AI/REAL, "
      "CI low, TPR@<=1%, median dAI / dREAL:\n")
    L += table(["cohort", "AI", "REAL", "valid reps", "AUROC CI low", "TPR@<=1%", "median dAI",
                "median dREAL"], [[k, c["usable_ai"], c["usable_real"], c["valid_replicates"],
                                    _f(c["ci_low"]), _f(c["tpr_le1"]), _f(c["median_delta_ai"]),
                                    _f(c["median_delta_real"])] for k, c in d1["cohorts"].items()])
    d2 = oc["NON_RAPIDATA_AI_OUTCOME"]["inputs"]
    a(f"\nDimension 2 inputs: N_ext {d2['n_ext']}, K_ext {d2['k_ext']} (provider groups in DEV), "
      f"AUROC CI low {_f(d2['ci_low'])}, recall at 0.777513 {_f(d2['recall_t3_0fp'])}.\n")
    a("## Seals\n")
    L += table(["artifact", "original seal", "original file sha256", "publication_sha256"], [
        [n, f"`{pub[n]['original_seal']}`", f"`{pub[n]['original_file_sha256']}`",
         f"`{pub[n]['publication_sha256']}`"] for n in (FREEZE_NAME, SCORES_NAME, METRICS_NAME)])
    a("\nOriginals sealed first in `~/deepguard-private-archive/r19-t4-original-seals/` "
      "(0700/0600, SHA256SUMS); publication copies verified lossless with 0 residual local paths, "
      "private IPs or emails.\n")
    a("## Dataset `r19_eval_v1` (Fix 1) and leakage audit (Fix 3 / Fix 5)\n")
    L += table(["cohort", "domain", "truth", "eligibility", "count"],
               [[p["cohort"], p["domain"], p["ground_truth"], p["eligibility"], p["count"]]
                for p in f["partition_summary"]])
    la = f["leakage_audit"]["summary"]
    a(f"\nLeakage audit **{f['leakage_audit']['status']}**: {la['r19_candidates']} R19 candidates, "
      f"{la['r19_quarantined']} quarantined for unresolved cross-split dHash matches "
      f"({la['cross_split_perceptual_matches_before']} pairs; by other side "
      f"{la['matches_by_other']}; buckets {la['distance_buckets']}), {la['r19_admitted']} "
      f"admitted. After quarantine: overlaps {la['cross_split_overlap_after']}, perceptual "
      f"matches {la['cross_split_perceptual_matches_after']}. R18 subjects "
      f"{la['r18_subjects']}; R19 subjects {la['r19_subjects']} (null never joined, never "
      "evidence of independence). R18 VAL / LOCKED_TEST media opened: 0.\n")
    info = Counter(mm["parent_r18_t3_adjudication_info_only"] for mm in f["leakage_audit"]["matches"]
                   if mm["other_origin"] == "R18")
    a(f"Frozen R18-T3 state of the parent pair for each quarantined R18 match (information only, "
      f"no exemption): {dict(info)}.\n")
    qc = Counter((q["cohort"], q["domain"], q["ground_truth"]) for q in f["quarantined"])
    if qc:
        L += table(["cohort", "domain", "truth", "quarantined"],
                   [[c, d, g, n] for (c, d, g), n in sorted(qc.items())])
    a(f"\nExternal provider-group split: {f['external_split']}. Admission-gate failures: "
      f"{len(f['admission_gate_failures'])}.\n")
    a("## Smoke preflight\n")
    L += table(["candidate", "reference", "max_abs_diff", "bit-identical"], [
        [cid, e["reference"], e["comparison"]["max_abs_diff"], e["comparison"]["bit_identical"]]
        for cid, e in s["smoke_preflight"]["candidates"].items()])
    a(f"\nVerdict **{s['smoke_preflight']['verdict']}** before any R19-T4 DEV clip was scored.\n")
    L += table(["candidate", "containers", "peak RSS MB", "ceiling", "status counts"], [
        [cid, e["containers"], e["peak_rss_mb"], e["rss_ceiling_mb"],
         m["candidates"][cid]["census"]] for cid, e in s["execution"].items()])
    a(f"\n`{CORVI}`: NOT_RUNNABLE ({t3c.CORVI_CODE}), not launched.\n")
    for det in SCORED:
        pc = m["candidates"][det]
        A = pc["block_a_format_confound"]
        a(f"## {det} ({pc['role']}) — Block A: format confound\n")
        a("(a) paired REAL and (b) paired AI deltas (transformed - original):\n")
        rows = []
        for p, e in A["profiles"].items():
            for kind in ("real", "ai"):
                if kind not in e:
                    continue
                d = e[kind]["delta"]
                fp = e[kind].get("false_positives_at_t3_0fp") or e[kind].get(
                    "true_positives_at_t3_0fp")
                fp5 = e[kind].get("false_positives_at_t3_le5pct_fpr") or e[kind].get(
                    "true_positives_at_t3_le5pct_fpr")
                rows.append([p, kind.upper(), e[kind]["pairs"], _f(d.get("mean")),
                             _f(d.get("median")), _f(d.get("iqr")), _f(d.get("min")),
                             _f(d.get("max")), _f(d.get("max_abs")),
                             _f(e[kind]["spearman_orig_vs_new"]),
                             f"{fp['original']}→{fp['transformed']}",
                             f"{fp5['original']}→{fp5['transformed']}"])
        L += table(["profile", "class", "pairs", "mean Δ", "median Δ", "IQR", "min", "max",
                    "max|Δ|", "Spearman", "≥T0fp (FP or TP)", "≥T5% (FP or TP)"], rows)
        a("\n(c) matched cohorts:\n")
        rows = []
        for k, c in A["cohorts"].items():
            own = {p["target_fpr"]: p["tpr_at_achievable_fpr"] for p in
                   c.get("cohort_own_fpr_points") or []}
            ref = c.get("at_reference_thresholds") or {}
            dv = c.get("delta_vs_m0") or {}
            rows.append([k, c["usable_ai"], c["usable_real"], _f(c["auroc"]), _ci(c["auroc_ci"]),
                         _f(c["auprc"]), _f(dv.get("delta_auroc")), _ci(dv.get("ci")),
                         _f(own.get(0.0)), _f(own.get(0.01)), _f(own.get(0.05)),
                         _f((ref.get("t3_0fp") or {}).get("empirical_tpr")),
                         _f((ref.get("t3_0fp") or {}).get("empirical_fpr"))])
        L += table(["cohort", "AI", "REAL", "AUROC", "95% CI", "AUPRC", "ΔAUROC vs M0", "95% CI",
                    "TPR@0", "@0.01", "@0.05", "TPR@T0fp", "FPR@T0fp"], rows)
        B = pc["block_b_non_rapidata_ai"]
        a(f"\n### Block B: non-Rapidata AI (NFI, provider-grouped)\n")
        v = B["vs_r18_dev_real"]
        a(f"N_ext {B['n_ext']} / {B['total']}, K_ext {B['k_ext']} {B['source_groups']}; AUROC vs "
          f"R18-DEV REAL {_f(v['auroc'])} {_ci(v['auroc_ci'])}; recall {B['recall']}.\n")
        L += table(["generator", "n", "median", "min", "max", "recall@T0fp", "recall@T5%"], [
            [g, e["n"], _f(e["distribution"].get("median")), _f(e["distribution"].get("min")),
             _f(e["distribution"].get("max")), _f(e["recall"]["t3_0fp"]),
             _f(e["recall"]["t3_le5pct_fpr"])] for g, e in B["per_generator"].items()])
        C = pc["block_c_hard_negative_real"]
        a("\n### Block C: hard-negative REAL domains (Fix 1 separation)\n")
        rows = []
        r0 = C["reference_r18_dev_real"]
        rows.append(["reference: R18-DEV REAL originals", "—", r0["n"], _f(r0["median"]),
                     _f(r0["max"]), _f(r0["flag_rate"]), _f(r0.get("flag_rate_le5pct")), "—"])
        for grp in ("primary_binary", "stress_track", "diagnostic_stand_in"):
            for p, e in C[grp].items():
                rows.append([p, grp, f"{e['n']}/{e['total']}", _f(e["median"]), _f(e["max"]),
                             _f(e["flag_rate"]), _f(e.get("flag_rate_le5pct")),
                             e.get("outcome", "—")])
        L += table(["domain", "track", "N", "median", "max", "flag@T0fp", "flag@T5%", "outcome"],
                   rows)
        if "rollup" in C:
            a(f"\nRollups: {C['rollup']}. Diagnostic stand-in excluded from rollups. "
              f"{STANDIN_LABEL}\n")
    diag = m["block_d"]["top10_real_fp_diagnostic"]
    a("## Block D: top-10 R18-DEV REAL outliers (descriptive, no re-scoring)\n")
    L += table(["sha256", "CLIPDET", "collection", "peak frame", "spike", "+frames", "bpp",
                "crop keep", "primary", "secondary"], [
        [f"`{t['sha256'][:12]}`", _f(t["clipdet_score"], 4), t["source_collection_id"],
         t["llr_trajectory"]["peak_frame"], _f(t["llr_trajectory"]["spike_max_minus_median"]),
         t["llr_trajectory"]["positive_frames"], _f(t["features"]["bits_per_pixel"], 4),
         _f(t["features"]["crop_area_retention"]), t["primary_indicator"],
         t["secondary_indicator"] or "—"] for t in diag["top10"]])
    a("\n## STOP\n")
    a("No commit, no push, no R19-T5. Awaiting Architect FINAL PASS and the post-T4 review.")
    return "\n".join(L) + "\n"


def report(seals=SEALS, out=REPORT):
    pub, loaded = {}, {}
    for name in (FREEZE_NAME, SCORES_NAME, METRICS_NAME):
        raw, loaded[name] = load_sealed(name, seals)
        pub[name] = t3c.verify_publication(raw, json.loads(PUBLISHED[name].read_text()),
                                           SEAL_KEY[name])
    git = mp._run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
    Path(out).write_text(render_report(loaded[METRICS_NAME], loaded[SCORES_NAME],
                                       loaded[FREEZE_NAME], pub, git))
    return out


# --- CLI --------------------------------------------------------------------------------------------

def cmd_build(args):
    stage = args.stage
    if stage == "sources":
        s = author_sources()
        print(f"sources: {len(s['approved_external']['entries'])} external entries")
    elif stage == "derive":
        print(json.dumps(derive(), indent=1))
    elif stage == "fetch":
        print(f"fetched {len(fetch_ext())} verified clips")
    elif stage == "sheets":
        print("\n".join(sheets()))
    elif stage == "descriptors":
        d = descriptors()
        print({k: len(v["descriptors"]) for k, v in d.items()})
    elif stage == "freeze":
        f, check = freeze_dataset()
        print(f"freeze sealed {f['freeze_sha256']}; publication {check['publication_sha256']}; "
              f"leakage {f['leakage_audit']['status']}")


def build_parser():
    p = argparse.ArgumentParser(prog="r19_t4_expand_and_validate",
                                description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    simple = {
        "freeze-methodology": lambda a: print(f"methodology_sha256 {freeze_methodology()}"),
        "verify-preflight": lambda a: print(json.dumps(
            {k: v for k, v in verify_preflight().items() if k != "seals"}, indent=1)),
        "diagnose-fp": lambda a: print(json.dumps(
            [(t["sha256"][:12], t["primary_indicator"], t["secondary_indicator"])
             for t in diagnose_fp()["top10"]], indent=1)),
        "smoke-preflight": lambda a: print(f"smoke preflight {smoke_preflight()['verdict']}"),
        "score-dev": lambda a: print(f"scores sealed {score_dev()['scores_sha256']}"),
        "analyze": lambda a: print(f"metrics sealed {run_analyze()[0]['metrics_sha256']}"),
        "report": lambda a: print(f"wrote {Path(report()).relative_to(REPO)}"),
    }
    for name, fn in simple.items():
        sub.add_parser(name).set_defaults(fn=fn)
    b = sub.add_parser("build-dataset")
    b.add_argument("--stage", required=True,
                   choices=["sources", "derive", "fetch", "sheets", "descriptors", "freeze"])
    b.set_defaults(fn=cmd_build)
    for name, fn, arg in (("_transform", worker_transform, "--jobs"),
                          ("_descriptors", worker_descriptors, "--clips"),
                          ("_diagnose", worker_diagnose, "--clips"),
                          ("_sheets", worker_sheets, "--clips")):
        s = sub.add_parser(name)
        s.add_argument(arg, required=True, dest="value")
        s.set_defaults(fn=lambda a, fn=fn: fn(a.value))
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except (Refusal, t3c.Refusal, t2.Refusal, t2.PartitionViolationError,
            t4.PartitionViolationError, t1.IntegrityError, t4.Refusal) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""R19-T2: evaluation-only integration and engineering smoke gate for the three admitted detectors.

    python3 -m scripts.eval.r19_t2_integrate verify-pins
    python3 -m scripts.eval.r19_t2_integrate prepare-weights   # network allowed, no clip is scored
    python3 -m scripts.eval.r19_t2_integrate smoke             # docker run --rm --network none
    python3 -m scripts.eval.r19_t2_integrate report
    python3 -m scripts.eval.r19_t2_integrate all               # the four above, in order

Applies `r19_t2_implementation_plan.md` (Rev 2, Architect Fixes 1-3) under the binding pins of
`r19_t1_candidate_shortlist.json` (`t2_reproducibility_requirements`, ruling R4) and decides
nothing beyond them.

**Only the three admitted candidates.** CAND_D3_XCLIP16, CAND_CLIPDET_LATENT10K_PLUS and
CAND_CORVI2023_RES50NODOWN. Any other id (REF_NVIDIA_SVD, CAND_WAVEREP_DINOV2_G4, unknown) is
refused before anything runs. Only DEV is ever loaded: `load_partition` refuses VAL and
LOCKED_TEST before the freeze is opened.

**Two phases (Fix 2).** `prepare-weights` may use the network: it clones the pinned commits and
downloads the pinned weight files into ~/deepguard-r19-cache (outside the git tree), verifies
every commit, revision and SHA-256, builds the evaluation-only image deepguard-r19-eval:local and
seals the frozen protocols into `specs/r19_t2_integration_manifest.json` before any clip is
scored. `smoke` scores only inside `docker run --rm --network none` with read-only mounts and
HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1; the worker refuses to score (NETWORK_NOT_ISOLATED)
unless /sys/class/net holds only `lo` and an outbound connect fails.

**Upstream code, verbatim.** The adapters import the pinned upstream modules from the cache and
replace only what R4 forbids: D3's random 3 s window and JPEG frames (-> fixed 0-3 s window, 8 fps,
lossless PNG) and its unpinned `from_pretrained("microsoft/xclip-base-patch16")` (-> the verified
local snapshot); clipdet's unpinned `hf_hub_download` (-> a resolver that returns only the verified
local file for the one pinned (repo, file) and refuses anything else).

**Four states (Fix 3).** SUCCESS / NOT_APPLICABLE (valid clip, input prerequisite not met) /
FAILED (eligible clip, runtime error) / NOT_RUNNABLE (pin, artifact, environment or isolation
defect; never a substitution). `eligible_for_t3` iff not_runnable == 0 and failed == 0 and
success >= 1.

**Engineering smoke only (D4).** Three DEV clips chosen by metadata before any detector runs.
Repeat-run determinism, VRAM, runtime and a DEV budget projection are recorded. No AUROC, AUPRC,
ROC, TPR/FPR, separation, ranking, threshold or candidate drop is computed from smoke scores.
"""

import argparse
import errno
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t2_integrate` from the repo root
    sys.path.insert(0, str(_SCRIPTS))

from eval import r18_t3_freeze_split as t3  # noqa: E402
from eval import r19_t1_admit as t1  # noqa: E402

REPO = t1.REPO
SPECS = REPO / "scripts/eval/specs"
BASELINES = REPO / "scripts/eval/baselines"
FREEZE = SPECS / "r18_t3_freeze.json"
SHORTLIST = t1.SHORTLIST
MANIFEST = SPECS / "r19_t2_integration_manifest.json"
SMOKE = BASELINES / "r19_t2_smoke_results.json"
REPORT = REPO / "docs/ai/r19_t2_integration_smoke_report.md"
CACHE = Path.home() / "deepguard-r19-cache"
CORPUS = Path.home() / "deepguard-corpus"

TASK_ID = "R19-T2"
AUTHORITY = ("r19_t2_implementation_plan.md (Rev 2, Architect Fixes 1-3) + "
             "r19_t1_candidate_shortlist.json t2_reproducibility_requirements (ruling R4)")
SCHEMA_MANIFEST = "r19-t2-integration-manifest-1"
SCHEMA_SMOKE = "r19-t2-smoke-results-1"
SHORTLIST_SHA256 = "ecc68a5d56e15a39488718b92a1dfd1935d5b5e2dc9bbc161c8a702e471be3cb"
RULESET = t1.RULESET

D3, CLIPDET, CORVI = "CAND_D3_XCLIP16", "CAND_CLIPDET_LATENT10K_PLUS", "CAND_CORVI2023_RES50NODOWN"
ADMITTED = (D3, CLIPDET, CORVI)
FAMILY = {D3: "TEMPORAL_CONSISTENCY_MOTION", CLIPDET: "VIT_DINO_REPRESENTATION",
          CORVI: "SPATIAL_FREQUENCY_DIFFUSION"}
DEVICE = {D3: "cuda:0", CLIPDET: "cuda:0", CORVI: "cpu"}
EXPLICITLY_REFUSED = ("REF_NVIDIA_SVD", "CAND_WAVEREP_DINOV2_G4")

SUCCESS, NOT_APPLICABLE, FAILED, NOT_RUNNABLE = "SUCCESS", "NOT_APPLICABLE", "FAILED", "NOT_RUNNABLE"
STATUSES = (SUCCESS, NOT_APPLICABLE, FAILED, NOT_RUNNABLE)
# error codes
TOO_FEW_FRAMES = "TOO_FEW_FRAMES_FOR_D3_WINDOW"
DECODE_ERROR = "FFMPEG_DECODE_ERROR"
CUDA_OOM = "CUDA_OOM"
NON_FINITE = "NON_FINITE_SCORE"
RUNTIME_EXCEPTION = "RUNTIME_EXCEPTION"
PIN_SHA256 = "PIN_MISMATCH_SHA256"
PIN_COMMIT = "PIN_MISMATCH_COMMIT"
PIN_REVISION = "PIN_MISMATCH_REVISION"
MISSING_ARTIFACT = "MISSING_WEIGHT_ARTIFACT"
NETWORK_NOT_ISOLATED = "NETWORK_NOT_ISOLATED"
PROTOCOL_MISMATCH = "PIN_MISMATCH_PROTOCOL"
ENVIRONMENT = "ENVIRONMENT_DEPENDENCY_UNAVAILABLE"
CUDA_UNAVAILABLE = "CUDA_UNAVAILABLE"
MODEL_CONSTRUCTION = "MODEL_CONSTRUCTION_ERROR"
WORKER_ERROR = "WORKER_CONTAINER_ERROR"

VRAM_LIMIT_MB = 5500.0
DEV_CASES = 155
CPU_THREADS = 8  # fixed, so CPU reductions are identical across repeat runs and in T3

FORBIDDEN_METRIC_KEYS = ("auroc", "auprc", "roc", "tpr", "fpr", "rank", "threshold", "separation",
                         "precision", "recall", "accuracy")


class Refusal(t1.Refusal):
    """A stop condition: nothing is written."""


class PartitionViolationError(Exception):
    """R19-T2 asked for a split other than DEV."""


class NotRunnable(Exception):
    """A candidate-level pin, artifact, environment or isolation defect (never substituted)."""

    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


class ClipFailure(Exception):
    """An unexpected runtime error on one eligible clip."""

    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


class ClipNotApplicable(Exception):
    """A valid clip that does not meet the detector's input prerequisite."""

    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def require_admitted(candidate_id):
    if candidate_id not in ADMITTED:
        why = ("not admitted by R19-T1" if candidate_id not in EXPLICITLY_REFUSED else
               "explicitly excluded (R19-T1: supplemental reference / REJECTED_UNUSABLE)")
        raise Refusal(f"S3: candidate {candidate_id!r} is {why}; only {', '.join(ADMITTED)}")
    return candidate_id


# --- the binding pins (task packet = R19-T1 t2_reproducibility_requirements) ------------------

D3_REPO = "https://github.com/Zig-HS/D3"
D3_COMMIT = "c798fbc57fe0c4198d63a73732c2c0f9e4b4816c"
GRIP_REPO = "https://github.com/grip-unina/ClipBased-SyntheticImageDetection"
GRIP_COMMIT = "c76ef7f5e158c5aba9e55b8b94ab0079720d281e"
XCLIP_REPO, XCLIP_REV = "microsoft/xclip-base-patch16", "d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6"
XCLIP_SHA = "b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e"
LAION_REPO = "laion/CLIP-ViT-L-14-CommonPool.XL-s13B-b90K"
LAION_REV = "d979a50bf428edbb14b32c4dce7da2d49f7f46ed"
LAION_FILE = "open_clip_pytorch_model.bin"
LAION_SHA = "d7d0ab41ad7025f048eab0b27bc5b9a2f4fa32601be9835bde8ae5daec9ea0d6"
CLIPDET_HEAD = "weights/clipdet_latent10k_plus/weights.pth"
CLIPDET_HEAD_SHA = "1c9c9f48a47d975bde67e9924983aa4e4ccda96a15e7e983b6305f0c56d9ee18"
CORVI_WEIGHTS = "weights/Corvi2023/weights.pth"
CORVI_SHA = "0168451e84a2a35d0b141ad4f2e361a74efdd06eb8d11434087f8a0bb6e3abad"

EXPECTED_PINS = {
    D3: {"code": (D3_REPO, D3_COMMIT),
         "weights": [("hf", XCLIP_REPO, XCLIP_REV, "model.safetensors", XCLIP_SHA)]},
    CLIPDET: {"code": (GRIP_REPO, GRIP_COMMIT),
              "weights": [("lfs", GRIP_REPO, GRIP_COMMIT, CLIPDET_HEAD, CLIPDET_HEAD_SHA),
                          ("hf", LAION_REPO, LAION_REV, LAION_FILE, LAION_SHA)]},
    CORVI: {"code": (GRIP_REPO, GRIP_COMMIT),
            "weights": [("lfs", GRIP_REPO, GRIP_COMMIT, CORVI_WEIGHTS, CORVI_SHA)]},
}


def pins_from_shortlist(shortlist):
    """The pins as R19-T1 sealed them, in EXPECTED_PINS' shape (Refusal if the two disagree)."""
    per = shortlist["t2_reproducibility_requirements"]["per_candidate"]
    if sorted(per) != sorted(ADMITTED):
        raise Refusal(f"shortlist pins cover {sorted(per)}, not the three admitted candidates")
    got = {}
    d = per[D3]
    got[D3] = {"code": (d["code"]["repo"], d["code"]["commit"]),
               "weights": [("hf", d["weights"]["encoder"], d["weights"]["revision"],
                            d["weights"]["file"], d["weights"]["sha256"])]}
    c = per[CLIPDET]
    got[CLIPDET] = {"code": (c["code"]["repo"], c["code"]["commit"]),
                    "weights": [("lfs", c["code"]["repo"], c["code"]["commit"],
                                 c["weights"]["head"]["path"], c["weights"]["head"]["lfs_sha256"]),
                                ("hf", c["weights"]["backbone"]["hf_repo"],
                                 c["weights"]["backbone"]["revision"],
                                 c["weights"]["backbone"]["file"],
                                 c["weights"]["backbone"]["sha256"])]}
    v = per[CORVI]
    got[CORVI] = {"code": (v["code"]["repo"], v["code"]["commit"]),
                  "weights": [("lfs", v["code"]["repo"], v["code"]["commit"],
                               v["weights"]["path"], v["weights"]["lfs_sha256"])]}
    if got != EXPECTED_PINS:
        raise Refusal("the R19-T1 shortlist pins differ from the R19-T2 task packet pins: STOP")
    fs = d["frame_selection"]
    if (fs["policy"], fs["window_start_s"], fs["window_duration_s"], fs["fps"]) != (
            "DETERMINISTIC_FIXED_WINDOW", 0.0, 3.0, 8):
        raise Refusal("shortlist D3 frame selection differs from the frozen fixed window")
    if d["score_orientation"]["ai_positive_score"] != "-dis_2nd_std":
        raise Refusal("shortlist D3 score orientation is not -dis_2nd_std")
    if d["configuration"] != {"encoder_type": "XCLIP-16", "loss_type": "l2"}:
        raise Refusal("shortlist D3 configuration is not XCLIP-16 / l2")
    return got


# --- cache layout -----------------------------------------------------------------------------

def repo_dir(repo_url, root=CACHE):
    return Path(root) / "repos" / repo_url.rstrip("/").rsplit("/", 1)[-1]


def artifact_rel(kind, repo, rev, path):
    """Cache-relative location of one pinned weight file (revision/commit in the path)."""
    if kind == "hf":
        return f"hf/{repo.replace('/', '--')}/{rev}/{path}"
    return f"lfs/{repo.rstrip('/').rsplit('/', 1)[-1]}/{rev}/{path}"


def artifact_url(kind, repo, rev, path):
    if kind == "hf":
        return f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
    owner_repo = repo.split("github.com/", 1)[1]
    return f"https://media.githubusercontent.com/media/{owner_repo}/{rev}/{path}"


# Non-weight files the HF loaders read; pinned by revision, hash-frozen in the manifest.
AUX_FILES = {D3: [("hf", XCLIP_REPO, XCLIP_REV, "config.json")]}

# Upstream sources the adapters import or read, hash-frozen in the manifest.
UPSTREAM_FILES = {
    D3: ["LICENSE", "models/__init__.py", "models/D3_model.py", "data/__init__.py",
         "data/datasets.py"],
    CLIPDET: ["LICENSE.md", "networks/__init__.py", "networks/openclipnet.py",
              "networks/resnet_mod.py", "utils/processing.py",
              "weights/clipdet_latent10k_plus/config.yaml",
              "weights/clipdet_latent10k_plus/weights.pth"],
    CORVI: ["LICENSE.md", "networks/__init__.py", "networks/resnet_mod.py", "utils/processing.py",
            "weights/Corvi2023/config.yaml", "weights/Corvi2023/weights.pth"],
}
GRIP_MODEL = {CLIPDET: "clipdet_latent10k_plus", CORVI: "Corvi2023"}
GRIP_PATCH = {CLIPDET: "Clip224", CORVI: None}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def lfs_pointer_oid(path):
    """The sha256 oid of a git-LFS pointer file (None if it is not one)."""
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError):
        return None
    if not text.startswith("version https://git-lfs.github.com/spec/v1"):
        return None
    for line in text.splitlines():
        if line.startswith("oid sha256:"):
            return line.split(":", 1)[1].strip()
    return None


# --- frozen evaluation protocols (Fix 1) ------------------------------------------------------

UNIFORM_N = 8
D3_WINDOW_START_S, D3_WINDOW_S, D3_FPS = 0.0, 3.0, 8
D3_MAX_FRAMES, D3_MIN_FRAMES = 16, 8

PROTOCOL_UNIFORM = {
    "policy": "DETERMINISTIC_UNIFORM_8_PNG",
    "frames": UNIFORM_N,
    "timestamp_formula": "t_k = (k + 0.5) * D / 8, k = 0..7",
    "duration_source": "ffprobe v:0 stream duration (fallback: container format duration)",
    "timestamp_format": "t_k rounded to 6 decimals, seconds from the first decoded frame",
    "frame_at_timestamp": "the frame displayed at t_k: the last decoded v:0 frame whose "
                          "presentation time (best_effort_timestamp, relative to the first "
                          "decoded frame) is <= t_k; defined for every t_k in [0, D)",
    "frame_times_source": "ffprobe -select_streams v:0 -show_entries "
                          "frame=best_effort_timestamp_time,pts_time (full decode)",
    "short_clip_rule": "if v:0 decodes to 1-7 frames, use all of them in temporal order",
    "decode": "one pass: ffmpeg -nostdin -v error -i <video> -map 0:v:0 -vf "
              "select='eq(n,i_0)+...' -vsync passthrough -pix_fmt rgb24 -f image2 -vcodec "
              "png sel_%d.png",
    "frame_format": "lossless PNG, rgb24, native resolution (never JPEG)",
    "image_load": "PIL.Image.open(png).convert('RGB') (upstream main.py)",
    "decode_failure": "no v:0 stream, D <= 0, zero decoded frames, a frame without a timestamp, "
                      "or fewer extracted PNGs than selected frames -> FAILED FFMPEG_DECODE_ERROR",
    "applies_to": [CLIPDET, CORVI],
}
PROTOCOL_D3 = {
    "policy": "DETERMINISTIC_FIXED_WINDOW",
    "window_start_s": D3_WINDOW_START_S,
    "window_duration_s": D3_WINDOW_S,
    "fps": D3_FPS,
    "decode": "ffmpeg -nostdin -v error -ss 0.0 -t 3.0 -i <video> -vf fps=8 -pix_fmt rgb24 "
              "-f image2 -vcodec png <dir>/%d.png",
    "frame_format": "lossless PNG, rgb24 (never JPEG); replaces upstream utils/video2frame.py "
                    "random.uniform window start and %d.jpg",
    "frames_used": "upstream data/datasets.py read_video: first 16 frames if >= 16 decoded, "
                   "first 8 if 8-15",
    "not_applicable": "a decodable clip whose window yields 1-7 frames -> NOT_APPLICABLE "
                      "TOO_FEW_FRAMES_FOR_D3_WINDOW (never FAILED)",
    "decode_failure": "ffprobe/ffmpeg failure or zero frames from the window -> FAILED "
                      "FFMPEG_DECODE_ERROR",
    "applies_to": [D3],
}
PREPROCESSING = {
    D3: {"source": "upstream data/datasets.py read_video + set_preprocessing(None, None), verbatim",
         "image_load": "cv2.imread (BGR channel order, as upstream)",
         "center_crop": "crop_center_by_percentage(image, 0.1): 10% removed from each end of the "
                        "longer axis",
         "resize_hw": [224, 224], "resize": "albumentations.Resize(224, 224) (cv2 bilinear)",
         "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                       "max_pixel_value": 255.0},
         "model": "upstream models/D3_model.py D3_model.forward verbatim, encoder_type XCLIP-16, "
                  "loss_type l2: dis_1st = ||f_t - f_{t+1}||_2 of XCLIPVisionModel pooler_output, "
                  "dis_2nd = dis_1st[1:] - dis_1st[:-1], dis_2nd_std = torch.std(dis_2nd)",
         "encoder_load": "XCLIPVisionModel.from_pretrained(<verified local snapshot "
                         "d6184e3f>, local_files_only=True, dtype=float32) in place of "
                         "upstream's unpinned from_pretrained('microsoft/xclip-base-patch16'), "
                         "under upstream's transformers==4.57.0; NOT_RUNNABLE unless every "
                         "vision_model.* tensor loads (0 missing / mismatched / unused)"},
    CLIPDET: {"source": "upstream main.py transform for patch_size 'Clip224', verbatim",
              "transform": "Resize(224, BICUBIC) -> CenterCrop((224, 224)) -> "
                           "make_normalize('clip')",
              "model": "upstream networks create_architecture('opencliplinearnext_"
                       "clipL14commonpool') + load_weights(head weights.pth)",
              "backbone_load": "upstream hf_hub_download replaced by a resolver returning only "
                               "the sha256-verified local open_clip_pytorch_model.bin @ d979a50b",
              "output_reduction": "upstream main.py: out[:, 0] (1 class), mean over spatial axes "
                                  "if any"},
    CORVI: {"source": "upstream main.py transform for patch_size null, verbatim",
            "transform": "make_normalize('resnet') only: native resolution, no resize, no crop, "
                         "no tiling",
            "model": "upstream networks create_architecture('res50nodown') + load_weights",
            "output_reduction": "upstream main.py: out[:, 0], mean over spatial axes"},
}
SCORE_ORIENTATION = {
    D3: {"raw_score": "dis_2nd_std (higher = more likely REAL upstream)",
         "ai_positive_score": "-dis_2nd_std", "fixed_before_scoring": True},
    CLIPDET: {"raw_score": "LLR (positive = synthetic)", "ai_positive_score": "LLR (no sign "
              "change)", "fixed_before_scoring": True},
    CORVI: {"raw_score": "LLR (positive = synthetic)", "ai_positive_score": "LLR (no sign "
            "change)", "fixed_before_scoring": True},
}
AGGREGATION = {D3: "identity_single_window",
               CLIPDET: "mean(unit ai_positive_score) over the sampled frames",
               CORVI: "mean(unit ai_positive_score) over the sampled frames"}
FRAME_POLICY_ID = {D3: "DETERMINISTIC_FIXED_WINDOW_START0_3S_8FPS_MAX16_PNG",
                   CLIPDET: "DETERMINISTIC_UNIFORM_8_PNG", CORVI: "DETERMINISTIC_UNIFORM_8_PNG"}


def frozen_protocols():
    return {"DETERMINISTIC_UNIFORM_8_PNG": PROTOCOL_UNIFORM,
            "DETERMINISTIC_FIXED_WINDOW": PROTOCOL_D3,
            "preprocessing": PREPROCESSING, "score_orientation": SCORE_ORIENTATION,
            "video_score_aggregation": AGGREGATION, "frame_policy_id": FRAME_POLICY_ID,
            "determinism": {"torch.use_deterministic_algorithms": "True (warn_only=True)",
                            "cudnn.benchmark": False, "cudnn.deterministic": True,
                            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "seeds": 0,
                            "torch_cpu_threads": CPU_THREADS, "grad": "torch.no_grad(), eval()"},
            "change_policy": "frozen before any smoke inference; no post-result change to frame "
                             "count, timestamps, decoding format, preprocessing or score "
                             "orientation in R19-T2 or R19-T3"}


def uniform_timestamps(duration, n=UNIFORM_N):
    """t_k = (k + 0.5) * D / n, k = 0..n-1 (rounded to the 6 decimals ffmpeg is given)."""
    if not (isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0):
        raise ClipFailure(DECODE_ERROR, f"invalid duration {duration!r}")
    return [round((k + 0.5) * duration / n, 6) for k in range(n)]


def d3_frames_used(n_decoded):
    """Frames upstream read_video consumes (16 / 8), or None when the window is too short."""
    if n_decoded >= D3_MAX_FRAMES:
        return D3_MAX_FRAMES
    if n_decoded >= D3_MIN_FRAMES:
        return D3_MIN_FRAMES
    return None


def video_score_of(candidate_id, unit_scores):
    vals = [u["ai_positive_score"] for u in unit_scores]
    if not vals:
        return None
    if candidate_id == D3:
        if len(vals) != 1:
            raise ClipFailure(RUNTIME_EXCEPTION, "D3 must produce exactly one window score")
        return vals[0]
    return float(sum(vals) / len(vals)) if len(vals) == 1 else float(_np().mean(vals))


def _np():
    import numpy as np
    return np


# --- partitions and smoke-clip selection ------------------------------------------------------

def load_partition(split, freeze_path=FREEZE):
    """DEV records of an intact freeze. VAL and LOCKED_TEST are refused before opening."""
    if split != t3.DEV:
        raise PartitionViolationError(
            f"R19-T2 may load only DEV; {split!r} is reserved (VAL -> R18-T5 closed, "
            f"LOCKED_TEST SEALED_UNSCORED)")
    records = t3.load_partition(freeze_path, t3.DEV)
    if any(r["split"] != t3.DEV for r in records):
        raise PartitionViolationError("load_partition returned a record outside DEV")
    return records


SMOKE_ROLES = (
    ("SMOKE_1_AI_FACE_PRESENT", lambda r: r["ground_truth"] == t3.VERIFIED_AI and
     r["face_present"] is True),
    ("SMOKE_2_AI_FACELESS", lambda r: r["ground_truth"] == t3.VERIFIED_AI and
     r["face_present"] is False),
    ("SMOKE_3_REAL_CONTROL", lambda r: r["ground_truth"] == t3.VERIFIED_REAL),
)


def select_smoke_clips(records):
    """Plan §4.2, by metadata alone: the lexicographically first case (case id = sha256)."""
    ordered = sorted(records, key=lambda r: r["sha256"])
    out = []
    for role, pred in SMOKE_ROLES:
        hit = next((r for r in ordered if pred(r)), None)
        if hit is None:
            raise Refusal(f"no DEV case for smoke role {role}")
        out.append({"role": role, "sha256": hit["sha256"], "canonical_path": hit["canonical_path"],
                    "ground_truth": hit["ground_truth"], "face_present": hit["face_present"],
                    "generator_family": hit["generator_family"]})
    if len({c["sha256"] for c in out}) != len(out):
        raise Refusal("smoke roles selected the same case twice")
    return out


# --- verify-pins ------------------------------------------------------------------------------

def verify_pins(shortlist_path=SHORTLIST, r18=None):
    """Shortlist seal + pins, R18 seals and production ruleset (reads only, writes nothing)."""
    raw, shortlist = t1.load_json_file(shortlist_path, "r19_t1_candidate_shortlist")
    try:
        t1.verify_shortlist_seal(shortlist)
    except t1.Refusal as e:
        raise Refusal(f"R19-T1 shortlist: {e}") from None
    if shortlist["shortlist_sha256"] != SHORTLIST_SHA256:
        raise Refusal(f"shortlist_sha256 {shortlist['shortlist_sha256']} is not the frozen "
                      f"{SHORTLIST_SHA256}")
    summary = shortlist["summary"]
    if summary["admitted_primary_ids"] != [D3, CLIPDET, CORVI]:
        raise Refusal(f"shortlist admits {summary['admitted_primary_ids']}, not D3/clipdet/Corvi")
    for c in shortlist["candidates"]:
        if c["candidate_id"] in ADMITTED and (not c["admitted_to_t2"] or
                                              c["detector_family"] != FAMILY[c["candidate_id"]]):
            raise Refusal(f"{c['candidate_id']}: not admitted / family mismatch in the shortlist")
        if c["candidate_id"] not in ADMITTED and c.get("admitted_to_t2"):
            raise Refusal(f"{c['candidate_id']} is admitted to T2 but not in the task packet")
    pins = pins_from_shortlist(shortlist)
    verification = (r18 or t1.verify_r18_seals)()
    return {
        "shortlist": {"path": str(Path(shortlist_path).relative_to(REPO)) if
                      Path(shortlist_path).is_relative_to(REPO) else str(shortlist_path),
                      "shortlist_sha256": shortlist["shortlist_sha256"],
                      "shortlist_sha256_verified": True,
                      "file_sha256_observed": t1.sha256_bytes(raw),
                      "admitted_primary_ids": list(ADMITTED),
                      "pins_match_task_packet": pins == EXPECTED_PINS},
        "r18": {"frozen_file_sha256": {k: v["file_sha256"] for k, v in
                                       verification["frozen_files"].items()},
                "r18_t3_manifest_sha256": verification["internal_digests"]["r18_t3_manifest_sha256"],
                "locked_test_status": dict(verification["locked_test_status"],
                                           loaded_by_r19_t2=False),
                "verified": verification["G_T1_7_r18_frozen_evidence_integrity"]},
        "production": dict(verification["production_status"], ruleset_introspection=
                           "ast parse of git show HEAD:apps/api/app/risk_engine.py "
                           "(RULES_VERSION_V5)"),
    }


# --- prepare-weights (network allowed; no clip is scored) -------------------------------------

def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def git_head(path):
    """The checked-out commit, from .git/HEAD (works read-only and without git installed)."""
    head = Path(path) / ".git" / "HEAD"
    if not head.is_file():
        return None
    text = head.read_text().strip()
    if text.startswith("ref: "):
        ref = Path(path) / ".git" / text[5:]
        return ref.read_text().strip() if ref.is_file() else None
    return text


def ensure_repo(url, commit, root=CACHE, run=_run):
    """Clone (if absent) and check out the pinned commit; NotRunnable on any disagreement."""
    d = repo_dir(url, root)
    if not d.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        r = run(["git", "clone", "-q", url, str(d)], env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
        if r.returncode:
            raise NotRunnable(PIN_COMMIT, f"cannot clone {url}: {r.stderr.strip()[:200]}")
    origin = run(["git", "-C", str(d), "remote", "get-url", "origin"]).stdout.strip()
    if origin.rstrip("/").removesuffix(".git") != url.rstrip("/"):
        raise NotRunnable(PIN_COMMIT, f"{d} origin is {origin}, not {url}")
    if git_head(d) != commit:
        r = run(["git", "-C", str(d), "-c", "advice.detachedHead=false", "checkout", "-q", commit])
        if r.returncode:
            raise NotRunnable(PIN_COMMIT, f"commit {commit} unavailable in {url}")
    if git_head(d) != commit:
        raise NotRunnable(PIN_COMMIT, f"{d} HEAD is {git_head(d)}, not {commit}")
    dirty = run(["git", "-C", str(d), "status", "--porcelain"]).stdout.strip()
    if dirty:
        raise NotRunnable(PIN_COMMIT, f"{d} has local modifications: {dirty[:200]}")
    return d


def http_get(url, dest=None, timeout=60):
    """GET url (to `dest` when given, streaming). Generic client name, no user details."""
    req = urllib.request.Request(url, headers={"User-Agent": "r19-t2-eval-fetch/1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if dest is None:
            return resp.read()
        with open(dest, "wb") as f:
            shutil.copyfileobj(resp, f, 1 << 22)
    return dest


def verify_hf_revision(repo, rev, get=http_get):
    try:
        info = json.loads(get(f"https://huggingface.co/api/models/{repo}/revision/{rev}"))
    except Exception as e:  # noqa: BLE001 - any failure to confirm the revision is fail-closed
        raise NotRunnable(PIN_REVISION, f"{repo}@{rev}: revision not confirmable ({e})") from None
    if info.get("sha") != rev:
        raise NotRunnable(PIN_REVISION, f"{repo}@{rev}: hub resolves to {info.get('sha')}")
    return True


def ensure_artifact(kind, repo, rev, path, expected_sha, root=CACHE, get=http_get):
    """A pinned weight file in the cache, downloaded if absent; NotRunnable on any mismatch."""
    dest = Path(root) / artifact_rel(kind, repo, rev, path)
    if dest.is_file():
        got = sha256_file(dest)
        if expected_sha is None or got == expected_sha:
            return dest, got
        raise NotRunnable(PIN_SHA256, f"{dest} sha256 {got} != pinned {expected_sha}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        get(artifact_url(kind, repo, rev, path), part, timeout=600)
    except Exception as e:  # noqa: BLE001
        part.unlink(missing_ok=True)
        raise NotRunnable(MISSING_ARTIFACT, f"{repo}@{rev}/{path} unreachable ({e})") from None
    got = sha256_file(part)
    if expected_sha is not None and got != expected_sha:
        part.unlink(missing_ok=True)
        raise NotRunnable(PIN_SHA256, f"{repo}@{rev}/{path} sha256 {got} != pinned {expected_sha}")
    part.replace(dest)
    return dest, got


IMAGE = "deepguard-r19-eval:local"
BASE_IMAGE = "deepguard-api-worker:latest"
PIP_CONSTRAINTS = ["numpy==2.5.3", "transformers==5.16.1", "huggingface_hub==1.31.0",
                   "safetensors==0.8.0", "opencv-python-headless==5.0.0.93", "pandas==3.0.5",
                   "pydantic==2.13.5", "scipy==1.18.1", "tokenizers==0.23.2"]
TORCH_PINS = ["torch==2.13.0+cu126", "torchvision==0.28.0+cu126"]
EVAL_PACKAGES = ["open_clip_torch==4.2.2", "timm==1.0.31", "albumentations==2.0.8"]
# D3 upstream pins transformers==4.57.0 (requirements.txt @ c798fbc5). Under the base image's
# 5.16.1, XCLIPVisionModel's parameter names no longer carry the `vision_model.` prefix of the
# pinned checkpoint, so every vision tensor is left randomly initialised: not the pinned model.
D3_UPSTREAM_PINS = ["transformers==4.57.0", "huggingface_hub==0.36.2", "tokenizers==0.22.2"]
DOCKERFILE = f"""\
# R19-T2 evaluation-only image ({IMAGE}). Not referenced by any docker-compose
# file and never used by production. Inference runs it with `docker run --rm --network none`.
FROM {BASE_IMAGE}
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN printf '%s\\n' {' '.join(PIP_CONSTRAINTS[:4])} \\
      {' '.join(PIP_CONSTRAINTS[4:8])} \\
      {PIP_CONSTRAINTS[8]} > /opt/r19_constraints.txt
RUN pip install --index-url https://download.pytorch.org/whl/cu126 \\
      {' '.join(TORCH_PINS)}
RUN printf '%s\\n' {' '.join(TORCH_PINS)} >> /opt/r19_constraints.txt \\
 && pip install -c /opt/r19_constraints.txt {' '.join(EVAL_PACKAGES)}
RUN grep -v -E '^(transformers|huggingface_hub|tokenizers)==' /opt/r19_constraints.txt \\
      > /opt/r19_constraints_d3.txt \\
 && printf '%s\\n' {' '.join(D3_UPSTREAM_PINS)} >> /opt/r19_constraints_d3.txt \\
 && pip install -c /opt/r19_constraints_d3.txt {' '.join(D3_UPSTREAM_PINS)}
RUN python -c "import torch, torchvision, open_clip, timm, albumentations, transformers; \
from transformers import XCLIPVisionModel; print(torch.__version__, torch.version.cuda, \
open_clip.__version__, timm.__version__, albumentations.__version__, transformers.__version__)"
"""
VERSION_PROBE = ("import json, torch, torchvision, transformers, timm, open_clip, albumentations, "
                 "numpy, PIL, cv2, huggingface_hub; print(json.dumps({'torch': torch.__version__, "
                 "'torch_cuda': torch.version.cuda, 'torchvision': torchvision.__version__, "
                 "'transformers': transformers.__version__, 'timm': timm.__version__, "
                 "'open_clip_torch': open_clip.__version__, 'albumentations': "
                 "albumentations.__version__, 'numpy': numpy.__version__, 'pillow': "
                 "PIL.__version__, 'opencv': cv2.__version__, 'huggingface_hub': "
                 "huggingface_hub.__version__, 'cuda_available': torch.cuda.is_available()}))")


def image_id(ref, run=_run):
    r = run(["docker", "image", "inspect", ref, "--format", "{{.Id}}"])
    return r.stdout.strip() if r.returncode == 0 else None


def ensure_image(root=CACHE, run=_run):
    """Build (cache hit when unchanged) and probe the evaluation image; NotRunnable on failure."""
    base = image_id(BASE_IMAGE, run)
    if base is None:
        raise NotRunnable(ENVIRONMENT, f"base image {BASE_IMAGE} not present")
    ctx = Path(root) / "docker" / "context"
    ctx.mkdir(parents=True, exist_ok=True)
    (ctx / "Dockerfile").write_text(DOCKERFILE)
    log = Path(root) / "docker" / "build.log"
    with open(log, "w") as f:
        r = subprocess.run(["docker", "build", "-t", IMAGE, str(ctx)], stdout=f,
                           stderr=subprocess.STDOUT)
    if r.returncode:
        raise NotRunnable(ENVIRONMENT, f"docker build failed (see {log})")
    img = image_id(IMAGE, run)
    probe = run(["docker", "run", "--rm", "--network", "none", "--gpus", "all", "--entrypoint",
                 "python", IMAGE, "-c", VERSION_PROBE])
    if probe.returncode:
        raise NotRunnable(ENVIRONMENT, f"image probe failed: {probe.stderr.strip()[-300:]}")
    versions = json.loads(probe.stdout.strip().splitlines()[-1])
    return {"tag": IMAGE, "image_id": img, "base_image": BASE_IMAGE, "base_image_id": base,
            "dockerfile_sha256": t1.sha256_bytes(DOCKERFILE.encode()),
            "pip_constraints": PIP_CONSTRAINTS + TORCH_PINS, "eval_packages": EVAL_PACKAGES,
            "d3_upstream_pins": D3_UPSTREAM_PINS,
            "library_versions": versions,
            "used_by_production": False, "referenced_by_compose": False}


def candidate_preparation(cid, root=CACHE, run=_run, get=http_get, revision=verify_hf_revision):
    """Repos, weights and upstream hashes for one candidate; status NOT_RUNNABLE on any defect."""
    pins = EXPECTED_PINS[cid]
    entry = {"candidate_id": cid, "detector_family": FAMILY[cid], "device": DEVICE[cid],
             "code": {"repo": pins["code"][0], "commit": pins["code"][1]},
             "weights": [], "aux_files": [], "upstream_files_sha256": {}}
    try:
        d = ensure_repo(*pins["code"], root=root, run=run)
        entry["code"]["cache_path"] = str(d.relative_to(root))
        entry["code"]["commit_verified"] = True
        for rel in UPSTREAM_FILES[cid]:
            p = d / rel
            if not p.is_file():
                raise NotRunnable(PIN_COMMIT, f"{rel} missing at {pins['code'][1]}")
            entry["upstream_files_sha256"][rel] = sha256_file(p)
        for kind, repo, rev, path, sha in pins["weights"]:
            if kind == "hf":
                revision(repo, rev)
            else:  # the repo's own LFS pointer must name the pinned oid
                oid = lfs_pointer_oid(d / path)
                if oid != sha:
                    raise NotRunnable(PIN_SHA256, f"LFS pointer {path} names {oid}, pinned {sha}")
            dest, got = ensure_artifact(kind, repo, rev, path, sha, root=root, get=get)
            entry["weights"].append({"kind": kind, "repo": repo, "revision": rev, "file": path,
                                     "cache_path": str(dest.relative_to(root)), "sha256": got,
                                     "size_bytes": dest.stat().st_size, "sha256_pinned_by_r19_t1":
                                     True, "verified": True})
        for kind, repo, rev, path in AUX_FILES.get(cid, []):
            dest, got = ensure_artifact(kind, repo, rev, path, None, root=root, get=get)
            entry["aux_files"].append({"kind": kind, "repo": repo, "revision": rev, "file": path,
                                       "cache_path": str(dest.relative_to(root)), "sha256": got,
                                       "sha256_pinned_by_r19_t1": False,
                                       "pinned_by": "revision; hash-frozen here"})
        entry.update(pin_status="VERIFIED", error_code=None, error_detail=None)
    except NotRunnable as e:
        entry.update(pin_status=NOT_RUNNABLE, error_code=e.code, error_detail=e.detail)
    return entry


def canonical_sha256(payload, key="manifest_sha256"):
    body = {k: v for k, v in payload.items() if k != key}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def build_manifest(pins_record, candidates, image, smoke_clips):
    payload = {
        "schema_version": SCHEMA_MANIFEST,
        "task_id": TASK_ID,
        "authority": AUTHORITY,
        "verification": pins_record,
        "admitted_candidate_ids": list(ADMITTED),
        "refused_candidate_ids": list(EXPLICITLY_REFUSED),
        "candidates": {c["candidate_id"]: c for c in candidates},
        "container_image": image,
        "frozen_protocols": frozen_protocols(),
        "smoke_selection": {"partition": t3.DEV, "case_id": "sha256 (R18 case identity)",
                            "rule": "lexicographically first VERIFIED_AI face_present, first "
                                    "VERIFIED_AI faceless, first VERIFIED_REAL (plan §4.2), by "
                                    "metadata alone before any detector runs",
                            "clips": smoke_clips},
        "inference_isolation": {"command": "docker run --rm --network none (+ --gpus all for "
                                           "cuda candidates)",
                                "mounts_read_only": ["~/deepguard-corpus -> /r19_corpus",
                                                     "~/deepguard-r19-cache -> /r19_cache",
                                                     "~/deepguard -> /workspace"],
                                "env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                                "in_container_check": "/sys/class/net == ['lo'] and an outbound "
                                                      "connect fails, else NETWORK_NOT_ISOLATED"},
        "status_contract": {
            SUCCESS: "pins verified, clip eligible, finite unit_scores and video_score",
            NOT_APPLICABLE: "runnable candidate, valid clip, input prerequisite not met (e.g. "
                            "TOO_FEW_FRAMES_FOR_D3_WINDOW); never counted as FAILED",
            FAILED: "runnable candidate, eligible clip, unexpected runtime error",
            NOT_RUNNABLE: "pin / artifact / environment / isolation defect; never substituted",
            "eligible_for_t3": "not_runnable_count == 0 and failed_count == 0 and "
                               "success_count >= 1"},
        "cache_root": "~/deepguard-r19-cache (outside the git tree)",
        "seal": {"algorithm": "sha256", "canonicalization": "JSON of every top-level key except "
                 "'manifest_sha256', sort_keys, separators (',', ':'), UTF-8"},
    }
    payload["manifest_sha256"] = canonical_sha256(payload)
    return payload


def verify_manifest_seal(payload):
    if payload.get("schema_version") != SCHEMA_MANIFEST:
        raise Refusal(f"manifest schema {payload.get('schema_version')!r}")
    if canonical_sha256(payload) != payload.get("manifest_sha256"):
        raise Refusal("manifest_sha256 does not match the manifest content (changed after "
                      "sealing)")
    if payload["frozen_protocols"] != frozen_protocols():
        raise Refusal("the sealed protocols differ from this tool's frozen protocols")
    return payload["manifest_sha256"]


def write_manifest(payload, path=MANIFEST, smoke_path=SMOKE):
    """Seal once; after smoke evidence exists, a different manifest is refused (S6)."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("manifest_sha256") == payload["manifest_sha256"]:
            return "unchanged"
        if Path(smoke_path).exists():
            raise Refusal("S6: smoke results exist; the sealed manifest may not change "
                          f"({old.get('manifest_sha256')} -> {payload['manifest_sha256']})")
    path.write_text(t1.dumps(payload))
    return "written"


# --- network isolation (Fix 2) ----------------------------------------------------------------

def check_network_isolation(net_dir="/sys/class/net", env=None, probe=None):
    """Interfaces, offline env and an outbound connect; NotRunnable unless all say isolated."""
    env = os.environ if env is None else env
    try:
        ifaces = sorted(os.listdir(net_dir))
    except OSError as e:
        raise NotRunnable(NETWORK_NOT_ISOLATED, f"cannot list {net_dir}: {e}") from None
    if ifaces != ["lo"]:
        raise NotRunnable(NETWORK_NOT_ISOLATED, f"interfaces {ifaces}, expected only ['lo']")
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if env.get(k) != "1":
            raise NotRunnable(NETWORK_NOT_ISOLATED, f"{k} is {env.get(k)!r}, not '1'")
    outcome = (probe or outbound_probe)()
    if outcome not in ("ENETUNREACH", "EHOSTUNREACH", "EADDRNOTAVAIL"):
        raise NotRunnable(NETWORK_NOT_ISOLATED, f"outbound connect outcome {outcome}")
    return {"network_isolated": True, "interfaces": ifaces, "outbound_connect": outcome,
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def outbound_probe(addr=("192.0.2.1", 80)):
    """errno name of a TCP connect to TEST-NET-1 ('CONNECTED' if it somehow succeeds)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2)
    try:
        s.connect(addr)
        return "CONNECTED"
    except socket.timeout:
        return "TIMEOUT"
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e.errno))
    finally:
        s.close()


CONTAINER_CORPUS, CONTAINER_CACHE, CONTAINER_REPO = "/r19_corpus", "/r19_cache", "/workspace"


def docker_command(candidate_id, run_index, clips_json, name, corpus=CORPUS, cache=CACHE,
                   repo=REPO, image=IMAGE):
    """The one way smoke inference is launched: --network none, read-only mounts, offline env."""
    require_admitted(candidate_id)
    gpu = ["--gpus", "all"] if DEVICE[candidate_id].startswith("cuda") else []
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": "0",
           "NO_ALBUMENTATIONS_UPDATE": "1", "HF_HOME": "/tmp/hf", "TORCH_HOME": "/tmp/torch",
           "XDG_CACHE_HOME": "/tmp/xdg", "R19_CACHE": CONTAINER_CACHE,
           "R19_CORPUS": CONTAINER_CORPUS}
    cmd = ["docker", "run", "--rm", "--network", "none", "--name", name, *gpu]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += ["-v", f"{Path(corpus).resolve()}:{CONTAINER_CORPUS}:ro",
            "-v", f"{Path(cache).resolve()}:{CONTAINER_CACHE}:ro",
            "-v", f"{Path(repo).resolve()}:{CONTAINER_REPO}:ro",
            "-w", CONTAINER_REPO, "--entrypoint", "python", image,
            "-m", "scripts.eval.r19_t2_integrate", "_worker", "--candidate", candidate_id,
            "--run", str(run_index), "--clips", clips_json]
    assert_isolated_command(cmd)
    return cmd


def assert_isolated_command(cmd):
    """S4: refuse any inference command that is not `docker run --rm --network none` + ro."""
    ok = (cmd[:3] == ["docker", "run", "--rm"] and
          any(cmd[i:i + 2] == ["--network", "none"] for i in range(len(cmd) - 1)))
    mounts = [cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "-v"]
    if not ok or not mounts or not all(m.endswith(":ro") for m in mounts):
        raise Refusal("S4: smoke inference must run in `docker run --rm --network none` with "
                      "read-only mounts")
    if any(a.startswith("--network=") or a in ("--net", "--privileged") for a in cmd):
        raise Refusal("S4: network or privilege override in the inference command")
    return True


# --- decoding (inside the container) ----------------------------------------------------------

def ffprobe_video(path, run=_run):
    """(duration_s, packets) of v:0, or ClipFailure FFMPEG_DECODE_ERROR."""
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
             "-show_entries", "stream=duration,nb_read_packets:format=duration", "-of", "json",
             str(path)])
    if r.returncode:
        raise ClipFailure(DECODE_ERROR, f"ffprobe: {r.stderr.strip()[:200]}")
    try:
        info = json.loads(r.stdout)
        streams = info.get("streams") or []
        if not streams:
            raise ClipFailure(DECODE_ERROR, "no video stream")
        s = streams[0]
        dur = s.get("duration") or (info.get("format") or {}).get("duration")
        duration = float(dur) if dur not in (None, "N/A") else None
        packets = int(s.get("nb_read_packets") or 0)
    except (ValueError, TypeError) as e:
        raise ClipFailure(DECODE_ERROR, f"ffprobe output: {e}") from None
    if packets < 1:
        raise ClipFailure(DECODE_ERROR, "zero video packets")
    if duration is None or not math.isfinite(duration) or duration <= 0:
        raise ClipFailure(DECODE_ERROR, f"invalid duration {dur!r}")
    return duration, packets


def ffprobe_frame_times(path, run=_run):
    """Presentation times of every decoded v:0 frame, relative to the first (seconds)."""
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "frame=best_effort_timestamp_time,pts_time", "-of", "json", str(path)])
    if r.returncode:
        raise ClipFailure(DECODE_ERROR, f"ffprobe frames: {r.stderr.strip()[:200]}")
    times = []
    for f in json.loads(r.stdout or "{}").get("frames", []):
        v = f.get("best_effort_timestamp_time", f.get("pts_time"))
        if v in (None, "N/A"):
            v = f.get("pts_time")
        if v in (None, "N/A"):
            raise ClipFailure(DECODE_ERROR, f"decoded frame {len(times)} has no timestamp")
        times.append(float(v))
    if not times:
        raise ClipFailure(DECODE_ERROR, "zero decoded frames")
    return [round(t - times[0], 6) for t in times]


def frames_at(times, timestamps):
    """Index of the frame displayed at each t: the last frame with relative time <= t."""
    out = []
    for t in timestamps:
        i = 0
        for j, ft in enumerate(times):
            if ft <= t + 1e-9:
                i = j
        out.append(i)
    return out


def extract_uniform_frames(path, workdir, run=_run):
    """DETERMINISTIC_UNIFORM_8_PNG: [(png_path, timestamp_s or None, frame_index)]."""
    duration, packets = ffprobe_video(path, run)
    times = ffprobe_frame_times(path, run)
    workdir = Path(workdir)
    if len(times) < UNIFORM_N:
        indices, stamps, mode = list(range(len(times))), [None] * len(times), "ALL_FRAMES_LT8"
    else:
        stamps = uniform_timestamps(duration)
        indices, mode = frames_at(times, stamps), "UNIFORM_8"
    unique = sorted(set(indices))
    expr = "+".join(f"eq(n\\,{i})" for i in unique)
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf",
             f"select='{expr}'", "-vsync", "passthrough", "-pix_fmt", "rgb24", "-f", "image2",
             "-vcodec", "png", str(workdir / "sel_%d.png")])
    files = sorted(workdir.glob("sel_*.png"), key=lambda p: int(p.stem.split("_")[1]))
    if r.returncode or len(files) != len(unique):
        raise ClipFailure(DECODE_ERROR, f"ffmpeg extracted {len(files)}/{len(unique)} frames: "
                                        f"{r.stderr.strip()[:200]}")
    png = dict(zip(unique, files))
    out = [(png[i], ts, i) for i, ts in zip(indices, stamps)]
    return out, {"duration_s": duration, "packets": packets, "frames_decoded": len(times),
                 "frame_times_s": [times[i] for i in indices], "mode": mode}


def extract_d3_window(path, workdir, run=_run):
    """DETERMINISTIC_FIXED_WINDOW: PNG frames of [0, 3) s at 8 fps; (dir, n_decoded)."""
    duration, packets = ffprobe_video(path, run)
    workdir = Path(workdir)
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{D3_WINDOW_START_S}", "-t",
             f"{D3_WINDOW_S}", "-i", str(path), "-map", "0:v:0", "-vf", f"fps={D3_FPS}",
             "-pix_fmt", "rgb24", "-f", "image2", "-vcodec", "png", str(workdir / "%d.png")])
    n = len(list(workdir.glob("*.png")))
    if r.returncode:
        raise ClipFailure(DECODE_ERROR, f"ffmpeg window: {r.stderr.strip()[:200]}")
    if n == 0:
        raise ClipFailure(DECODE_ERROR, "the window decoded zero frames")
    used = d3_frames_used(n)
    if used is None:
        raise ClipNotApplicable(TOO_FEW_FRAMES, f"window [0, 3) s @ 8 fps yields {n} frames (< 8)")
    return workdir, n, used, {"duration_s": duration, "packets": packets}


# --- adapters (inside the container) ----------------------------------------------------------

def _finite(x):
    return isinstance(x, float) and math.isfinite(x)


WEIGHTS_NOT_LOADED = "PIN_WEIGHTS_NOT_LOADED"


def check_encoder_loaded(info):
    """Every X-CLIP vision tensor must come from the pinned checkpoint, none freshly initialised.

    The checkpoint is a full XCLIPModel, so its text/prompt/MIT tensors are expected to be
    unused; an unused `vision_model.*` tensor, a missing or a mismatched key is NOT_RUNNABLE.
    """
    missing = list(info.get("missing_keys") or [])
    mismatched = list(info.get("mismatched_keys") or [])
    unused_vision = [k for k in info.get("unexpected_keys") or [] if k.startswith("vision_model.")]
    if missing or mismatched or unused_vision or info.get("error_msgs"):
        raise NotRunnable(WEIGHTS_NOT_LOADED, f"X-CLIP vision weights not loaded from the pinned "
                                              f"checkpoint: {len(missing)} missing, "
                                              f"{len(mismatched)} mismatched, {len(unused_vision)} "
                                              f"vision tensors unused (e.g. "
                                              f"{(missing + unused_vision)[:2]})")
    return {"missing_keys": 0, "mismatched_keys": 0, "unused_vision_keys": 0,
            "unused_non_vision_keys": len(info.get("unexpected_keys") or [])}


class D3Runner:
    candidate_id = D3

    def __init__(self, cache_root, manifest, device):
        import torch
        import torch.nn as nn
        from transformers import XCLIPVisionModel
        c = manifest["candidates"][D3]
        repo = Path(cache_root) / c["code"]["cache_path"]
        sys.path.insert(0, str(repo))
        from data.datasets import read_video, set_preprocessing  # upstream, verbatim
        from models.D3_model import D3_model  # upstream, verbatim
        snapshot = (Path(cache_root) / c["weights"][0]["cache_path"]).parent
        model = D3_model.__new__(D3_model)  # upstream __init__ would fetch an unpinned encoder
        nn.Module.__init__(model)
        model.loss_type, model.encoder_type = "l2", "XCLIP-16"
        model.encoder, info = XCLIPVisionModel.from_pretrained(
            str(snapshot), local_files_only=True, dtype=torch.float32, output_loading_info=True)
        self.loading_info = check_encoder_loaded(info)
        self.model = model.to(device).eval()
        self.read_video, self.trans = read_video, set_preprocessing(None, None)
        self.device, self.torch = device, torch

    def score(self, path, workdir):
        win, n, used, probe = extract_d3_window(path, workdir)
        frames = self.read_video(str(win), trans=self.trans)  # (used, 3, 224, 224)
        if frames.shape[0] != used:
            raise ClipFailure(RUNTIME_EXCEPTION, f"read_video returned {frames.shape[0]} frames, "
                                                 f"expected {used}")
        with self.torch.no_grad():
            _, _, std = self.model(frames.unsqueeze(0).to(self.device))
        raw = float(std[0].item())
        if not _finite(raw):
            raise ClipFailure(NON_FINITE, f"dis_2nd_std = {raw}")
        units = [{"index": 0, "frame_or_window_span": f"window_0.0s_3.0s_{used}frames",
                  "raw_score": raw, "ai_positive_score": -raw}]
        meta = {"frame_indices": list(range(used)),
                "frame_timestamps_s": [round(i / D3_FPS, 6) for i in range(used)],
                "frames_decoded_in_window": n, **probe}
        return units, meta


def pinned_hub_resolver(local_backbone):
    """Stand-in for upstream's unpinned `hf_hub_download` (R4): the one pinned file, or refuse."""
    def pinned_hf_hub_download(repo_id, filename, *args, **kwargs):
        if (repo_id, filename) != (LAION_REPO, LAION_FILE) or args or kwargs:
            raise NotRunnable(PIN_REVISION, f"unpinned hub request {repo_id}/{filename} "
                                            f"{args} {kwargs}")
        return str(local_backbone)
    return pinned_hf_hub_download


def grip_transform(patch_size, norm):
    """Upstream main.py's transform list: Clip224 -> Resize+CenterCrop; null -> none (native)."""
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Resize
    tf = []
    if patch_size == "Clip224":
        tf += [Resize(224, interpolation=InterpolationMode.BICUBIC), CenterCrop((224, 224))]
    elif patch_size is not None:
        raise NotRunnable(PROTOCOL_MISMATCH, f"patch_size {patch_size!r} is not frozen")
    tf.append(norm)
    return Compose(tf)


class GripRunner:
    def __init__(self, candidate_id, cache_root, manifest, device):
        import huggingface_hub
        import torch
        import yaml
        self.candidate_id = candidate_id
        c = manifest["candidates"][candidate_id]
        repo = Path(cache_root) / c["code"]["cache_path"]
        weights = {w["file"]: Path(cache_root) / w["cache_path"] for w in c["weights"]}
        if candidate_id == CLIPDET:  # R4: verified local file, never the hub
            huggingface_hub.hf_hub_download = pinned_hub_resolver(weights[LAION_FILE])
        sys.path.insert(0, str(repo))
        from networks import create_architecture, load_weights  # upstream, verbatim
        from utils.processing import make_normalize  # upstream, verbatim
        model_name = GRIP_MODEL[candidate_id]
        cfg = yaml.safe_load((repo / "weights" / model_name / "config.yaml").read_text())
        if cfg["patch_size"] != GRIP_PATCH[candidate_id]:
            raise NotRunnable(PROTOCOL_MISMATCH, f"config patch_size {cfg['patch_size']!r}")
        head = weights[f"weights/{model_name}/{cfg['weights_file']}"]
        self.model = load_weights(create_architecture(cfg["arch"]), str(head)).to(device).eval()
        self.transform = grip_transform(cfg["patch_size"], make_normalize(cfg["norm_type"]))
        self.device, self.torch, self.cfg = device, torch, cfg

    def llr(self, png):
        from PIL import Image
        np = _np()
        x = self.transform(Image.open(png).convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            out = self.model(x).cpu().numpy()
        if out.shape[1] == 1:
            out = out[:, 0]
        elif out.shape[1] == 2:
            out = out[:, 1] - out[:, 0]
        else:
            raise ClipFailure(RUNTIME_EXCEPTION, f"unexpected output shape {out.shape}")
        logit = np.mean(out, (1, 2)) if out.ndim > 1 else out
        return float(logit[0]), tuple(int(v) for v in x.shape[-2:])

    def score(self, path, workdir):
        frames, probe = extract_uniform_frames(path, workdir)
        units, sizes = [], []
        for k, (png, ts, fi) in enumerate(frames):
            v, hw = self.llr(png)
            if not _finite(v):
                raise ClipFailure(NON_FINITE, f"sample {k} (frame {fi}) LLR = {v}")
            sizes.append(list(hw))
            span = f"t{ts:.6f}s_frame{fi}" if ts is not None else f"frame{fi}"
            units.append({"index": k, "frame_or_window_span": span, "raw_score": v,
                          "ai_positive_score": v})
        meta = {"frame_indices": [fi for _, _, fi in frames],
                "frame_timestamps_s": [ts for _, ts, _ in frames],
                "model_input_hw": sizes, **probe}
        return units, meta


def verify_candidate_in_container(cid, manifest, cache_root):
    """Commit, upstream file hashes and weight SHA-256 against the seal; NotRunnable if not."""
    c = manifest["candidates"].get(cid)
    if c is None or c.get("pin_status") != "VERIFIED":
        raise NotRunnable((c or {}).get("error_code") or PIN_COMMIT,
                          (c or {}).get("error_detail") or "candidate not verified in prepare")
    repo = Path(cache_root) / c["code"]["cache_path"]
    head = git_head(repo)
    if head != EXPECTED_PINS[cid]["code"][1] or c["code"]["commit"] != head:
        raise NotRunnable(PIN_COMMIT, f"{repo} HEAD {head}, pinned {EXPECTED_PINS[cid]['code'][1]}")
    for rel, sha in c["upstream_files_sha256"].items():
        p = repo / rel
        if not p.is_file() or sha256_file(p) != sha:
            raise NotRunnable(PIN_COMMIT, f"upstream file {rel} differs from the sealed hash")
    pinned = {(k, r, v, p): s for k, r, v, p, s in EXPECTED_PINS[cid]["weights"]}
    for w in c["weights"]:
        key = (w["kind"], w["repo"], w["revision"], w["file"])
        if key not in pinned:
            raise NotRunnable(PIN_REVISION, f"{key} is not a pinned artifact")
        p = Path(cache_root) / w["cache_path"]
        if not p.is_file():
            raise NotRunnable(MISSING_ARTIFACT, f"{w['cache_path']} missing")
        got = sha256_file(p)
        if got != pinned[key] or got != w["sha256"]:
            raise NotRunnable(PIN_SHA256, f"{w['file']} sha256 {got} != pinned {pinned[key]}")
    if len(c["weights"]) != len(pinned):
        raise NotRunnable(MISSING_ARTIFACT, "not every pinned weight is present")
    for a in c.get("aux_files", []):
        p = Path(cache_root) / a["cache_path"]
        if not p.is_file() or sha256_file(p) != a["sha256"]:
            raise NotRunnable(PIN_SHA256, f"{a['file']} differs from the sealed hash")
    return c


def score_result(cid, status, device, *, error_code=None, error_detail=None, units=None,
                 runtime_s=None, peak_vram_mb=None, metadata=None):
    units = units or []
    if status == SUCCESS:
        video = video_score_of(cid, units)
        if not (_finite(video) and units and all(_finite(u["ai_positive_score"]) for u in units)):
            status, error_code, error_detail, video = FAILED, NON_FINITE, "non-finite score", None
            units = []
    else:
        video, units = None, []
    return {"candidate_id": cid, "status": status, "error_code": error_code,
            "error_detail": error_detail, "device": device, "score_orientation": "AI_POSITIVE",
            "unit_scores": units, "video_score": video, "runtime_s": runtime_s,
            "peak_vram_mb": peak_vram_mb, "metadata": metadata or {}}


def score_clip(runner, cid, path, device, base_meta, torch_mod=None):
    """One clip through one runner, classified into exactly one of the four states."""
    cuda = device.startswith("cuda") and torch_mod is not None
    if cuda:
        torch_mod.cuda.synchronize()
        torch_mod.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    meta = dict(base_meta)
    with tempfile.TemporaryDirectory(prefix="r19t2_") as wd:
        try:
            units, m = runner.score(path, wd)
            status, code, detail = SUCCESS, None, None
            meta.update(m)
        except ClipNotApplicable as e:
            units, status, code, detail = [], NOT_APPLICABLE, e.code, e.detail
        except ClipFailure as e:
            units, status, code, detail = [], FAILED, e.code, e.detail
        except NotRunnable:
            raise
        except Exception as e:  # noqa: BLE001 - classify, never crash the whole run
            oom = type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()
            units, status = [], FAILED
            code = CUDA_OOM if oom and cuda else RUNTIME_EXCEPTION
            detail = f"{type(e).__name__}: {str(e)[:300]}"
    if cuda:
        torch_mod.cuda.synchronize()
    runtime = round(time.perf_counter() - t0, 3)
    vram = round(torch_mod.cuda.max_memory_allocated() / 1048576, 1) if cuda else None
    return score_result(cid, status, device, error_code=code, error_detail=detail, units=units,
                        runtime_s=runtime, peak_vram_mb=vram, metadata=meta)


def worker(cid, run_index, clips, cache_root=None, corpus_root=None, manifest_path=MANIFEST):
    """In-container entry: isolation -> seals -> pins -> model -> clips. Returns a JSON dict."""
    require_admitted(cid)
    cache_root = Path(cache_root or os.environ.get("R19_CACHE", CONTAINER_CACHE))
    corpus_root = Path(corpus_root or os.environ.get("R19_CORPUS", CONTAINER_CORPUS))
    device = DEVICE[cid]
    out = {"candidate_id": cid, "run": run_index, "isolation": None, "model_load_s": None,
           "results": [], "candidate_status": None}

    def all_not_runnable(code, detail):
        out["candidate_status"] = {"status": NOT_RUNNABLE, "error_code": code,
                                   "error_detail": detail}
        out["results"] = [dict(score_result(cid, NOT_RUNNABLE, device, error_code=code,
                                            error_detail=detail), sha256=c["sha256"],
                               role=c["role"]) for c in clips]
        return out

    try:
        out["isolation"] = check_network_isolation()
        manifest = json.loads(Path(manifest_path).read_text())
        verify_manifest_seal(manifest)
        verify_candidate_in_container(cid, manifest, cache_root)
    except NotRunnable as e:
        return all_not_runnable(e.code, e.detail)
    except Refusal as e:
        return all_not_runnable(PROTOCOL_MISMATCH, str(e))
    try:
        import random

        import numpy as np
        import torch
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.set_num_threads(CPU_THREADS)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise NotRunnable(CUDA_UNAVAILABLE, "cuda device pinned but unavailable (no CPU "
                                                "substitution)")
        t0 = time.perf_counter()
        runner = D3Runner(cache_root, manifest, device) if cid == D3 else \
            GripRunner(cid, cache_root, manifest, device)
        out["model_load_s"] = round(time.perf_counter() - t0, 3)
    except NotRunnable as e:
        return all_not_runnable(e.code, e.detail)
    except Exception as e:  # noqa: BLE001
        return all_not_runnable(MODEL_CONSTRUCTION, f"{type(e).__name__}: {str(e)[:300]}")
    c = manifest["candidates"][cid]
    versions = manifest["container_image"]["library_versions"]
    base_meta = {"candidate_id": cid, "code_commit": c["code"]["commit"],
                 "weights_sha256": {w["file"]: w["sha256"] for w in c["weights"]},
                 "backbone_revisions": {w["repo"]: w["revision"] for w in c["weights"]
                                        if w["kind"] == "hf"},
                 "frame_policy": FRAME_POLICY_ID[cid], "decode_backend":
                 "ffmpeg_lossless_png_rgb24", "network_isolated": True,
                 "preprocessing_params": PREPROCESSING[cid],
                 "video_score_aggregation": AGGREGATION[cid],
                 "library_versions": {k: versions[k] for k in ("torch", "transformers", "timm",
                                                               "open_clip_torch", "torchvision",
                                                               "albumentations")},
                 "manifest_sha256": manifest["manifest_sha256"]}
    for clip in clips:
        r = score_clip(runner, cid, corpus_root / clip["canonical_path"], device, base_meta,
                       torch_mod=torch)
        out["results"].append(dict(r, sha256=clip["sha256"], role=clip["role"]))
    out["candidate_status"] = {"status": "RUNNABLE", "error_code": None, "error_detail": None}
    return out


# --- smoke (host side) ------------------------------------------------------------------------

RESULT_MARK = "R19T2_RESULT "


def census(results):
    c = {f"{s.lower()}_count": 0 for s in STATUSES}
    for r in results:
        if r["status"] not in STATUSES:
            raise Refusal(f"unknown status {r['status']!r}")
        c[f"{r['status'].lower()}_count"] += 1
    return c


def eligible_for_t3(c):
    """Fix 3, exactly: not_runnable == 0 and failed == 0 and success >= 1."""
    return c["not_runnable_count"] == 0 and c["failed_count"] == 0 and c["success_count"] >= 1


def determinism(run1, run2):
    """Per clip present in both runs: identical status and bit-identical scores."""
    by1 = {r["sha256"]: r for r in run1}
    rows, ok = [], True
    for r2 in run2:
        r1 = by1.get(r2["sha256"])
        if r1 is None:
            continue
        row = {"sha256": r2["sha256"], "role": r2["role"],
               "status_run_1": r1["status"], "status_run_2": r2["status"]}
        if r1["status"] != r2["status"] or r1["error_code"] != r2["error_code"]:
            row.update(identical=False, max_abs_diff=None)
        elif r1["status"] == SUCCESS:
            a = [u["raw_score"] for u in r1["unit_scores"]] + [r1["video_score"]]
            b = [u["raw_score"] for u in r2["unit_scores"]] + [r2["video_score"]]
            a += [u["ai_positive_score"] for u in r1["unit_scores"]]
            b += [u["ai_positive_score"] for u in r2["unit_scores"]]
            if len(a) != len(b):
                row.update(identical=False, max_abs_diff=None)
            else:
                diff = max(abs(x - y) for x, y in zip(a, b))
                row.update(identical=[x.hex() for x in a] == [y.hex() for y in b],
                           max_abs_diff=diff)
        else:
            row.update(identical=True, max_abs_diff=None)
        ok = ok and row["identical"] and row["max_abs_diff"] in (None, 0.0)
        rows.append(row)
    return {"clips_compared": len(rows), "all_identical": bool(rows) and ok, "rows": rows}


def run_container(cmd, name, timeout_s):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "stop", name], capture_output=True)
        return None, "timeout"
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith(RESULT_MARK)), None)
    if line is None:
        return None, f"exit {r.returncode}: {(r.stderr or '').strip()[-400:]}"
    return json.loads(line[len(RESULT_MARK):]), None


def runs_for(candidate_id):
    """Plan G_T2_4: run_2 repeats all 3 clips on GPU, only smoke clip 1 on CPU-bound Corvi."""
    return {1: [0, 1, 2], 2: [0] if candidate_id == CORVI else [0, 1, 2]}


def probe_dev_resolutions(records, corpus=CORPUS, run=_run):
    """Header-only (ffprobe) width x height of every DEV clip, for the budget projection."""
    mp = []
    for r in records:
        q = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height", "-of", "csv=p=0", str(Path(corpus) / r["canonical_path"])])
        try:
            w, h = (int(v) for v in q.stdout.strip().split(",")[:2])
            mp.append(w * h / 1e6)
        except ValueError:
            mp.append(None)
    return mp


def project_budget(cid, exec_rows, model_load_s, dev_mpix):
    ok = [r for r in exec_rows if r["status"] == SUCCESS]
    if not ok:
        return {"basis": "no SUCCESS smoke execution", "projected_dev_155_hours": None}
    mean_clip = sum(r["runtime_s"] for r in ok) / len(ok)
    out = {"smoke_success_clips": len(ok), "mean_runtime_s_per_clip": round(mean_clip, 3),
           "model_load_s": model_load_s}
    known = [m for m in dev_mpix if m is not None]
    if cid == CORVI and known:
        px = [r["metadata"]["model_input_hw"] for r in ok]
        frames_mpix = sum(h * w / 1e6 for hw in px for h, w in hw)
        s_per_mpix_frame = sum(r["runtime_s"] for r in ok) / frames_mpix
        total = sum(UNIFORM_N * m for m in known) * s_per_mpix_frame
        total += (len(dev_mpix) - len(known)) * mean_clip  # unreadable header: smoke mean
        out.update(basis="CPU runtime scales with native frame pixels: s per megapixel-frame "
                         "from smoke x 8 frames x each DEV clip's ffprobe resolution",
                   s_per_megapixel_frame=round(s_per_mpix_frame, 3),
                   dev_clips_with_resolution=len(known))
    else:
        total = mean_clip * DEV_CASES
        out["basis"] = "mean smoke runtime per clip x 155 DEV clips (+ one model load)"
    out["projected_dev_155_hours"] = round((total + (model_load_s or 0)) / 3600, 2)
    return out


def smoke(manifest_path=MANIFEST, out_path=SMOKE, timeout_s=4 * 3600, launch=run_container):
    manifest = json.loads(Path(manifest_path).read_text())
    msha = verify_manifest_seal(manifest)
    pins = verify_pins()
    clips = manifest["smoke_selection"]["clips"]
    dev = load_partition(t3.DEV)
    if select_smoke_clips(dev) != clips:
        raise Refusal("the sealed smoke clips differ from the deterministic DEV selection")
    for c in clips:  # corpus identity; read-only
        if sha256_file(CORPUS / c["canonical_path"]) != c["sha256"]:
            raise Refusal(f"corpus file for {c['sha256'][:12]} does not match its sha256")
    dev_mpix = probe_dev_resolutions(dev)
    per = {}
    for cid in ADMITTED:
        runs, isolation, loads, cmds = {}, [], {}, {}
        for run_index, idx in runs_for(cid).items():
            sel = [clips[i] for i in idx]
            name = f"r19t2-{cid.lower().replace('_', '-')}-run{run_index}"
            cmd = docker_command(cid, run_index, json.dumps(sel), name)
            cmds[run_index] = " ".join(cmd[:cmd.index(IMAGE) + 1]) + " ..."
            got, err = launch(cmd, name, timeout_s)
            if got is None:
                got = {"isolation": None, "model_load_s": None, "results": [
                    dict(score_result(cid, NOT_RUNNABLE, DEVICE[cid], error_code=WORKER_ERROR,
                                      error_detail=err), sha256=c["sha256"], role=c["role"])
                    for c in sel]}
            runs[run_index] = got["results"]
            isolation.append(got["isolation"])
            loads[run_index] = got["model_load_s"]
        executions = runs[1] + runs[2]
        cen = census(executions)
        det = determinism(runs[1], runs[2])
        vram = [r["peak_vram_mb"] for r in executions if r["peak_vram_mb"] is not None]
        peak = max(vram) if vram else None
        gpu = DEVICE[cid].startswith("cuda")
        gates = {
            "G_T2_1_pins_seal_protocol": manifest["candidates"][cid]["pin_status"] == "VERIFIED"
            and cen["not_runnable_count"] == 0,
            "G_T2_2_network_isolation": all(i and i.get("network_isolated") for i in isolation),
            "G_T2_3_status_and_t3_eligibility": eligible_for_t3(cen),
            "G_T2_4_repeat_run_determinism": det["all_identical"],
            "G_T2_5_hardware": (peak is not None and peak <= VRAM_LIMIT_MB) if gpu else
            (cen["success_count"] >= 1 and all(r["error_code"] != CUDA_OOM for r in executions)),
        }
        per[cid] = {
            "candidate_id": cid, "detector_family": FAMILY[cid], "device": DEVICE[cid],
            "runs": {str(k): v for k, v in runs.items()},
            "run_plan": {str(k): [clips[i]["role"] for i in v] for k, v in runs_for(cid).items()},
            "docker_command_prefix": cmds, "isolation": isolation,
            "model_load_s": {str(k): v for k, v in loads.items()},
            "census_all_executions": cen,
            "census_run_1": census(runs[1]),
            "eligible_for_t3": eligible_for_t3(cen),
            "determinism": det,
            "peak_vram_mb": peak, "vram_limit_mb": VRAM_LIMIT_MB if gpu else None,
            "budget_projection": project_budget(cid, runs[1], loads.get(1), dev_mpix),
            "gates": gates,
            "smoke_gate_passed": all(gates.values()),
        }
    payload = {
        "schema_version": SCHEMA_SMOKE, "task_id": TASK_ID, "authority": AUTHORITY,
        "manifest_sha256": msha, "shortlist_sha256": pins["shortlist"]["shortlist_sha256"],
        "partition": t3.DEV, "smoke_clips": clips, "candidates": per,
        "G_T2_6_fail_closed_guards": "proven by scripts/eval/tests/test_r19_t2_integrate.py "
                                     "(unit tests; not a runtime gate)",
        "scope": "engineering smoke only (ruling D4): no AUROC, AUPRC, ROC, TPR/FPR, separation, "
                 "ranking, threshold, tuning or candidate drop is computed from these scores",
        "locked_test_loaded": False, "val_loaded": False,
        "production_ruleset": RULESET,
    }
    assert_no_discrimination_metrics(payload)
    payload["smoke_sha256"] = canonical_sha256(payload, key="smoke_sha256")
    BASELINES.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(t1.dumps(payload))
    return payload


def assert_no_discrimination_metrics(obj, path=""):
    """D4: refuse any key that looks like a discrimination or ranking metric."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            low = str(k).lower()
            if any(low == m or low.startswith(m + "_") or low.endswith("_" + m)
                   for m in FORBIDDEN_METRIC_KEYS):
                raise Refusal(f"S6: discrimination/ranking key {path}/{k} in smoke output")
            assert_no_discrimination_metrics(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_discrimination_metrics(v, f"{path}[{i}]")
    return True


# --- report -----------------------------------------------------------------------------------

def _fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def render_report(manifest, sm):
    L = []
    a = L.append
    a("# R19-T2 — Evaluation-Only Candidate Integration: Engineering Smoke Report\n")
    a(f"Authority: {AUTHORITY}.  ")
    a(f"Manifest `manifest_sha256`: `{manifest['manifest_sha256']}`.  ")
    a(f"Smoke results `smoke_sha256`: `{sm['smoke_sha256']}`.  ")
    a(f"Shortlist `shortlist_sha256`: `{sm['shortlist_sha256']}`.  ")
    a("Status: **STOPPED BEFORE COMMIT, awaiting Architect FINAL PASS.**\n")
    a("> Engineering smoke only (ruling D4). No AUROC, AUPRC, ROC, TPR/FPR, separation or "
      "ranking was computed. The scores below are integration telemetry on 3 clips; they are "
      "not evidence of detection performance, and they must not be compared across candidates "
      "or roles.\n")
    a("## 1. Outcome\n")
    a("| Candidate | Family | Device | SUCCESS | N/A | FAILED | NOT_RUNNABLE | eligible_for_t3 | "
      "deterministic | peak VRAM MB | projected DEV h | all smoke gates |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cid in ADMITTED:
        p = sm["candidates"][cid]
        c = p["census_all_executions"]
        a(f"| `{cid}` | {p['detector_family']} | {p['device']} | {c['success_count']} | "
          f"{c['not_applicable_count']} | {c['failed_count']} | {c['not_runnable_count']} | "
          f"**{_fmt(p['eligible_for_t3'])}** | {_fmt(p['determinism']['all_identical'])} | "
          f"{_fmt(p['peak_vram_mb'], 1)} | {_fmt(p['budget_projection']['projected_dev_155_hours'], 2)} | "
          f"{_fmt(p['smoke_gate_passed'])} |")
    a("\nCensus counts every execution (run 1 + run 2). `eligible_for_t3` = not_runnable == 0 "
      "and failed == 0 and success >= 1 (Fix 3).\n")
    a("## 2. Gates G_T2_1 – G_T2_5\n")
    a("| Candidate | " + " | ".join(next(iter(sm["candidates"].values()))["gates"]) + " |")
    a("|---|" + "---|" * len(next(iter(sm["candidates"].values()))["gates"]))
    for cid in ADMITTED:
        g = sm["candidates"][cid]["gates"]
        a(f"| `{cid}` | " + " | ".join(_fmt(v) for v in g.values()) + " |")
    a(f"\nG_T2_6 (fail-closed guards): {sm['G_T2_6_fail_closed_guards']}.\n")
    a("## 3. Pins, seals and frozen protocol (G_T2_1)\n")
    v = manifest["verification"]
    a(f"- R19-T1 shortlist seal `{v['shortlist']['shortlist_sha256']}` verified; file bytes "
      f"`{v['shortlist']['file_sha256_observed']}` (observed; T1 is not committed yet).")
    for k, d in v["r18"]["frozen_file_sha256"].items():
        a(f"- `{k}` file `{d}`")
    a(f"- `r18_t3_freeze` internal `manifest_sha256` `{v['r18']['r18_t3_manifest_sha256']}`; "
      f"LOCKED_TEST {v['r18']['locked_test_status']['state']} "
      f"({v['r18']['locked_test_status']['cases_preserved']}/"
      f"{v['r18']['locked_test_status']['clusters_preserved']}), not loaded.")
    a(f"- Production ruleset `{v['production']['active_ruleset_version']}` "
      f"({v['production']['ruleset_introspection']}); thresholds unmodified.\n")
    a("| Candidate | Code commit | Weight file | SHA-256 (verified) | Revision |")
    a("|---|---|---|---|---|")
    for cid in ADMITTED:
        c = manifest["candidates"][cid]
        for w in c["weights"]:
            a(f"| `{cid}` | `{c['code']['commit'][:12]}` | `{w['file']}` | `{w['sha256'][:16]}…` | "
              f"`{w['revision'][:12]}` |")
        if c["pin_status"] != "VERIFIED":
            a(f"| `{cid}` | **{c['pin_status']}** | {c['error_code']} | {c['error_detail']} | |")
    img = manifest["container_image"]
    lv = img["library_versions"]
    a(f"\nImage `{img['tag']}` `{img['image_id']}` (base `{img['base_image']}` "
      f"`{img['base_image_id'][:19]}`; Dockerfile sha256 `{img['dockerfile_sha256'][:16]}…`): "
      f"torch {lv['torch']} (CUDA {lv['torch_cuda']}), torchvision {lv['torchvision']}, "
      f"transformers {lv['transformers']}, open_clip_torch {lv['open_clip_torch']}, timm "
      f"{lv['timm']}, albumentations {lv['albumentations']}, numpy {lv['numpy']}. Not referenced "
      f"by any compose file.\n")
    a("Frozen before inference (Fix 1): `DETERMINISTIC_UNIFORM_8_PNG` "
      "(t_k = (k + 0.5)·D/8, lossless PNG, native resolution) for clipdet and Corvi2023; "
      "`DETERMINISTIC_FIXED_WINDOW` (0.0 s start, 3.0 s, 8 fps, lossless PNG, first 16 / 8 "
      "frames, < 8 → NOT_APPLICABLE) for D3.\n")
    a("## 4. Network isolation (G_T2_2)\n")
    for cid in ADMITTED:
        p = sm["candidates"][cid]
        iso = [i for i in p["isolation"] if i]
        a(f"- `{cid}`: {len(iso)}/{len(p['isolation'])} containers verified isolated "
          f"(interfaces {iso[0]['interfaces'] if iso else '—'}, outbound connect "
          f"{iso[0]['outbound_connect'] if iso else '—'}). Command: "
          f"`{p['docker_command_prefix']['1']}`")
    a("")
    a("## 5. Smoke executions\n")
    a("Clips (selected by metadata before any detector ran, plan §4.2):\n")
    for c in sm["smoke_clips"]:
        a(f"- {c['role']}: `{c['sha256'][:12]}` ({c['generator_family'] or 'real'}, "
          f"`{c['canonical_path']}`)")
    a("")
    a("| Candidate | Run | Role | Status | Error | units | video_score | runtime s | peak VRAM MB |")
    a("|---|---|---|---|---|---|---|---|---|")
    for cid in ADMITTED:
        for run_index, rows in sm["candidates"][cid]["runs"].items():
            for r in rows:
                a(f"| `{cid}` | {run_index} | {r['role']} | {r['status']} | "
                  f"{r['error_code'] or ''} | {len(r['unit_scores'])} | "
                  f"{_fmt(r['video_score'], 6)} | {_fmt(r['runtime_s'], 2)} | "
                  f"{_fmt(r['peak_vram_mb'], 1)} |")
    a("")
    a("## 6. Repeat-run determinism (G_T2_4)\n")
    for cid in ADMITTED:
        d = sm["candidates"][cid]["determinism"]
        diffs = [r["max_abs_diff"] for r in d["rows"]]
        a(f"- `{cid}`: {d['clips_compared']} clip(s) compared, bit-identical "
          f"{_fmt(d['all_identical'])}, max_abs_diff {diffs}")
    a("")
    a("## 7. Hardware and DEV budget (G_T2_5)\n")
    for cid in ADMITTED:
        p = sm["candidates"][cid]
        b = p["budget_projection"]
        a(f"- `{cid}` ({p['device']}): peak VRAM {_fmt(p['peak_vram_mb'], 1)} MB "
          f"(limit {_fmt(p['vram_limit_mb'], 0)}), model load {p['model_load_s']} s, "
          f"mean {_fmt(b.get('mean_runtime_s_per_clip'), 2)} s/clip → projected DEV 155-clip "
          f"**{_fmt(b['projected_dev_155_hours'], 2)} h** ({b['basis']}).")
    a("")
    a("## 8. Deviations from the plan text and notes for the Architect\n")
    for note in REPORT_NOTES:
        a(f"- {note}")
    a("")
    a("## 9. Scope and what was not touched\n")
    a("- Only DEV was loaded (3 clips scored; 155 DEV headers ffprobed for the budget). VAL and "
      "LOCKED_TEST were never loaded.")
    a("- No change to `apps/*`, DB, `docker-compose*.yml`, ruleset r9-v5.0.0 or thresholds; the "
      "corpus is mounted read-only.")
    a("- Weights and third-party repos live in `~/deepguard-r19-cache/`, outside the git tree.")
    a("- Nothing was committed or staged.")
    return "\n".join(L) + "\n"


REPORT_NOTES = [
    "**D3 forward follows the pinned upstream code, not the plan's §3.3 paraphrase.** The plan "
    "describes L2-normalised features, a vector second difference and then a norm. Upstream "
    "`models/D3_model.py` @ c798fbc5 with `loss_type='l2'` (the R19-T1 binding configuration) "
    "computes the scalar ||f_t − f_{t+1}||₂ of raw `pooler_output`, the scalar difference of "
    "consecutive distances and `torch.std`. R4 forbids substituting anything for the pinned "
    "code, so the upstream `forward` runs verbatim. The fixed orientation −dis_2nd_std is "
    "unchanged.",
    "**D3 frames are fed in BGR order.** Upstream `read_video` loads frames with `cv2.imread`, "
    "so it runs verbatim on the lossless PNGs. The plan's `decode_backend` label "
    "`ffmpeg_lossless_png_rgb24` describes the PNG files on disk.",
    "**Smoke case id = sha256.** The freeze records have no `case_id`; R18 tooling identifies "
    "cases by sha256, so 'lexicographically first' is by sha256.",
    "**Census covers every execution** (run 1 + run 2), so a FAILED repeat also blocks "
    "`eligible_for_t3`. `eligible_for_t3` is exactly the Fix 3 formula. Determinism and VRAM "
    "are reported as separate gates, not folded into it.",
    "**Corvi budget** scales the measured CPU seconds per megapixel-frame by each DEV clip's "
    "native resolution, read with ffprobe from headers only (no decode, no scoring).",
    "**Image** derives from `deepguard-api-worker:latest`. It swaps CPU torch 2.13.0 for the "
    "identical-version cu126 build and adds open_clip_torch 4.2.2, timm 1.0.31 and "
    "albumentations 2.0.8 (D3 upstream's pin). numpy, opencv, pandas and scipy stay at the "
    "base's versions. The XCLIP encoder is loaded with dtype=float32, which was upstream's "
    "default.",
    "**transformers is pinned to D3 upstream's 4.57.0** (with huggingface_hub 0.36.2 and "
    "tokenizers 0.22.2), not the base's 5.16.1. A pre-smoke container check on a synthetic "
    "frame (no corpus) showed that under 5.16.1 `XCLIPVisionModel.from_pretrained` matches none "
    "of the pinned checkpoint's 343 `vision_model.*` tensors: the encoder would run randomly "
    "initialised, with finite, repeatable scores that no smoke gate would catch. The D3 "
    "adapter now refuses construction (NOT_RUNNABLE `PIN_WEIGHTS_NOT_LOADED`) unless every "
    "vision tensor loads from the pinned file.",
    "**DETERMINISTIC_UNIFORM_8_PNG frame-at-timestamp rule.** The plan fixes t_k but not the "
    "seek semantics. `ffmpeg -ss t` returns the first frame with pts ≥ t, which yields no "
    "frame for the last midpoints of an 8–15-frame clip. That would be a spurious FAILED. The "
    "sealed rule takes the frame displayed at t_k: the last decoded frame with presentation "
    "time ≤ t_k, from `ffprobe -show_frames`, extracted in one decode pass. The '< 8 frames' "
    "rule counts decoded frames, as the plan states. t_k, the frame count, PNG and native "
    "resolution are unchanged. This was fixed before the seal and before any clip was scored.",
    "**X-CLIP `config.json`** is not SHA-pinned by R19-T1. It is fetched at the pinned revision "
    "and hash-frozen in the manifest.",
]


def report(manifest_path=MANIFEST, smoke_path=SMOKE, out=REPORT):
    manifest = json.loads(Path(manifest_path).read_text())
    verify_manifest_seal(manifest)
    sm = json.loads(Path(smoke_path).read_text())
    if sm.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise Refusal("smoke results were produced under a different manifest")
    if canonical_sha256(sm, key="smoke_sha256") != sm.get("smoke_sha256"):
        raise Refusal("smoke_sha256 does not match the smoke results")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(render_report(manifest, sm))
    return out


# --- CLI --------------------------------------------------------------------------------------

def cmd_verify(args):
    rec = verify_pins()
    print(json.dumps({"shortlist_sha256": rec["shortlist"]["shortlist_sha256"],
                      "r18_verified": rec["r18"]["verified"],
                      "ruleset": rec["production"]["active_ruleset_version"]}, indent=1))
    return rec


def cmd_prepare(args):
    pins = verify_pins()
    cache = Path(args.cache_dir)
    if cache.resolve().is_relative_to(REPO.resolve()):
        raise Refusal("S7: the cache must be outside the git working tree")
    candidates = [candidate_preparation(cid, root=cache) for cid in ADMITTED]
    try:
        image = ensure_image(root=cache)
    except NotRunnable as e:
        image = {"tag": IMAGE, "error_code": e.code, "error_detail": e.detail,
                 "library_versions": {}}
        for c in candidates:
            if c["pin_status"] == "VERIFIED":
                c.update(pin_status=NOT_RUNNABLE, error_code=e.code, error_detail=e.detail)
    clips = select_smoke_clips(load_partition(t3.DEV))
    manifest = build_manifest(pins, candidates, image, clips)
    state = write_manifest(manifest)
    print(f"manifest {state}: {MANIFEST.relative_to(REPO)} {manifest['manifest_sha256']}")
    for c in candidates:
        print(f"  {c['candidate_id']}: {c['pin_status']} {c['error_code'] or ''}")
    return manifest


def cmd_smoke(args):
    sm = smoke()
    for cid, p in sm["candidates"].items():
        print(f"{cid}: {p['census_all_executions']} eligible_for_t3={p['eligible_for_t3']} "
              f"deterministic={p['determinism']['all_identical']} peak_vram={p['peak_vram_mb']} "
              f"gates={all(p['gates'].values())}")
    print(f"sealed {SMOKE.relative_to(REPO)} {sm['smoke_sha256']}")
    return sm


def cmd_report(args):
    out = report()
    print(f"wrote {Path(out).relative_to(REPO)}")


def cmd_all(args):
    cmd_verify(args)
    cmd_prepare(args)
    cmd_smoke(args)
    cmd_report(args)


def cmd_worker(args):
    clips = json.loads(args.clips)
    res = worker(args.candidate, args.run, clips)
    print(RESULT_MARK + json.dumps(res, sort_keys=True), flush=True)


def build_parser():
    p = argparse.ArgumentParser(prog="r19_t2_integrate", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("verify-pins", cmd_verify), ("prepare-weights", cmd_prepare),
                     ("smoke", cmd_smoke), ("report", cmd_report), ("all", cmd_all)):
        s = sub.add_parser(name)
        s.add_argument("--cache-dir", default=str(CACHE))
        s.set_defaults(fn=fn)
    w = sub.add_parser("_worker")  # in-container entry point only
    w.add_argument("--candidate", required=True)
    w.add_argument("--run", type=int, required=True)
    w.add_argument("--clips", required=True)
    w.set_defaults(fn=cmd_worker)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except (Refusal, PartitionViolationError, t1.IntegrityError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""R19-T2-MAC: Apple Silicon (linux/arm64) CPU compatibility and reference-parity pilot.

    python3 -m scripts.eval.r19_t2_mac_pilot verify-pins       # R18 / R19-T1 / R19-T2 seals, read only
    python3 -m scripts.eval.r19_t2_mac_pilot restore           # 3 smoke clips + pinned repos/weights
    python3 -m scripts.eval.r19_t2_mac_pilot prepare-mac-env   # build + probe + seal; no clip scored
    python3 -m scripts.eval.r19_t2_mac_pilot smoke-parity      # 3 candidates x 3 clips x 2 runs
    python3 -m scripts.eval.r19_t2_mac_pilot report [--pytest-log FILE]
    python3 -m scripts.eval.r19_t2_mac_pilot all               # the five above, in order

Applies `r19_t2_mac_implementation_plan.md` (Rev 2, Architect Fixes 1-4) and decides nothing
beyond it. The question is only whether the sealed R19-T2 inference runs deterministically on a
MacBook CPU and reproduces the sealed Ubuntu reference; it is not about detector accuracy.

**Reuse, not re-implementation (Fix 4).** Decoding, frame selection, preprocessing, model loading,
scoring orientation and aggregation are the sealed `r19_t2_integrate` code (`D3Runner`,
`GripRunner`, `score_clip`, `check_network_isolation`, `verify_candidate_in_container`,
`determinism`). The only difference is `device="cpu"` for every candidate. Nothing in
`r19_t2_integrate.py` or its sealed manifest / smoke results is modified.

**Selective restore.** `restore` streams from the backup tar only an allowlist: the 3 sealed DEV
smoke clips and the pinned R19-T2 repos and weight files. It accepts only regular files and
directories, validates every destination path, never overwrites a differing file, and verifies
every SHA-256 against the pins. VAL, LOCKED_TEST and the other 152 DEV clips are never extracted.

**Frozen CPU environment (Fix 3).** `prepare-mac-env` builds `deepguard-r19-eval-mac-cpu:local`
for linux/arm64 from a digest-pinned `python:3.12-slim` with the exact R19-T2 pins, probes it
under `--network none`, and seals `specs/r19_t2_mac_cpu_manifest.json` before any clip is scored.
Inference runs only via `docker run --rm --platform linux/arm64 --network none --cpus 8.0
--memory 6g --memory-swap 6g` with read-only mounts, offline flags and no GPU.

**Gates.** G_MAC_1 pins and seals, G_MAC_2 network and GPU isolation, G_MAC_3 bit-identical
repeat runs, G_MAC_4 reference parity (unit and video scores; any breach is
CROSS_PLATFORM_MISMATCH), G_MAC_5 peak RSS and the 17 h DEV budget, G_MAC_6 fail-closed guards
(unit tests). On the first candidate that fails G_MAC_3, G_MAC_4 or a per-candidate G_MAC_5 limit,
the remaining candidates are not run (STOP for Architect review; no tuning, no fallback).
"""

import argparse
import errno
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:  # `python3 -m scripts.eval.r19_t2_mac_pilot` from the repo root
    sys.path.insert(0, str(_SCRIPTS))

from eval import r19_t1_admit as t1  # noqa: E402
from eval import r19_t2_integrate as t2  # noqa: E402

REPO = t2.REPO
MAC_MANIFEST = t2.SPECS / "r19_t2_mac_cpu_manifest.json"
PARITY = t2.BASELINES / "r19_t2_mac_smoke_parity.json"
REPORT = REPO / "docs/ai/r19_t2_mac_smoke_parity_report.md"
CACHE, CORPUS = t2.CACHE, t2.CORPUS
BACKUP_TAR = Path("/Volumes/WD_BLACK/ai-ubuntu-backup-2026-11-23/ai-ubuntu-home-2026-11-23.tar")
BACKUP_TAR_RECORDED_SHA256 = "8a1fea44b1bfb45ee2720f92fca9a72219e031e4ad9759f8e78f84ec674a06c2"
ARCHIVE_HOME = "home/adentechio/"

TASK_ID = "R19-T2-MAC"
AUTHORITY = "r19_t2_mac_implementation_plan.md (Rev 2, Architect Fixes 1-4)"
SCHEMA_MAC_MANIFEST = "r19-t2-mac-cpu-manifest-1"
SCHEMA_PARITY = "r19-t2-mac-smoke-parity-1"

D3, CLIPDET, CORVI = t2.D3, t2.CLIPDET, t2.CORVI
ADMITTED = t2.ADMITTED
DEVICE = "cpu"
RUNNERS = {D3: t2.D3Runner, CLIPDET: t2.GripRunner, CORVI: t2.GripRunner}

# The sealed references this pilot is measured against (task packet, read only).
R19_T2_MANIFEST_SHA256 = "69201266959f316977765ebc8ea330bbf707bec7837ca07c381b334d65727803"
R19_T2_SMOKE_SHA256 = "0cb5de6398bab0333310962d968ed8c43a79c0f420e2d2fb52b9873f727d7c0c"
SHORTLIST_SHA256 = "ecc68a5d56e15a39488718b92a1dfd1935d5b5e2dc9bbc161c8a702e471be3cb"
R18_T3_FILE_SHA256 = "7b1d7007c4892cca498269ef92eb95be7c6272f51520801df157ab846de7cd94"
R18_T3_MANIFEST_SHA256 = "8197e0243f441865c00f28ef56132c47afb155079d3cf63b80424c85981f694b"

# --- selective restore allowlist ---------------------------------------------------------------

SMOKE_CLIP_FILES = {
    "r18_t2_intake/Rapidata_text-2-video-human-preferences-moonvalley-marey/"
    "rapidata_prompt_e40f90c36611_02c540565af3.mp4":
        "02c540565af3df68b3291740d1ff02fa681f08480aac5d2e1463cd23b5936e18",
    "r18_t2_intake/Rapidata_text-2-video-human-preferences-moonvalley-marey/"
    "rapidata_prompt_7a12618f5246_031b5af1fa49.mp4":
        "031b5af1fa4959a1337de9b6524c90d82ec1446fbc8ab7dcb4512e4cfd196fb0",
    "r18_t2_intake/google_youtube-ugc/ytugc_creator_b04bf57dba1b_025161ab0603.mp4":
        "025161ab060309d1ed21a387fb955d5597c4012bd217a153714e2ec26456d3ab",
}
XCLIP_CONFIG_SHA = "43d49d757dc8a3ef3dfd242d7ebe0c2effcfa0404f9343864e50c45245f99d3a"
CACHE_PINNED_FILES = {
    t2.artifact_rel(k, r, v, p): s for cid in ADMITTED
    for k, r, v, p, s in t2.EXPECTED_PINS[cid]["weights"]}
CACHE_PINNED_FILES[t2.artifact_rel("hf", t2.XCLIP_REPO, t2.XCLIP_REV, "config.json")] = \
    XCLIP_CONFIG_SHA
CACHE_REPO_TREES = {"repos/D3/": t2.D3_COMMIT,
                    "repos/ClipBased-SyntheticImageDetection/": t2.GRIP_COMMIT}

RESTORE_ROOTS = {"corpus": "deepguard-corpus/", "cache": "deepguard-r19-cache/"}


class Refusal(t2.Refusal):
    """A stop condition: nothing further runs."""


# --- publication copies (Architect ruling: public repo, redacted artifacts) --------------------
# The sealed originals are kept byte-identical outside Git. A published copy has local home /
# repository paths and private host addresses replaced, keeps every other value (scores,
# decisions, gates, evidence) and its ORIGINAL seal field unchanged, and adds a `publication`
# block plus a `publication_sha256` seal over the redacted content. It is never the original.

PRIVATE_IPV4 = re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|"
                          r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b")
PUBLICATION_NOTICE = ("REDACTED PUBLICATION COPY - not byte-identical to the sealed original. "
                      "The original seal value is kept for identity but does not verify against "
                      "this content; `publication_sha256` seals this copy. The original file is "
                      "kept outside Git in a private archive (see original_file_sha256).")


def seal_ok(payload, key):
    """An original whose `key` seal verifies, or a publication copy whose publication seal
    verifies and that records `key` as its original seal unchanged."""
    pub = payload.get("publication")
    if pub is None:
        return t2.canonical_sha256(payload, key=key) == payload.get(key)
    return (pub.get("redacted") is True and pub.get("original_seal_key") == key and
            pub.get("original_seal") == payload.get(key) and
            t2.canonical_sha256(payload, key="publication_sha256") ==
            payload.get("publication_sha256"))


def redaction_rules(home=None, repo=None):
    """(label, literal, replacement), longest literal first; values derived at run time."""
    repo, home = str(repo or REPO), str(home or Path.home())
    return [("repository working path", repo, "<repo>"), ("home directory", home, "~")]


def redact(obj, rules, counts):
    if isinstance(obj, dict):
        return {redact(k, rules, counts): redact(v, rules, counts) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, rules, counts) for v in obj]
    if isinstance(obj, str):
        for label, literal, repl in rules:
            n = obj.count(literal)
            if n:
                counts[label] = counts.get(label, 0) + n
                obj = obj.replace(literal, repl)
        obj, n = PRIVATE_IPV4.subn("<private-host>", obj)
        if n:
            counts["private IPv4 address"] = counts.get("private IPv4 address", 0) + n
    return obj


def residual_sensitive(text, rules):
    return [label for label, literal, _ in rules if literal in text] + (
        ["private IPv4 address"] if PRIVATE_IPV4.search(text) else [])


def publication_copy(raw, seal_key, home=None, repo=None):
    """Deterministic redacted copy of one sealed original (bytes in, payload out)."""
    payload = json.loads(raw)
    if "publication" in payload:
        raise Refusal("input is already a publication copy; redact only sealed originals")
    if t2.canonical_sha256(payload, key=seal_key) != payload.get(seal_key):
        raise Refusal(f"original {seal_key} does not verify; refusing to publish")
    rules = redaction_rules(home, repo)
    counts = {}
    body = redact({k: v for k, v in payload.items() if k != seal_key}, rules, counts)
    body[seal_key] = payload[seal_key]
    body["publication"] = {
        "redacted": True, "notice": PUBLICATION_NOTICE,
        "original_seal_key": seal_key, "original_seal": payload[seal_key],
        "original_file_sha256": t1.sha256_bytes(raw),
        "original_location": "outside Git, private access-restricted archive (not published)",
        "redaction_rules": [f"{label} -> {repl}" for label, _, repl in rules] +
                           ["private IPv4 address (RFC 1918, RFC 6598) -> <private-host>"],
        "replacements": dict(sorted(counts.items())),
        "unchanged": "every score, status, decision, gate value, seal reference and inference "
                     "evidence field; only the substrings above were replaced"}
    body["publication_sha256"] = t2.canonical_sha256(body, key="publication_sha256")
    left = residual_sensitive(t1.dumps(body), rules)
    if left:
        raise Refusal(f"redaction incomplete: {left}")
    return body


PUBLISHED = {"r19_t2_mac_cpu_manifest.json": "mac_manifest_sha256",
             "r19_t2_mac_smoke_parity.json": "mac_parity_sha256",
             "r19_t2_mac_supplemental_results.json": "supplemental_sha256",
             "r19_t2_mac_ubuntu_frame_hash_diagnostic.json": "diagnostic_sha256"}


def publish_redacted(private_dir, home=None, repo=None):
    """Write the four publication copies into the repo from the verified private originals."""
    private_dir = Path(private_dir)
    sums = dict(reversed(ln.split()) for ln in (private_dir / "SHA256SUMS").read_text().splitlines()
                if ln.strip())
    out = {}
    for name, key in PUBLISHED.items():
        raw = (private_dir / name).read_bytes()
        if t1.sha256_bytes(raw) != sums.get(name):
            raise Refusal(f"private original {name} differs from its SHA256SUMS entry")
        dest = (MAC_MANIFEST if name == MAC_MANIFEST.name else t2.BASELINES / name)
        body = publication_copy(raw, key, home, repo)
        dest.write_text(t1.dumps(body))
        out[name] = {"original_file_sha256": sums[name], "original_seal": body[key],
                     "publication_sha256": body["publication_sha256"],
                     "replacements": body["publication"]["replacements"]}
    return out


def restore_target(name):
    """(root_key, relative path) for an allowlisted archive member, else None."""
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        return None
    s = p.as_posix()
    for key, prefix in RESTORE_ROOTS.items():
        head = ARCHIVE_HOME + prefix
        if not s.startswith(head):
            continue
        rel = s[len(head):]
        if key == "corpus" and rel in SMOKE_CLIP_FILES:
            return key, rel
        if key == "cache" and (rel in CACHE_PINNED_FILES or
                               any(rel.startswith(t) for t in CACHE_REPO_TREES) or
                               rel + "/" in CACHE_REPO_TREES):
            return key, rel
    return None


def safe_destination(root, rel):
    """root/rel, refusing absolute paths, `..`, empty parts and anything resolving outside root."""
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or any(part in ("", ".", "..") for part in rel.split("/")):
        raise Refusal(f"unsafe archive path {rel!r}")
    root = Path(root).resolve()
    dest = (root / Path(*p.parts)).resolve()
    if not dest.is_relative_to(root) or dest == root:
        raise Refusal(f"archive path {rel!r} escapes {root}")
    return dest


def restore(tar_path=BACKUP_TAR, home=None, log=print):
    """Stream the allowlist out of the backup tar; verify every pinned SHA-256. Idempotent."""
    home = Path(home or Path.home())
    roots = {k: home / v.rstrip("/") for k, v in RESTORE_ROOTS.items()}
    tar_path = Path(tar_path)
    if not tar_path.is_file():
        raise Refusal(f"backup archive {tar_path} not found")
    restored, tree_files = {}, {t: {} for t in CACHE_REPO_TREES}
    counts = {"written": 0, "unchanged": 0, "directories": 0}
    with tarfile.open(tar_path, mode="r:") as tar:  # uncompressed tar only
        for m in tar:
            hit = restore_target(m.name)
            if hit is None:
                continue
            key, rel = hit
            if not (m.isreg() or m.isdir()):
                raise Refusal(f"allowlisted member {m.name} is not a regular file or directory")
            dest = safe_destination(roots[key], rel)
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                counts["directories"] += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".r19mac.part")
            h = hashlib.sha256()
            with tar.extractfile(m) as src, open(part, "wb") as f:
                for block in iter(lambda: src.read(1 << 22), b""):
                    h.update(block)
                    f.write(block)
            got = h.hexdigest()
            if dest.exists():
                same = dest.is_file() and t2.sha256_file(dest) == got
                part.unlink()
                if not same:
                    raise Refusal(f"{dest} exists with different bytes; refusing to overwrite")
                counts["unchanged"] += 1
            else:
                os.chmod(part, 0o755 if m.mode & 0o111 else 0o644)
                part.replace(dest)
                counts["written"] += 1
            restored[(key, rel)] = got
            for t in CACHE_REPO_TREES:
                if key == "cache" and rel.startswith(t):
                    tree_files[t][rel[len(t):]] = got
    return verify_restored(roots, restored, tree_files, counts, tar_path)


def verify_restored(roots, restored, tree_files, counts, tar_path):
    """Every pinned file present with its pinned hash; nothing else in the corpus root."""
    files = []
    for key, pinned in (("corpus", SMOKE_CLIP_FILES), ("cache", CACHE_PINNED_FILES)):
        for rel, sha in sorted(pinned.items()):
            if (key, rel) not in restored:
                raise Refusal(f"{key}/{rel} not found in the backup archive")
            p = roots[key] / rel
            got = t2.sha256_file(p)
            if got != sha or restored[(key, rel)] != sha:
                raise Refusal(f"PIN_MISMATCH_SHA256: {key}/{rel} sha256 {got} != pinned {sha}")
            files.append({"root": key, "path": rel, "sha256": got, "pinned_sha256": sha,
                          "size_bytes": p.stat().st_size, "verified": True})
    extra = sorted(str(p.relative_to(roots["corpus"])) for p in roots["corpus"].rglob("*")
                   if p.is_file() and str(p.relative_to(roots["corpus"])) not in SMOKE_CLIP_FILES)
    if extra:
        raise Refusal(f"the corpus root holds files outside the 3 smoke clips: {extra[:3]}")
    trees = {}
    for t, commit in CACHE_REPO_TREES.items():
        if not tree_files[t]:
            raise Refusal(f"repo tree {t} not found in the backup archive")
        head = t2.git_head(roots["cache"] / t)
        if head != commit:
            raise Refusal(f"PIN_MISMATCH_COMMIT: {t} HEAD {head}, pinned {commit}")
        listing = "".join(f"{k}\0{v}\n" for k, v in sorted(tree_files[t].items()))
        trees[t] = {"commit": head, "commit_verified": True, "files": len(tree_files[t]),
                    "tree_listing_sha256": t1.sha256_bytes(listing.encode())}
    return {"archive": str(tar_path), "archive_recorded_sha256": BACKUP_TAR_RECORDED_SHA256,
            "archive_rehashed": False,
            "destinations": {k: str(v) for k, v in roots.items()},
            "pinned_files": files, "repo_trees": trees, "counts": counts,
            "corpus_files_restored": len(SMOKE_CLIP_FILES),
            "not_extracted": ["VAL", "LOCKED_TEST", "152 remaining DEV clips",
                              "deepguard.tar.zst", "deepguard-r19-cache/docker (Ubuntu CUDA build)",
                              "every other archive member"]}


# --- verify-pins --------------------------------------------------------------------------------

def verify_references(r19_manifest_path=t2.MANIFEST, smoke_path=t2.SMOKE, pins=None):
    """R18, R19-T1 and R19-T2 seals (reads only). Refusal on any mismatch."""
    rec = (pins or t2.verify_pins)()
    if rec["shortlist"]["shortlist_sha256"] != SHORTLIST_SHA256:
        raise Refusal("R19-T1 shortlist seal differs from the task packet")
    r18 = rec["r18"]
    if (r18["frozen_file_sha256"].get("r18_t3_freeze") != R18_T3_FILE_SHA256 or
            r18["r18_t3_manifest_sha256"] != R18_T3_MANIFEST_SHA256 or not r18["verified"]):
        raise Refusal("R18 freeze seals differ from the task packet")
    manifest = json.loads(Path(r19_manifest_path).read_text())
    if t2.verify_manifest_seal(manifest) != R19_T2_MANIFEST_SHA256:
        raise Refusal("R19-T2 manifest_sha256 differs from the task packet")
    smoke = json.loads(Path(smoke_path).read_text())
    if (not seal_ok(smoke, "smoke_sha256") or
            smoke["smoke_sha256"] != R19_T2_SMOKE_SHA256):
        raise Refusal("R19-T2 smoke_sha256 does not verify or differs from the task packet")
    if smoke["manifest_sha256"] != R19_T2_MANIFEST_SHA256:
        raise Refusal("R19-T2 smoke results were produced under a different manifest")
    clips = manifest["smoke_selection"]["clips"]
    if {c["canonical_path"]: c["sha256"] for c in clips} != SMOKE_CLIP_FILES:
        raise Refusal("the sealed smoke clips differ from this pilot's restore allowlist")
    return {"shortlist_sha256": SHORTLIST_SHA256, "r18_t3_freeze_file_sha256": R18_T3_FILE_SHA256,
            "r18_t3_manifest_sha256": R18_T3_MANIFEST_SHA256,
            "r18_frozen_file_sha256": r18["frozen_file_sha256"],
            "r19_t2_manifest_sha256": R19_T2_MANIFEST_SHA256,
            "r19_t2_smoke_sha256": R19_T2_SMOKE_SHA256,
            "production_ruleset": rec["production"]["active_ruleset_version"],
            "locked_test_loaded": False, "val_loaded": False, "verified": True}


# --- prepare-mac-env (network allowed for the build only; no clip is scored) -------------------

MAC_IMAGE = "deepguard-r19-eval-mac-cpu:local"
BASE_IMAGE = "python:3.12-slim"
PLATFORM = "linux/arm64"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
TORCH_PINS = ["torch==2.13.0", "torchvision==0.28.0"]
# R19-T2 pins (plan Fix 3) + pillow at the version the sealed R19-T2 image recorded (12.3.0):
# torchvision's bicubic Resize on a PIL image runs inside Pillow, so its version is part of
# clipdet's frozen preprocessing.
PACKAGE_PINS = ["transformers==4.57.0", "huggingface_hub==0.36.2", "tokenizers==0.22.2",
                "open_clip_torch==4.2.2", "timm==1.0.31", "albumentations==2.0.8",
                "numpy==2.5.3", "opencv-python-headless==5.0.0.93", "pandas==3.0.5",
                "pydantic==2.13.5", "scipy==1.18.1", "safetensors==0.8.0", "pillow==12.3.0",
                "PyYAML"]
CPU_THREADS = t2.CPU_THREADS
THREAD_ENV = {k: str(CPU_THREADS) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                            "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                            "NUMEXPR_NUM_THREADS")}
INTEROP_THREADS = 1
RESOURCE_FLAGS = ["--platform", PLATFORM, "--network", "none", "--cpus", "8.0", "--memory", "6g",
                  "--memory-swap", "6g"]
FORBIDDEN_FLAGS = ("--gpus", "--device", "--runtime", "--privileged", "--cap-add", "--net",
                   "--memory-swappiness")
DETERMINISM = {"seeds": 0, "PYTHONHASHSEED": "0",
               "torch.use_deterministic_algorithms": "True (warn_only=True)",
               "torch.set_num_threads": CPU_THREADS,
               "torch.set_num_interop_threads": INTEROP_THREADS,
               "thread_env": THREAD_ENV, "grad": "torch.no_grad(), eval()", "device": DEVICE}


def dockerfile(base_ref):
    pins = " ".join(PACKAGE_PINS)
    return f"""\
# R19-T2-MAC evaluation-only CPU image ({MAC_IMAGE}, {PLATFORM}). Not referenced by any
# docker-compose file and never used by production. Inference runs it with
# `docker run --rm --platform {PLATFORM} --network none` and no GPU.
FROM {base_ref}
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 \\
    DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \\
 && rm -rf /var/lib/apt/lists/*
RUN pip install --index-url {TORCH_INDEX} {' '.join(TORCH_PINS)}
RUN printf '%s\\n' {' '.join(TORCH_PINS)} {pins} > /opt/r19_mac_constraints.txt \\
 && pip install -c /opt/r19_mac_constraints.txt {pins}
RUN python -c "import torch, torchvision, open_clip, timm, albumentations, transformers, cv2, \
yaml, scipy; from transformers import XCLIPVisionModel; assert not torch.cuda.is_available(); \
print(torch.__version__, transformers.__version__, open_clip.__version__)"
"""


PROBE = r"""
import json, platform, subprocess, sys, torch, torchvision, transformers, timm, open_clip
import albumentations, numpy, PIL, cv2, huggingface_hub, tokenizers, safetensors, scipy, yaml
import pandas, pydantic
from importlib import metadata
first = lambda c: subprocess.run(c, capture_output=True, text=True).stdout.splitlines()[0]
print(json.dumps({
 "architecture": platform.machine(), "python": sys.version.split()[0],
 "ffmpeg": first(["ffmpeg", "-version"]), "ffprobe": first(["ffprobe", "-version"]),
 "library_versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
  "transformers": transformers.__version__, "huggingface_hub": huggingface_hub.__version__,
  "tokenizers": tokenizers.__version__, "open_clip_torch": open_clip.__version__,
  "timm": timm.__version__, "albumentations": albumentations.__version__,
  "numpy": numpy.__version__, "opencv-python-headless": metadata.version("opencv-python-headless"),
  "pandas": pandas.__version__, "pydantic": pydantic.__version__, "scipy": scipy.__version__,
  "safetensors": safetensors.__version__, "pillow": PIL.__version__,
  "PyYAML": yaml.__version__},
 "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
 "torch_parallel_info": torch.__config__.parallel_info(),
 "pip_freeze": sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()),
}))
"""


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def check_pinned_versions(versions):
    """Every pinned package at its exact version (torch local label '+cpu' allowed); else STOP."""
    lv = versions["library_versions"]
    bad = []
    for spec in TORCH_PINS + PACKAGE_PINS:
        if "==" not in spec:
            continue
        name, want = spec.split("==")
        got = lv.get(name)
        if got is None or got.split("+")[0] != want or (
                "+" in got and (name not in ("torch", "torchvision") or got.split("+")[1] != "cpu")):
            bad.append(f"{name} {got} != {want}")
    if versions["architecture"] != "aarch64":
        bad.append(f"architecture {versions['architecture']}")
    if versions["cuda_available"] or versions["torch_cuda"] is not None:
        bad.append("CUDA build or device visible")
    if not versions["python"].startswith("3.12."):
        bad.append(f"python {versions['python']}")
    if bad:
        raise t2.NotRunnable(t2.ENVIRONMENT, "pinned environment not reproduced (no substitution): "
                             + "; ".join(bad))
    return True


# --- Mac-only network isolation (Architect ruling R19-T2-MAC, Option A) -------------------------
# Docker Desktop's LinuxKit kernel creates per-namespace fallback tunnel devices even under
# `--network none`, so R19-T2's exact `/sys/class/net == ['lo']` cannot hold there. This check
# (used only by this pilot; r19_t2_integrate is unchanged) accepts exactly: `lo` UP, the
# allowlisted tunnel devices DOWN with their expected link type and no address, and the
# `bonding_masters` sysfs control file. Everything else fails closed.

MAC_TUNNEL_DEVICES = {  # name -> ARPHRD link type (include/uapi/linux/if_arp.h)
    "erspan0": 1, "gretap0": 1,  # ARPHRD_ETHER (ethernet-over-GRE)
    "tunl0": 768, "ip_vti0": 768,  # ARPHRD_TUNNEL
    "ip6tnl0": 769, "ip6_vti0": 769,  # ARPHRD_TUNNEL6
    "sit0": 776,  # ARPHRD_SIT
    "gre0": 778,  # ARPHRD_IPGRE
    "ip6gre0": 823,  # ARPHRD_IP6GRE
}
SYSFS_CONTROL_FILES = ("bonding_masters",)
IFF_UP = 0x1
LOOPBACK_TYPE = 772  # ARPHRD_LOOPBACK
NET_UNREACHABLE = ("ENETUNREACH", "EHOSTUNREACH", "EADDRNOTAVAIL")
NET_UNREACHABLE_V6 = NET_UNREACHABLE + ("EAFNOSUPPORT",)  # no IPv6 stack is also unreachable
MAC_ISOLATION_CRITERION = {
    "docker_network": "--network none (mandatory, enforced on every command)",
    "interfaces": "lo (UP, loopback) plus only the allowlisted fallback tunnel devices, each "
                  "operstate down, IFF_UP clear and of its expected link type",
    "allowlisted_tunnel_devices": MAC_TUNNEL_DEVICES,
    "sysfs_control_files": "bonding_masters must be a regular file (not an interface)",
    "addresses": "no IPv4 (SIOCGIFADDR) or IPv6 (/proc/net/if_inet6) address on any non-lo "
                 "interface",
    "routes": "no IPv4 route (/proc/net/route) and no IPv6 route (/proc/net/ipv6_route) on any "
              "device other than lo",
    "outbound": f"TCP connect to 192.0.2.1:80 in {list(NET_UNREACHABLE)} and to [2001:db8::1]:80 "
                f"in {list(NET_UNREACHABLE_V6)}; a timeout or success fails",
    "env": "HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1",
    "on_violation": "NOT_RUNNABLE NETWORK_NOT_ISOLATED (fail closed, no scoring)",
}


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def ipv4_address(name):
    """The interface's IPv4 address via SIOCGIFADDR, or None when it has none."""
    import fcntl
    import socket
    import struct
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        res = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
        return socket.inet_ntoa(res[20:24])
    except OSError as e:
        if e.errno == errno.EADDRNOTAVAIL:
            return None
        raise
    finally:
        s.close()


def outbound_probe_v6(addr=("2001:db8::1", 80, 0, 0)):
    """errno name of a TCP connect to the IPv6 documentation prefix ('CONNECTED' if it succeeds)."""
    import socket
    try:
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e.errno))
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


def check_mac_network_isolation(net_dir="/sys/class/net", proc_net="/proc/net", env=None,
                                probe_v4=None, probe_v6=None, addr_v4=None):
    """Option A isolation for Docker Desktop `--network none`; NotRunnable on any violation."""
    env = os.environ if env is None else env
    fail = lambda why: t2.NotRunnable(t2.NETWORK_NOT_ISOLATED, why)  # noqa: E731
    try:
        entries = sorted(os.listdir(net_dir))
    except OSError as e:
        raise fail(f"cannot list {net_dir}: {e}") from None
    interfaces, controls = {}, []
    for name in entries:
        p = Path(net_dir) / name
        if name in SYSFS_CONTROL_FILES:
            if p.is_symlink() or not p.is_file():
                raise fail(f"{name} is not a sysfs control file")
            controls.append(name)
            continue
        if not p.is_dir():
            raise fail(f"unexpected non-interface entry {name!r} in {net_dir}")
        flags_txt, oper, typ = _read(p / "flags"), _read(p / "operstate"), _read(p / "type")
        try:
            flags, typ = int(flags_txt, 16), int(typ)
        except (TypeError, ValueError):
            raise fail(f"{name}: unreadable flags/type ({flags_txt!r}, {typ!r})") from None
        if name == "lo":
            if typ != LOOPBACK_TYPE or not flags & IFF_UP:
                raise fail(f"lo is not an UP loopback (type {typ}, flags {flags:#x})")
        elif name not in MAC_TUNNEL_DEVICES:
            raise fail(f"unexpected interface {name!r} (not loopback, not an allowlisted tunnel)")
        elif typ != MAC_TUNNEL_DEVICES[name]:
            raise fail(f"{name}: link type {typ}, expected {MAC_TUNNEL_DEVICES[name]}")
        elif oper != "down" or flags & IFF_UP:
            raise fail(f"{name} is active (operstate {oper!r}, flags {flags:#x})")
        interfaces[name] = {"operstate": oper, "flags": f"{flags:#x}", "type": typ}
    if "lo" not in interfaces:
        raise fail("no loopback interface")
    for name in interfaces:
        if name == "lo":
            continue
        try:
            a4 = (addr_v4 or ipv4_address)(name)
        except OSError as e:
            raise fail(f"{name}: IPv4 address query failed ({e})") from None
        if a4 is not None:
            raise fail(f"{name} has IPv4 address {a4}")
    inet6 = _read(Path(proc_net) / "if_inet6")
    if inet6 is None:
        if Path(proc_net, "ipv6_route").exists():
            raise fail("IPv6 present but /proc/net/if_inet6 unreadable")
        inet6 = ""
    v6_addr = [ln.split()[-1] for ln in inet6.splitlines() if ln.split() and ln.split()[-1] != "lo"]
    if v6_addr:
        raise fail(f"IPv6 address on {sorted(set(v6_addr))}")
    route4 = _read(Path(proc_net) / "route")
    if route4 is None:
        raise fail("cannot read /proc/net/route")
    r4 = [ln.split()[0] for ln in route4.splitlines()[1:] if ln.split()]
    if any(dev != "lo" for dev in r4):
        raise fail(f"IPv4 route on {sorted(set(d for d in r4 if d != 'lo'))}")
    route6 = _read(Path(proc_net) / "ipv6_route") or ""
    r6 = [ln.split()[-1] for ln in route6.splitlines() if ln.split()]
    if any(dev != "lo" for dev in r6):
        raise fail(f"IPv6 route on {sorted(set(d for d in r6 if d != 'lo'))}")
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if env.get(k) != "1":
            raise fail(f"{k} is {env.get(k)!r}, not '1'")
    v4 = (probe_v4 or t2.outbound_probe)()
    if v4 not in NET_UNREACHABLE:
        raise fail(f"outbound IPv4 connect outcome {v4}")
    v6 = (probe_v6 or outbound_probe_v6)()
    if v6 not in NET_UNREACHABLE_V6:
        raise fail(f"outbound IPv6 connect outcome {v6}")
    return {"network_isolated": True, "criterion": "R19-T2-MAC Option A (Mac-only)",
            "interfaces": sorted(interfaces), "interface_state": interfaces,
            "sysfs_control_files": controls, "ipv4_routes": len(r4), "ipv6_routes_lo_only": len(r6),
            "outbound_connect": v4, "outbound_connect_v6": v6,
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


ISOLATION_PROBE = ("import json, sys; sys.path.insert(0, '/workspace/scripts'); "
                   "from eval import r19_t2_mac_pilot as mp; import torch; "
                   "print(json.dumps(dict(mp.check_mac_network_isolation(), "
                   "cuda_available=torch.cuda.is_available())))")


def isolated_prefix(name, corpus=CORPUS, cache=CACHE, repo=REPO, image=MAC_IMAGE):
    """`docker run` up to and including the image: the only way this pilot runs a container."""
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONHASHSEED": "0", "NO_ALBUMENTATIONS_UPDATE": "1", "HF_HOME": "/tmp/hf",
           "TORCH_HOME": "/tmp/torch", "XDG_CACHE_HOME": "/tmp/xdg",
           "R19_CACHE": t2.CONTAINER_CACHE, "R19_CORPUS": t2.CONTAINER_CORPUS, **THREAD_ENV}
    cmd = ["docker", "run", "--rm", *RESOURCE_FLAGS, "--name", name]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += ["-v", f"{Path(corpus).resolve()}:{t2.CONTAINER_CORPUS}:ro",
            "-v", f"{Path(cache).resolve()}:{t2.CONTAINER_CACHE}:ro",
            "-v", f"{Path(repo).resolve()}:{t2.CONTAINER_REPO}:ro",
            "-w", t2.CONTAINER_REPO, "--entrypoint", "python", image]
    return cmd


def docker_command(candidate_id, run_index, clips_json, name, **kw):
    t2.require_admitted(candidate_id)
    cmd = isolated_prefix(name, **kw) + [
        "-m", "scripts.eval.r19_t2_mac_pilot", "_worker", "--candidate", candidate_id,
        "--run", str(run_index), "--clips", clips_json]
    assert_mac_isolated_command(cmd)
    return cmd


def assert_mac_isolated_command(cmd):
    """R19-T2's S4 check + linux/arm64, the CPU/memory/swap limits, offline env and no GPU."""
    try:
        t2.assert_isolated_command(cmd)
    except t2.Refusal as e:
        raise Refusal(str(e)) from None
    pairs = {(cmd[i], cmd[i + 1]) for i in range(len(cmd) - 1)}
    need = {(RESOURCE_FLAGS[i], RESOURCE_FLAGS[i + 1]) for i in range(0, len(RESOURCE_FLAGS), 2)}
    need |= {("-e", "HF_HUB_OFFLINE=1"), ("-e", "TRANSFORMERS_OFFLINE=1")}
    if not need <= pairs:
        raise Refusal(f"S4-MAC: missing isolation / resource flags {sorted(need - pairs)}")
    for a in cmd:
        if any(a == f or a.startswith(f + "=") for f in FORBIDDEN_FLAGS):
            raise Refusal(f"S4-MAC: forbidden flag {a!r} (GPU / device / privilege / network)")
    for flag in ("--platform", "--cpus", "--memory", "--memory-swap", "--network"):
        if sum(1 for a in cmd if a == flag) != 1:
            raise Refusal(f"S4-MAC: {flag} must appear exactly once")
    return True


def prepare_mac_env(root=CACHE, run=_run, build=None):
    """Pull + digest-pin the base, build, probe, check pins and isolation. NotRunnable on defect."""
    r = run(["docker", "pull", "--platform", PLATFORM, BASE_IMAGE])
    if r.returncode:
        raise t2.NotRunnable(t2.ENVIRONMENT, f"cannot pull {BASE_IMAGE}: {r.stderr.strip()[:200]}")
    info = json.loads(run(["docker", "image", "inspect", BASE_IMAGE]).stdout)[0]
    if info.get("Architecture") != "arm64" or info.get("Os") != "linux":
        raise t2.NotRunnable(t2.ENVIRONMENT, f"{BASE_IMAGE} is {info.get('Os')}/"
                                             f"{info.get('Architecture')}, not {PLATFORM}")
    digest = next((d for d in info.get("RepoDigests") or [] if d.startswith("python@")), None)
    if digest is None:
        raise t2.NotRunnable(t2.ENVIRONMENT, f"{BASE_IMAGE} has no repository digest")
    base_ref = f"{BASE_IMAGE}@{digest.split('@', 1)[1]}"
    text = dockerfile(base_ref)
    ctx = Path(root) / "docker-mac" / "context"
    ctx.mkdir(parents=True, exist_ok=True)
    (ctx / "Dockerfile").write_text(text)
    log = Path(root) / "docker-mac" / "build.log"
    with open(log, "w") as f:
        b = (build or subprocess.run)(["docker", "build", "--platform", PLATFORM, "-t", MAC_IMAGE,
                                       str(ctx)], stdout=f, stderr=subprocess.STDOUT)
    if b.returncode:
        raise t2.NotRunnable(t2.ENVIRONMENT, f"docker build failed (see {log})")
    img = json.loads(run(["docker", "image", "inspect", MAC_IMAGE]).stdout)[0]
    probe = run(["docker", "run", "--rm", "--platform", PLATFORM, "--network", "none",
                 "--entrypoint", "python", MAC_IMAGE, "-c", PROBE])
    if probe.returncode:
        raise t2.NotRunnable(t2.ENVIRONMENT, f"image probe failed: {probe.stderr.strip()[-300:]}")
    versions = json.loads(probe.stdout.strip().splitlines()[-1])
    check_pinned_versions(versions)
    iso_cmd = isolated_prefix("r19mac-isolation-probe") + ["-c", ISOLATION_PROBE]
    assert_mac_isolated_command(iso_cmd)
    iso = run(iso_cmd)
    if iso.returncode:
        raise t2.NotRunnable(t2.NETWORK_NOT_ISOLATED, f"isolation probe: {iso.stderr.strip()[-300:]}")
    isolation = json.loads(iso.stdout.strip().splitlines()[-1])
    if not isolation.get("network_isolated") or isolation.get("cuda_available"):
        raise t2.NotRunnable(t2.NETWORK_NOT_ISOLATED, f"isolation probe {isolation}")
    return {"tag": MAC_IMAGE, "image_id": img["Id"], "platform": PLATFORM,
            "image_architecture": f"{img.get('Os')}/{img.get('Architecture')}",
            "base_image": BASE_IMAGE, "base_image_ref": base_ref,
            "base_image_digest": digest.split("@", 1)[1], "base_image_id": info["Id"],
            "dockerfile_sha256": t1.sha256_bytes(text.encode()), "dockerfile": text,
            "torch_index": TORCH_INDEX, "torch_pins": TORCH_PINS, "package_pins": PACKAGE_PINS,
            "architecture": versions["architecture"], "python": versions["python"],
            "ffmpeg": versions["ffmpeg"], "ffprobe": versions["ffprobe"],
            "library_versions": versions["library_versions"], "torch_cuda": versions["torch_cuda"],
            "cuda_available": versions["cuda_available"],
            "torch_parallel_info": versions["torch_parallel_info"],
            "pip_freeze": versions["pip_freeze"], "isolation_probe": isolation,
            "used_by_production": False, "referenced_by_compose": False}


# --- gates' fixed limits ------------------------------------------------------------------------

TOLERANCE = {D3: 1e-4, CLIPDET: 1e-4, CORVI: 1e-5}
RSS_LIMIT_MB = {D3: 4000.0, CLIPDET: 4000.0, CORVI: 5500.0}
RUNTIME_LIMIT_H = {D3: 2.0, CLIPDET: 3.0, CORVI: 12.0}
TOTAL_RUNTIME_LIMIT_H = 17.0
DEV_CASES = t2.DEV_CASES
EXTRAPOLATION_NOTICE = ("ESTIMATE, NOT A GUARANTEE: every DEV runtime figure is an engineering "
                        "extrapolation from three smoke clips on one MacBook; actual R19-T3 "
                        "runtime may differ.")
MATCH, MISMATCH = "MATCH", "CROSS_PLATFORM_MISMATCH"
META_KEYS = ("frame_indices", "frame_timestamps_s", "frames_decoded", "frames_decoded_in_window",
             "model_input_hw", "mode", "duration_s", "packets", "frame_times_s")


def limits():
    return {"reference_tolerance_abs": TOLERANCE, "peak_rss_limit_mb": RSS_LIMIT_MB,
            "dev_runtime_limit_hours": RUNTIME_LIMIT_H,
            "total_dev_runtime_limit_hours": TOTAL_RUNTIME_LIMIT_H,
            "repeat_run_max_abs_diff": 0.0, "dev_cases": DEV_CASES,
            "extrapolation": {
                D3: "mean Mac run-1 seconds per clip x 155 + one model load",
                CLIPDET: "mean Mac run-1 seconds per clip x 155 + one model load",
                CORVI: "sealed R19-T2 DEV megapixel-frame total (derived from "
                       "r19_t2_smoke_results.json: (projected_dev_155_hours x 3600 - "
                       "model_load_s) / s_per_megapixel_frame) x Mac s per megapixel-frame + one "
                       "model load; no unextracted DEV clip is opened",
                "notice": EXTRAPOLATION_NOTICE}}


def build_mac_manifest(references, restored, image, r19_manifest):
    payload = {
        "schema_version": SCHEMA_MAC_MANIFEST, "task_id": TASK_ID, "authority": AUTHORITY,
        "references": references, "restore": restored, "container_image": image,
        "candidates": {cid: {"runner": f"r19_t2_integrate.{RUNNERS[cid].__name__}",
                             "device": DEVICE, "ubuntu_reference_device": t2.DEVICE[cid],
                             "code": r19_manifest["candidates"][cid]["code"],
                             "weights_sha256": {w["file"]: w["sha256"] for w in
                                                r19_manifest["candidates"][cid]["weights"]}}
                       for cid in ADMITTED},
        "frozen_protocols": t2.frozen_protocols(),
        "frozen_protocols_equal_r19_t2_sealed": r19_manifest["frozen_protocols"] ==
        t2.frozen_protocols(),
        "smoke_clips": r19_manifest["smoke_selection"]["clips"],
        "determinism": DETERMINISM,
        "execution": {"command_prefix": " ".join(isolated_prefix("<name>", corpus="~/deepguard-"
                                                                 "corpus", cache="~/deepguard-r19-"
                                                                 "cache", repo="<repo>")),
                      "resource_flags": RESOURCE_FLAGS, "gpu": "none (no --gpus / --device)",
                      "mounts": "read-only", "order": "sequential: D3 run 1, run 2, clipdet run "
                      "1, run 2, Corvi run 1, run 2; one container at a time",
                      "runs": {"1": "all 3 smoke clips", "2": "all 3 smoke clips"}},
        "limits": limits(),
        "network_isolation_criterion": MAC_ISOLATION_CRITERION,
        "network_isolation_authority": "Architect ruling R19-T2-MAC Option A (Mac-only; "
                                       "r19_t2_integrate.check_network_isolation unchanged)",
        "seal": {"algorithm": "sha256", "canonicalization": "JSON of every top-level key except "
                 "'mac_manifest_sha256', sort_keys, separators (',', ':'), UTF-8"},
    }
    if not payload["frozen_protocols_equal_r19_t2_sealed"]:
        raise Refusal("this tool's frozen protocols differ from the sealed R19-T2 protocols")
    payload["mac_manifest_sha256"] = t2.canonical_sha256(payload, key="mac_manifest_sha256")
    return payload


def verify_mac_manifest_seal(payload):
    if payload.get("schema_version") != SCHEMA_MAC_MANIFEST:
        raise Refusal(f"Mac manifest schema {payload.get('schema_version')!r}")
    if not seal_ok(payload, "mac_manifest_sha256"):
        raise Refusal("mac_manifest_sha256 does not match the manifest content (changed after "
                      "sealing)")
    if payload["frozen_protocols"] != t2.frozen_protocols() or payload["limits"] != json.loads(
            json.dumps(limits())):
        raise Refusal("the sealed Mac protocols or limits differ from this tool's")
    if payload.get("network_isolation_criterion") != json.loads(
            json.dumps(MAC_ISOLATION_CRITERION)):
        raise Refusal("the sealed Mac network-isolation criterion differs from this tool's")
    return payload["mac_manifest_sha256"]


def write_mac_manifest(payload, path=MAC_MANIFEST, parity_path=PARITY):
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("mac_manifest_sha256") == payload["mac_manifest_sha256"]:
            return "unchanged"
        if Path(parity_path).exists():
            raise Refusal("S6: parity results exist; the sealed Mac manifest may not change "
                          f"({old.get('mac_manifest_sha256')} -> {payload['mac_manifest_sha256']})")
    path.write_text(t1.dumps(payload))
    return "written"


# --- worker (inside the container) --------------------------------------------------------------

GPU_VISIBLE = "GPU_NOT_ISOLATED"


def rss_mb(maxrss, system=None):
    """ru_maxrss in MB (kilobytes on Linux, bytes on macOS)."""
    system = system or sys.platform
    return round(maxrss / (1048576 if system == "darwin" else 1024), 1)


def peak_rss():
    import resource
    own = rss_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child = rss_mb(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    cg = None
    for p in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            cg = round(int(Path(p).read_text().strip()) / 1048576, 1)
            break
        except (OSError, ValueError):
            continue
    return {"process_peak_rss_mb": own, "children_peak_rss_mb": child,
            "peak_rss_mb": max(own, child), "cgroup_memory_peak_mb": cg}


def configure_torch(torch):
    import random

    import numpy as np
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(INTEROP_THREADS)
    torch.use_deterministic_algorithms(True, warn_only=True)
    got = {"num_threads": torch.get_num_threads(), "num_interop_threads":
           torch.get_num_interop_threads(), "deterministic": torch.are_deterministic_algorithms_enabled(),
           "cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
           "thread_env": {k: os.environ.get(k) for k in THREAD_ENV},
           "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}
    want = {"num_threads": CPU_THREADS, "num_interop_threads": INTEROP_THREADS,
            "deterministic": True, "cuda_available": False, "thread_env": THREAD_ENV,
            "PYTHONHASHSEED": "0"}
    if got["cuda_available"]:
        raise t2.NotRunnable(GPU_VISIBLE, "a CUDA device is visible inside the CPU pilot")
    bad = {k: got[k] for k in want if got[k] != want[k]}
    if bad:
        raise t2.NotRunnable(t2.ENVIRONMENT, f"thread / determinism settings not applied: {bad}")
    return got


def worker(cid, run_index, clips, cache_root=None, corpus_root=None,
           manifest_path=t2.MANIFEST, mac_manifest_path=MAC_MANIFEST):
    """In-container entry: isolation -> seals -> pins -> environment -> model -> clips (CPU)."""
    t2.require_admitted(cid)
    cache_root = Path(cache_root or os.environ.get("R19_CACHE", t2.CONTAINER_CACHE))
    corpus_root = Path(corpus_root or os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS))
    out = {"candidate_id": cid, "run": run_index, "isolation": None, "environment": None,
           "model_load_s": None, "results": [], "candidate_status": None, "memory": None}

    def all_not_runnable(code, detail):
        out["candidate_status"] = {"status": t2.NOT_RUNNABLE, "error_code": code,
                                   "error_detail": detail}
        out["results"] = [dict(t2.score_result(cid, t2.NOT_RUNNABLE, DEVICE, error_code=code,
                                               error_detail=detail), sha256=c["sha256"],
                               role=c["role"]) for c in clips]
        return out

    try:
        out["isolation"] = check_mac_network_isolation()
        manifest = json.loads(Path(manifest_path).read_text())
        if t2.verify_manifest_seal(manifest) != R19_T2_MANIFEST_SHA256:
            raise Refusal("R19-T2 manifest is not the sealed reference")
        mac = json.loads(Path(mac_manifest_path).read_text())
        verify_mac_manifest_seal(mac)
        t2.verify_candidate_in_container(cid, manifest, cache_root)
        import torch
        out["environment"] = configure_torch(torch)
        if torch.__version__ != mac["container_image"]["library_versions"]["torch"]:
            raise t2.NotRunnable(t2.ENVIRONMENT, f"torch {torch.__version__} is not the sealed "
                                                 f"{mac['container_image']['library_versions']['torch']}")
    except t2.NotRunnable as e:
        return all_not_runnable(e.code, e.detail)
    except t2.Refusal as e:
        return all_not_runnable(t2.PROTOCOL_MISMATCH, str(e))
    try:
        t0 = time.perf_counter()
        runner = (RUNNERS[cid](cache_root, manifest, DEVICE) if cid == D3 else
                  RUNNERS[cid](cid, cache_root, manifest, DEVICE))
        out["model_load_s"] = round(time.perf_counter() - t0, 3)
        out["memory_after_model_load"] = peak_rss()
    except t2.NotRunnable as e:
        return all_not_runnable(e.code, e.detail)
    except Exception as e:  # noqa: BLE001
        return all_not_runnable(t2.MODEL_CONSTRUCTION, f"{type(e).__name__}: {str(e)[:300]}")
    c = manifest["candidates"][cid]
    base_meta = {"candidate_id": cid, "code_commit": c["code"]["commit"],
                 "weights_sha256": {w["file"]: w["sha256"] for w in c["weights"]},
                 "frame_policy": t2.FRAME_POLICY_ID[cid],
                 "decode_backend": "ffmpeg_lossless_png_rgb24", "network_isolated": True,
                 "video_score_aggregation": t2.AGGREGATION[cid],
                 "manifest_sha256": manifest["manifest_sha256"],
                 "mac_manifest_sha256": mac["mac_manifest_sha256"]}
    for clip in clips:
        r = t2.score_clip(runner, cid, corpus_root / clip["canonical_path"], DEVICE, base_meta,
                          torch_mod=torch)
        out["results"].append(dict(r, sha256=clip["sha256"], role=clip["role"],
                                   memory_after_clip=peak_rss()))
    out["memory"] = peak_rss()
    out["candidate_status"] = {"status": "RUNNABLE", "error_code": None, "error_detail": None}
    return out


# --- smoke-parity (host side) -------------------------------------------------------------------

RESULT_MARK = "R19TMAC_RESULT "


def run_container(cmd, name, timeout_s):
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "stop", name], capture_output=True)
        return None, "timeout", round(time.perf_counter() - t0, 3)
    wall = round(time.perf_counter() - t0, 3)
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith(RESULT_MARK)), None)
    if line is None:
        return None, f"exit {r.returncode}: {(r.stderr or '').strip()[-400:]}", wall
    return json.loads(line[len(RESULT_MARK):]), None, wall


def compare_to_reference(cid, mac_rows, ref_rows):
    """Mac run 1 vs Ubuntu run 1, per clip: metadata exact, every unit and video within tolerance."""
    tol = TOLERANCE[cid]
    ref = {r["sha256"]: r for r in ref_rows}
    rows = []
    for m in mac_rows:
        u = ref.get(m["sha256"])
        bad, unit_diffs, video_diff = [], [], None
        if u is None:
            bad.append("clip absent from the reference")
        elif m["status"] != t2.SUCCESS or u["status"] != t2.SUCCESS:
            bad.append(f"status mac {m['status']} / reference {u['status']}")
        else:
            for k in META_KEYS:
                if k in u["metadata"] and m["metadata"].get(k) != u["metadata"][k]:
                    bad.append(f"metadata {k} differs")
            if len(m["unit_scores"]) != len(u["unit_scores"]):
                bad.append(f"{len(m['unit_scores'])} units vs {len(u['unit_scores'])}")
            for a, b in zip(m["unit_scores"], u["unit_scores"]):
                if (a["index"], a["frame_or_window_span"]) != (b["index"], b["frame_or_window_span"]):
                    bad.append(f"unit {b['index']} index/span differs")
                d = max(abs(a["raw_score"] - b["raw_score"]),
                        abs(a["ai_positive_score"] - b["ai_positive_score"]))
                unit_diffs.append(d)
                if not d <= tol:
                    bad.append(f"unit {b['index']} |diff| {d:.3e} > {tol:g}")
            video_diff = abs(m["video_score"] - u["video_score"])
            if not video_diff <= tol:
                bad.append(f"video_score |diff| {video_diff:.3e} > {tol:g}")
        rows.append({"sha256": m["sha256"], "role": m["role"],
                     "mac_video_score": m.get("video_score"),
                     "ubuntu_video_score": u.get("video_score") if u else None,
                     "video_abs_diff": video_diff,
                     "max_unit_abs_diff": max(unit_diffs) if unit_diffs else None,
                     "unit_abs_diffs": unit_diffs, "tolerance_abs": tol,
                     "classification": MATCH if not bad else MISMATCH, "mismatches": bad})
    order_m = [r["sha256"] for r in sorted(rows, key=lambda r: (r["mac_video_score"] is None,
                                                                 r["mac_video_score"] or 0))]
    order_u = [r["sha256"] for r in sorted(rows, key=lambda r: (r["ubuntu_video_score"] is None,
                                                                 r["ubuntu_video_score"] or 0))]
    complete = len(rows) == len(ref_rows) == len(mac_rows) == 3
    ok = complete and all(r["classification"] == MATCH for r in rows) and order_m == order_u
    return {"clips_compared": len(rows), "tolerance_abs": tol, "rows": rows,
            "video_score_order_matches_reference": order_m == order_u,
            "max_unit_abs_diff": max((r["max_unit_abs_diff"] or 0.0) for r in rows) if rows else None,
            "max_video_abs_diff": max((r["video_abs_diff"] or 0.0) for r in rows) if rows else None,
            "cross_platform_mismatch_count": sum(r["classification"] == MISMATCH for r in rows),
            "parity_passed": ok}


def dev_megapixel_frames(ref_corvi):
    """The sealed R19-T2 155-clip DEV megapixel-frame total, back-derived from its projection."""
    b = ref_corvi["budget_projection"]
    total = (b["projected_dev_155_hours"] * 3600 - (b["model_load_s"] or 0)) / \
        b["s_per_megapixel_frame"]
    # projected hours carry 2 decimals (+-18 s) and s/MP-frame 3 decimals: bound the constant.
    bound = (0.005 * 3600) / b["s_per_megapixel_frame"] + total * 0.0005 / b["s_per_megapixel_frame"]
    return round(total, 3), round(bound, 3)


def project_runtime(cid, run1, model_load_s, ref_corvi=None):
    ok = [r for r in run1 if r["status"] == t2.SUCCESS]
    if len(ok) != len(run1) or not ok:
        return {"basis": "not every smoke execution succeeded", "projected_dev_155_hours": None,
                "notice": EXTRAPOLATION_NOTICE}
    mean_clip = sum(r["runtime_s"] for r in ok) / len(ok)
    out = {"smoke_success_clips": len(ok), "mean_runtime_s_per_clip": round(mean_clip, 3),
           "model_load_s": model_load_s, "notice": EXTRAPOLATION_NOTICE}
    if cid == CORVI:
        mpix = sum(h * w / 1e6 for r in ok for h, w in r["metadata"]["model_input_hw"])
        s_per = sum(r["runtime_s"] for r in ok) / mpix
        dev_mp, bound = dev_megapixel_frames(ref_corvi)
        total = dev_mp * s_per
        out.update(basis=limits()["extrapolation"][CORVI], s_per_megapixel_frame=round(s_per, 4),
                   smoke_megapixel_frames=round(mpix, 4), dev_megapixel_frames=dev_mp,
                   dev_megapixel_frames_rounding_bound=bound)
    else:
        total = mean_clip * DEV_CASES
        out["basis"] = limits()["extrapolation"][cid]
    out["projected_dev_155_hours"] = round((total + (model_load_s or 0)) / 3600, 3)
    return out


def candidate_gates(cid, det, parity, memory_peak, budget, isolation, envs, cen):
    rss_ok = memory_peak is not None and memory_peak <= RSS_LIMIT_MB[cid]
    hours = budget.get("projected_dev_155_hours")
    return {
        "G_MAC_1_pins_and_seals": cen["not_runnable_count"] == 0,
        "G_MAC_2_network_and_gpu_isolation": bool(isolation) and all(
            i and i.get("network_isolated") for i in isolation) and bool(envs) and all(
            e and e.get("cuda_available") is False for e in envs),
        "G_MAC_3_repeat_determinism": det["all_identical"] and det["clips_compared"] == 3,
        "G_MAC_4_reference_parity": parity["parity_passed"],
        "G_MAC_5_memory_and_runtime": rss_ok and hours is not None and
        hours <= RUNTIME_LIMIT_H[cid],
    }


def execute_candidate(cid, clips, ref, timeout_s, launch, order, name_prefix="r19mac"):
    """Run 1 and run 2 of one candidate on all clips, one container at a time; gate the result."""
    runs, isolation, envs, loads, cmds, mem, walls = {}, [], [], {}, {}, [], {}
    for run_index in (1, 2):
        name = f"{name_prefix}-{cid.lower().replace('_', '-')}-run{run_index}"
        cmd = docker_command(cid, run_index, json.dumps(clips), name)
        cmds[str(run_index)] = " ".join(cmd[:cmd.index(MAC_IMAGE) + 1]) + " ..."
        order.append((cid, run_index))
        got, err, wall = launch(cmd, name, timeout_s)
        walls[str(run_index)] = wall
        if got is None:
            got = {"isolation": None, "environment": None, "model_load_s": None,
                   "memory": None, "results": [
                       dict(t2.score_result(cid, t2.NOT_RUNNABLE, DEVICE,
                                            error_code=t2.WORKER_ERROR, error_detail=err),
                            sha256=c["sha256"], role=c["role"]) for c in clips]}
        runs[run_index] = got["results"]
        isolation.append(got.get("isolation"))
        envs.append(got.get("environment"))
        loads[str(run_index)] = got.get("model_load_s")
        mem.append(got.get("memory"))
    executions = runs[1] + runs[2]
    cen = t2.census(executions)
    det = t2.determinism(runs[1], runs[2])
    parity = compare_to_reference(cid, runs[1], ref["candidates"][cid]["runs"]["1"])
    peaks = [m["peak_rss_mb"] for m in mem if m]
    peak = max(peaks) if len(peaks) == 2 else None
    budget = project_runtime(cid, runs[1], loads["1"], ref["candidates"][CORVI])
    gates = candidate_gates(cid, det, parity, peak, budget, isolation, envs, cen)
    return {"candidate_id": cid, "executed": True, "device": DEVICE,
            "ubuntu_reference_device": t2.DEVICE[cid],
            "runs": {str(k): v for k, v in runs.items()},
            "docker_command_prefix": cmds, "isolation": isolation, "environment": envs,
            "model_load_s": loads, "container_wall_s": walls, "memory": mem,
            "census_all_executions": cen, "determinism": det, "reference_parity": parity,
            "peak_rss_mb": peak, "peak_rss_limit_mb": RSS_LIMIT_MB[cid],
            "runtime_projection": budget,
            "dev_runtime_limit_hours": RUNTIME_LIMIT_H[cid], "gates": gates,
            "all_gates_passed": all(gates.values())}


def smoke_parity(manifest_path=t2.MANIFEST, mac_manifest_path=MAC_MANIFEST, smoke_path=t2.SMOKE,
                 out_path=PARITY, timeout_s=4 * 3600, launch=run_container, references=None,
                 corpus=CORPUS):
    references = references or verify_references(manifest_path, smoke_path)
    manifest = json.loads(Path(manifest_path).read_text())
    mac = json.loads(Path(mac_manifest_path).read_text())
    mac_sha = verify_mac_manifest_seal(mac)
    ref = json.loads(Path(smoke_path).read_text())
    clips = manifest["smoke_selection"]["clips"]
    for c in clips:  # corpus identity; read-only
        if t2.sha256_file(Path(corpus) / c["canonical_path"]) != c["sha256"]:
            raise Refusal(f"corpus file for {c['sha256'][:12]} does not match its sha256")
    per, order, stopped = {}, [], None
    for cid in ADMITTED:
        if stopped:
            per[cid] = {"candidate_id": cid, "executed": False,
                        "not_executed_reason": f"STOP after {stopped} failed a gate"}
            continue
        per[cid] = execute_candidate(cid, clips, ref, timeout_s, launch, order)
        if not per[cid]["all_gates_passed"]:
            stopped = cid
    executed = [p for p in per.values() if p["executed"]]
    hours = [p["runtime_projection"]["projected_dev_155_hours"] for p in executed]
    total = round(sum(hours), 3) if len(executed) == 3 and None not in hours else None
    gates = {g: all(p["gates"][g] for p in executed) and len(executed) == 3
             for g in next(iter(executed))["gates"]} if executed else {}
    if gates:
        gates["G_MAC_1_pins_and_seals"] = gates["G_MAC_1_pins_and_seals"] and references["verified"]
        gates["G_MAC_5_memory_and_17h_runtime_budget"] = (
            gates.pop("G_MAC_5_memory_and_runtime") and total is not None and
            total <= TOTAL_RUNTIME_LIMIT_H)
    payload = {
        "schema_version": SCHEMA_PARITY, "task_id": TASK_ID, "authority": AUTHORITY,
        "mac_manifest_sha256": mac_sha, "r19_t2_manifest_sha256": R19_T2_MANIFEST_SHA256,
        "r19_t2_smoke_sha256": R19_T2_SMOKE_SHA256, "references": references,
        "partition": "DEV", "smoke_clips": clips,
        "execution_order": [f"{c} run {r}" for c, r in order],
        "inference_executions": sum(len(p["runs"]["1"]) + len(p["runs"]["2"]) for p in executed),
        "candidates": per,
        "total_projected_dev_155_hours": total,
        "total_dev_runtime_limit_hours": TOTAL_RUNTIME_LIMIT_H,
        "extrapolation_notice": EXTRAPOLATION_NOTICE,
        "gates": gates,
        "G_MAC_6_fail_closed_guards": "proven by scripts/eval/tests/test_r19_t2_mac_pilot.py "
                                      "(unit tests; not a runtime gate)",
        "outcome": "PASS" if gates and all(gates.values()) else
        f"STOPPED_FOR_ARCHITECT_REVIEW ({stopped or 'total budget / gate'} failed)",
        "scope": "CPU compatibility and reproducibility only: no AUROC, AUPRC, ROC, TPR/FPR, "
                 "separation, ranking, threshold, tuning or candidate drop is computed",
        "locked_test_loaded": False, "val_loaded": False, "full_dev_scored": False,
        "production_ruleset": references["production_ruleset"],
    }
    t2.assert_no_discrimination_metrics(payload)
    payload["mac_parity_sha256"] = t2.canonical_sha256(payload, key="mac_parity_sha256")
    Path(out_path).write_text(t1.dumps(payload))
    return payload


# --- supplemental diagnostic follow-up (Architect ruling: STOP CONFIRMED) ----------------------
# The original pilot stopped at D3 G_MAC_4. The ruling approves, separately sealed: CLIPDET and
# CORVI twice on the same 3 clips in the unchanged sealed environment, plus read-only D3 frame-hash
# and environment-contract diagnostics (no D3 inference). The original sealed manifest, parity
# results and report are verified byte-identical before and after and are never written.

SUPPLEMENTAL = t2.BASELINES / "r19_t2_mac_supplemental_results.json"
SUPP_REPORT = REPO / "docs/ai/r19_t2_mac_supplemental_report.md"
SCHEMA_SUPPLEMENTAL = "r19-t2-mac-supplemental-1"
SUPP_TASK_ID = "R19-T2-MAC-SUPPLEMENTAL"
SUPP_AUTHORITY = ("Architect ruling R19-T2-MAC: STOP CONFIRMED; bounded diagnostic follow-up "
                  "(CLIPDET + CORVI only; D3 read-only diagnostics)")
SUPPLEMENTAL_CANDIDATES = (CLIPDET, CORVI)
SEALED_MAC_MANIFEST_SHA256 = "d14a95e3f3a4ba1c7e2414aefbd823f1e437c6faebc7cea60bfa63ada181056b"
SEALED_PARITY_SHA256 = "f72bba44654b17944033bc1d3e810221f2895888cd539301553c123dfc4b2ae6"
# Read-only record from /Volumes/WD_BLACK/ai-ubuntu-backup-2026-11-23/images.json (backup host
# inventory; no archive extracted). The R19-T2 eval image itself is not listed there.
UBUNTU_BASE_INVENTORY = {"image_id": "sha256:c2332e400010e55cfae59318abb86935df813e5b0a8fc8d85a87f"
                                     "34564f7d8bd", "tag": "deepguard-api-worker:latest",
                         "platform": "linux/amd64", "python": "3.12.14",
                         "created": "2026-10-07T18:32:47.624545826Z",
                         "ffmpeg": "not recorded (R19-T2 manifest and backup inventory)"}
D3_FRAMES_MARK = "R19TMAC_D3FRAMES "
PRIOR_UNSEALED_ATTEMPTS = [{
    "attempt": 1, "date": "2026-11-28",
    "executed": "D3 frame-hash diagnostic + CLIPDET runs 1-2 + CORVI runs 1-2 (12 inference "
                "executions, same sealed environment and clips)",
    "outcome": "refused before sealing by the no-discrimination-metric guard: the D3 diagnostic "
               "key 'torch.get_float32_matmul_precision' ends in '_precision'",
    "results_written": False, "scores_viewed": False,
    "action": "key renamed to 'torch.float32_matmul_mode'; identical protocol re-run once, "
              "approved by the user"}]


def file_sha256s(paths):
    return {str(Path(p).relative_to(REPO)): t2.sha256_file(p) for p in paths}


def verify_original_pilot(mac_path=MAC_MANIFEST, parity_path=PARITY):
    """The stopped pilot's sealed manifest and parity results, exactly as sealed. Read only."""
    mac = json.loads(Path(mac_path).read_text())
    if verify_mac_manifest_seal(mac) != SEALED_MAC_MANIFEST_SHA256:
        raise Refusal("the sealed Mac manifest is not the one the original pilot used")
    par = json.loads(Path(parity_path).read_text())
    if (not seal_ok(par, "mac_parity_sha256") or
            par["mac_parity_sha256"] != SEALED_PARITY_SHA256 or
            par["mac_manifest_sha256"] != SEALED_MAC_MANIFEST_SHA256):
        raise Refusal("the original pilot's parity results do not verify")
    d3 = par["candidates"][D3]
    return mac, par, {"mac_manifest_sha256": SEALED_MAC_MANIFEST_SHA256,
                      "mac_parity_sha256": SEALED_PARITY_SHA256,
                      "original_outcome": par["outcome"],
                      "d3_G_MAC_4_reference_parity": d3["gates"]["G_MAC_4_reference_parity"],
                      "d3_cross_platform_mismatch_count":
                          d3["reference_parity"]["cross_platform_mismatch_count"],
                      "d3_recorded_projected_dev_155_hours":
                          d3["runtime_projection"]["projected_dev_155_hours"],
                      "status": "STOPPED, recorded FAIL; not overwritten or reinterpreted"}


def d3_frames_worker(clips, cache_root=None, corpus_root=None, manifest_path=t2.MANIFEST,
                     mac_manifest_path=MAC_MANIFEST):
    """In-container, model-free: hash D3's decoded window PNGs and its preprocessed input tensor
    (upstream read_video, verbatim) twice per clip. No encoder is constructed or run."""
    cache_root = Path(cache_root or os.environ.get("R19_CACHE", t2.CONTAINER_CACHE))
    corpus_root = Path(corpus_root or os.environ.get("R19_CORPUS", t2.CONTAINER_CORPUS))
    out = {"isolation": None, "status": None, "model_constructed": False, "clips": []}
    try:
        out["isolation"] = check_mac_network_isolation()
        manifest = json.loads(Path(manifest_path).read_text())
        if t2.verify_manifest_seal(manifest) != R19_T2_MANIFEST_SHA256:
            raise Refusal("R19-T2 manifest is not the sealed reference")
        verify_mac_manifest_seal(json.loads(Path(mac_manifest_path).read_text()))
        c = t2.verify_candidate_in_container(D3, manifest, cache_root)
    except (t2.NotRunnable, t2.Refusal) as e:
        out["status"] = f"NOT_RUNNABLE: {e}"
        return out
    import tempfile

    import numpy as np
    import torch
    out["torch_tf32_defaults"] = {
        "torch.backends.cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "torch.backends.cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "torch.float32_matmul_mode": torch.get_float32_matmul_precision(),
        "torch": torch.__version__}
    ver = _run(["ffmpeg", "-version"]).stdout.splitlines()
    out["ffmpeg_version"] = [ln for ln in ver if ln.startswith(("ffmpeg version", "libavcodec",
                                                                 "libswscale", "libavutil"))]
    sys.path.insert(0, str(cache_root / c["code"]["cache_path"]))
    from data.datasets import read_video, set_preprocessing  # upstream, verbatim
    trans = set_preprocessing(None, None)
    for clip in clips:
        reps = []
        for _ in (1, 2):
            with tempfile.TemporaryDirectory(prefix="r19mac_d3f_") as wd:
                win, n, used, _probe = t2.extract_d3_window(corpus_root / clip["canonical_path"], wd)
                pngs = sorted(Path(win).glob("*.png"), key=lambda p: int(p.stem))
                arr = np.ascontiguousarray(read_video(str(win), trans=trans).numpy())
                png = [t2.sha256_file(p) for p in pngs]
                reps.append({"frames_decoded_in_window": n, "frames_used": used,
                             "png_sha256": png,
                             "png_listing_sha256": t1.sha256_bytes("\n".join(png).encode()),
                             "input_tensor_shape": list(arr.shape),
                             "input_tensor_dtype": str(arr.dtype),
                             "input_tensor_sha256": t1.sha256_bytes(arr.tobytes())})
        out["clips"].append({"sha256": clip["sha256"], "role": clip["role"], "decode": reps[0],
                             "repeat_decode_identical": reps[0] == reps[1]})
    out["status"] = "OK"
    return out


def d3_environment_contract(r19_manifest, mac, source_text=None, xclip_config=None):
    """Read-only comparison of what the sealed contracts pin for D3 on each platform."""
    lv = r19_manifest["container_image"]["library_versions"]
    det = r19_manifest["frozen_protocols"]["determinism"]
    src = source_text if source_text is not None else Path(t2.__file__).read_text()
    cfg = xclip_config
    if cfg is None:
        p = CACHE / t2.artifact_rel("hf", t2.XCLIP_REPO, t2.XCLIP_REV, "config.json")
        cfg = json.loads(p.read_text()) if p.is_file() else {}
    vis = cfg.get("vision_config") or {}
    mi = mac["container_image"]
    return {
        "ubuntu_reference": {"device": t2.DEVICE[D3], "torch": lv["torch"],
                             "torch_cuda": lv["torch_cuda"],
                             "image_id": r19_manifest["container_image"]["image_id"],
                             "base_image": UBUNTU_BASE_INVENTORY,
                             "base_image_id_matches_sealed":
                                 r19_manifest["container_image"]["base_image_id"] ==
                                 UBUNTU_BASE_INVENTORY["image_id"],
                             "sealed_determinism": det},
        "mac": {"device": DEVICE, "torch": mi["library_versions"]["torch"],
                "platform": mi["image_architecture"], "python": mi["python"],
                "ffmpeg": mi["ffmpeg"], "image_id": mi["image_id"]},
        "tf32_pinned_by_sealed_r19_t2_contract": any("tf32" in str(k).lower() or
                                                     "tf32" in str(v).lower()
                                                     for k, v in det.items()),
        "tf32_set_anywhere_in_r19_t2_source": "tf32" in src.lower(),
        "xclip_vision_patch_embedding": {"patch_size": vis.get("patch_size"),
                                         "hidden_size": vis.get("hidden_size"),
                                         "layer": "Conv2d (XCLIPVisionEmbeddings.patch_embedding)"},
        "decoded_frame_hashes_in_r19_t2_reference": False,
        "ffmpeg_version_in_r19_t2_reference": False,
    }


def image_id_of(ref, run=_run):
    r = run(["docker", "image", "inspect", ref, "--format", "{{.Id}}"])
    return r.stdout.strip() if r.returncode == 0 else None


def supplemental(candidates=SUPPLEMENTAL_CANDIDATES, manifest_path=t2.MANIFEST,
                 mac_manifest_path=MAC_MANIFEST, parity_path=PARITY, smoke_path=t2.SMOKE,
                 out_path=SUPPLEMENTAL, timeout_s=4 * 3600, launch=run_container,
                 frames_launch=None, references=None, corpus=CORPUS, image_check=image_id_of,
                 protected=(MAC_MANIFEST, PARITY, REPORT)):
    for cid in candidates:
        if cid not in SUPPLEMENTAL_CANDIDATES:
            raise Refusal(f"{cid}: only CLIPDET and CORVI inference is approved (no D3 rerun)")
    if Path(out_path).resolve() in {Path(p).resolve() for p in protected}:
        raise Refusal("the supplemental run may never write the original pilot's artifacts")
    references = references or verify_references(manifest_path, smoke_path)
    mac, par, original = verify_original_pilot(mac_manifest_path, parity_path)
    before = {str(p): t2.sha256_file(p) for p in protected if Path(p).exists()}
    if image_check(MAC_IMAGE) != mac["container_image"]["image_id"]:
        raise Refusal(f"{MAC_IMAGE} no longer points to the sealed image "
                      f"{mac['container_image']['image_id']}")
    manifest = json.loads(Path(manifest_path).read_text())
    ref = json.loads(Path(smoke_path).read_text())
    clips = manifest["smoke_selection"]["clips"]
    for c in clips:
        if t2.sha256_file(Path(corpus) / c["canonical_path"]) != c["sha256"]:
            raise Refusal(f"corpus file for {c['sha256'][:12]} does not match its sha256")
    order = []
    name = "r19mac-supp-d3-frames"
    cmd = isolated_prefix(name) + ["-m", "scripts.eval.r19_t2_mac_pilot", "_d3_frames",
                                   "--clips", json.dumps(clips)]
    assert_mac_isolated_command(cmd)
    order.append("D3 read-only frame-hash diagnostic (no model)")
    frames, err, _ = (frames_launch or run_frames_container)(cmd, name, timeout_s)
    d3_diag = frames if frames is not None else {"status": f"CONTAINER_ERROR: {err}"}
    d3_contract = d3_environment_contract(manifest, mac)
    t2.assert_no_discrimination_metrics({"d3": d3_diag, "contract": d3_contract})  # before inference
    per = {}
    for cid in candidates:
        per[cid] = execute_candidate(cid, clips, ref, timeout_s, launch, order, "r19mac-supp")
    after = {str(p): t2.sha256_file(p) for p in protected if Path(p).exists()}
    if after != before:
        raise Refusal("an original pilot artifact changed during the supplemental run")
    hours = {cid: p["runtime_projection"]["projected_dev_155_hours"] for cid, p in per.items()}
    est = None if None in hours.values() or len(hours) != 2 else round(
        sum(hours.values()) + original["d3_recorded_projected_dev_155_hours"], 3)
    payload = {
        "schema_version": SCHEMA_SUPPLEMENTAL, "task_id": SUPP_TASK_ID, "authority": SUPP_AUTHORITY,
        "mac_manifest_sha256": mac["mac_manifest_sha256"],
        "r19_t2_manifest_sha256": R19_T2_MANIFEST_SHA256,
        "r19_t2_smoke_sha256": R19_T2_SMOKE_SHA256, "references": references,
        "original_pilot": original,
        "original_artifacts_sha256_unchanged": {k.replace(str(REPO) + "/", ""): v
                                                for k, v in after.items()},
        "image_id_verified": mac["container_image"]["image_id"],
        "partition": "DEV", "smoke_clips": clips, "execution_order": [
            o if isinstance(o, str) else f"{o[0]} run {o[1]}" for o in order],
        "inference_executions": sum(len(p["runs"]["1"]) + len(p["runs"]["2"]) for p in per.values()),
        "d3_inference_executions": 0,
        "prior_unsealed_attempts": PRIOR_UNSEALED_ATTEMPTS,
        "candidates": per,
        "d3_frame_diagnostics": d3_diag,
        "d3_environment_contract": d3_contract,
        "estimated_total_dev_155_hours_with_d3_recorded": est,
        "total_dev_runtime_limit_hours": TOTAL_RUNTIME_LIMIT_H,
        "extrapolation_notice": EXTRAPOLATION_NOTICE,
        "scope": "bounded diagnostic follow-up: CPU compatibility and reproducibility only; no "
                 "AUROC, AUPRC, ROC, TPR/FPR, separation, ranking, threshold, tuning or candidate "
                 "drop; the original pilot stays STOPPED with D3 G_MAC_4 recorded as FAIL",
        "locked_test_loaded": False, "val_loaded": False, "full_dev_scored": False,
        "production_ruleset": references["production_ruleset"],
    }
    t2.assert_no_discrimination_metrics(payload)
    payload["supplemental_sha256"] = t2.canonical_sha256(payload, key="supplemental_sha256")
    Path(out_path).write_text(t1.dumps(payload))
    return payload


def run_frames_container(cmd, name, timeout_s):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "stop", name], capture_output=True)
        return None, "timeout", None
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith(D3_FRAMES_MARK)),
                None)
    if line is None:
        return None, f"exit {r.returncode}: {(r.stderr or '').strip()[-400:]}", None
    return json.loads(line[len(D3_FRAMES_MARK):]), None, None


PASS, FAIL, NOT_EVALUABLE = "PASS", "FAIL", "NOT_EVALUABLE"
GATES = ("G_MAC_1_pins_and_seals", "G_MAC_2_network_and_gpu_isolation",
         "G_MAC_3_repeat_determinism", "G_MAC_4_reference_parity", "G_MAC_5_memory_and_runtime")


def _killed(p):
    return any((r.get("error_code") == t2.WORKER_ERROR and
                str(r.get("error_detail") or "").startswith("exit 137"))
               for rows in p["runs"].values() for r in rows)


def gate_status(p):
    """Presentation of one executed candidate's gates from its sealed evidence (read only).

    A measurement that does not exist (no container record, no SUCCESS score, no RSS) is
    NOT_EVALUABLE. A container killed with exit 137 under the sealed memory cap is a G_MAC_5 FAIL.
    The sealed booleans are never changed; this only decides how they are shown."""
    g = p["gates"]
    records = [i for i in p["isolation"] if i]
    ok_both = [r for r in p["determinism"]["rows"]
               if r["status_run_1"] == t2.SUCCESS and r["status_run_2"] == t2.SUCCESS]
    mac_ok = [r for r in p["runs"]["1"] if r["status"] == t2.SUCCESS]
    out = {}
    out[GATES[0]] = ((PASS if g[GATES[0]] else FAIL), "in-container pin verification") \
        if records else (NOT_EVALUABLE, "no container returned a verification record")
    if not records:
        out[GATES[1]] = (NOT_EVALUABLE, "no container returned an isolation record")
    elif any(not i.get("network_isolated") for i in records) or any(
            e and e.get("cuda_available") for e in p["environment"]):
        out[GATES[1]] = (FAIL, "isolation or GPU violation recorded")
    elif len(records) < len(p["isolation"]):
        out[GATES[1]] = (NOT_EVALUABLE, "isolation record missing for a container")
    else:
        out[GATES[1]] = ((PASS if g[GATES[1]] else FAIL), "in-container isolation record")
    out[GATES[2]] = ((PASS if g[GATES[2]] else FAIL), f"{len(ok_both)} clip(s) scored in both "
                     "runs") if ok_both else (NOT_EVALUABLE, "no clip scored in both runs")
    out[GATES[3]] = ((PASS if g[GATES[3]] else FAIL), f"{len(mac_ok)} Mac run-1 score(s)") \
        if mac_ok else (NOT_EVALUABLE, "no Mac run-1 score to compare")
    if _killed(p):
        out[GATES[4]] = (FAIL, "container killed (exit 137) under the sealed 6 GB cap; peak RSS "
                               "and runtime not measurable")
    elif p["peak_rss_mb"] is None or p["runtime_projection"].get("projected_dev_155_hours") is None:
        out[GATES[4]] = (NOT_EVALUABLE, "peak RSS or runtime projection unavailable")
    else:
        out[GATES[4]] = ((PASS if g[GATES[4]] else FAIL), f"peak RSS {p['peak_rss_mb']} MB, "
                         f"{p['runtime_projection']['projected_dev_155_hours']} h")
    return out


def pilot_gate_status(candidates, expected=ADMITTED):
    """Pilot-level presentation: FAIL if an executed candidate failed; PASS only if every
    expected candidate executed and passed; otherwise NOT_EVALUABLE (incomplete coverage)."""
    per = {cid: gate_status(p) for cid, p in candidates.items() if p.get("executed")}
    out = {}
    for g in GATES:
        st = [per[c][g][0] for c in per]
        if FAIL in st:
            out[g] = (FAIL, "failed by " + ", ".join(c for c in per if per[c][g][0] == FAIL))
        elif len(per) == len(expected) and all(s == PASS for s in st):
            out[g] = (PASS, "all candidates")
        else:
            missing = [c for c in expected if c not in per]
            out[g] = (NOT_EVALUABLE, "not executed: " + ", ".join(missing) if missing else
                      "a candidate's measurement is unavailable")
    return out


def gate_table_lines(candidates):
    L = ["| Candidate | " + " | ".join(GATES) + " |", "|---|" + "---|" * len(GATES)]
    for cid, p in candidates.items():
        if not p.get("executed"):
            L.append(f"| `{cid}` | " + " | ".join(["NOT_EVALUABLE (not executed)"] * len(GATES)) +
                     " |")
            continue
        s = gate_status(p)
        L.append(f"| `{cid}` | " + " | ".join(f"**{s[g][0]}** ({s[g][1]})" for g in GATES) + " |")
    return L


def render_supplemental_report(sp, git):
    L = []
    a = L.append
    o = sp["original_pilot"]
    a("# R19-T2-MAC Supplemental Diagnostic Follow-up (CLIPDET, CORVI; D3 read-only)\n")
    a(f"Authority: {SUPP_AUTHORITY}.  ")
    a(f"Supplemental results `supplemental_sha256`: `{sp['supplemental_sha256']}`.  ")
    a(f"Sealed Mac manifest used unchanged: `{sp['mac_manifest_sha256']}`; image "
      f"`{sp['image_id_verified']}`.  ")
    a("Status: **STOPPED for Architect review.** No FINAL PASS is claimed; R19-T3 not started.\n")
    a("> The original pilot is untouched: `mac_parity_sha256` "
      f"`{o['mac_parity_sha256']}`, outcome `{o['original_outcome']}`, D3 G_MAC_4 "
      f"**{_f(o['d3_G_MAC_4_reference_parity'])}** ({o['d3_cross_platform_mismatch_count']}/3 "
      "CROSS_PLATFORM_MISMATCH) stays a recorded FAIL. Its files were byte-identical before and "
      "after this run:\n")
    for k, v in sp["original_artifacts_sha256_unchanged"].items():
        a(f"> - `{k}` `{v}`")
    a("\n> Scope: CPU compatibility and reproducibility only; no discrimination metric computed.\n")
    a("## 1. Executions\n")
    a(f"Order: {'; '.join(sp['execution_order'])}. Inference executions: "
      f"**{sp['inference_executions']}** (D3: {sp['d3_inference_executions']}).\n")
    for pa in sp.get("prior_unsealed_attempts", []):
        a(f"> **Disclosure — prior unsealed attempt {pa['attempt']} ({pa['date']}):** "
          f"{pa['executed']}. {pa['outcome']}. Results written: {pa['results_written']}; scores "
          f"viewed: {pa['scores_viewed']}. {pa['action']}.\n")
    a("| Candidate | Run | Role | Status | units | video_score | runtime s | RSS MB after clip |")
    a("|---|---|---|---|---|---|---|---|")
    for cid, p in sp["candidates"].items():
        for run_index, rows in p["runs"].items():
            for x in rows:
                m = x.get("memory_after_clip") or {}
                a(f"| `{cid}` | {run_index} | {x['role']} | {x['status']} {x['error_code'] or ''} | "
                  f"{len(x['unit_scores'])} | {_f(x['video_score'], 10)} | "
                  f"{_f(x['runtime_s'], 2)} | {_f(m.get('peak_rss_mb'), 1)} |")
    a("\n## 2. Repeat determinism\n")
    for cid, p in sp["candidates"].items():
        d = p["determinism"]
        a(f"- `{cid}`: {d['clips_compared']} clips, bit-identical **{_f(d['all_identical'])}**, "
          f"max_abs_diff {[x['max_abs_diff'] for x in d['rows']]}")
    a("\n## 3. Unit / video score parity vs sealed Ubuntu R19-T2 run 1\n")
    a("| Candidate | Ubuntu device | Role | Ubuntu video | Mac video | video |diff| | "
      "max unit |diff| | tolerance | classification |")
    a("|---|---|---|---|---|---|---|---|---|")
    for cid, p in sp["candidates"].items():
        for x in p["reference_parity"]["rows"]:
            a(f"| `{cid}` | {p['ubuntu_reference_device']} | {x['role']} | "
              f"{_f(x['ubuntu_video_score'], 10)} | {_f(x['mac_video_score'], 10)} | "
              f"{_e(x['video_abs_diff'])} | {_e(x['max_unit_abs_diff'])} | {x['tolerance_abs']:g} | "
              f"**{x['classification']}**{' — ' + '; '.join(x['mismatches']) if x['mismatches'] else ''} |")
    a("\n## 4. Memory and runtime\n")
    a(f"> {sp['extrapolation_notice']}\n")
    a("| Candidate | peak RSS MB | limit MB | cgroup peak MB | mean s/clip | model load s | "
      "projected 155-clip h | limit h |")
    a("|---|---|---|---|---|---|---|---|")
    for cid, p in sp["candidates"].items():
        b = p["runtime_projection"]
        cg = max((m["cgroup_memory_peak_mb"] or 0) for m in p["memory"] if m) if any(
            p["memory"]) else None
        a(f"| `{cid}` | {_f(p['peak_rss_mb'], 1)} | {p['peak_rss_limit_mb']:.0f} | {_f(cg, 1)} | "
          f"{_f(b.get('mean_runtime_s_per_clip'), 2)} | {b.get('model_load_s')} | "
          f"**{_f(b['projected_dev_155_hours'], 2)}** | {p['dev_runtime_limit_hours']} |")
    b = sp["candidates"].get(CORVI, {}).get("runtime_projection", {})
    if "s_per_megapixel_frame" in b:
        a(f"\nCORVI basis: Mac {b['s_per_megapixel_frame']} s/MP-frame × sealed DEV "
          f"{b['dev_megapixel_frames']} ± {b['dev_megapixel_frames_rounding_bound']} MP-frames "
          "+ one model load.")
    a(f"\nEstimated total with D3's recorded estimate ({o['d3_recorded_projected_dev_155_hours']} "
      f"h): **{_f(sp['estimated_total_dev_155_hours_with_d3_recorded'], 2)} h** (limit "
      f"{sp['total_dev_runtime_limit_hours']} h). Informational only: D3 remains a FAIL.\n")
    a("## 5. Per-candidate gates\n")
    a("Presented tri-state from the sealed evidence (PASS / FAIL / NOT_EVALUABLE); a gate whose "
      "measurement is unavailable is NOT_EVALUABLE, never a vacuous PASS. The sealed booleans are "
      "unchanged and remain in the JSON.\n")
    L.extend(gate_table_lines(sp["candidates"]))
    a("\n## 6. D3 read-only diagnostics (no D3 inference)\n")
    d = sp["d3_frame_diagnostics"]
    a(f"Frame-hash container status: `{d.get('status')}`; encoder constructed: "
      f"{d.get('model_constructed')}.  ")
    if d.get("ffmpeg_version"):
        a("Mac decode stack: " + "; ".join(f"`{v}`" for v in d["ffmpeg_version"]) + ".  ")
    if d.get("torch_tf32_defaults"):
        a("torch TF32 defaults in torch " + d["torch_tf32_defaults"]["torch"] + ": " + ", ".join(
            f"`{k}` = `{v}`" for k, v in d["torch_tf32_defaults"].items() if k != "torch") + ".\n")
    if d.get("clips"):
        a("| Role | frames decoded / used | repeat decode identical | PNG listing sha256 | "
          "preprocessed input | input sha256 |")
        a("|---|---|---|---|---|---|")
        for c in d["clips"]:
            x = c["decode"]
            a(f"| {c['role']} | {x['frames_decoded_in_window']} / {x['frames_used']} | "
              f"**{_f(c['repeat_decode_identical'])}** | `{x['png_listing_sha256']}` | "
              f"{x['input_tensor_shape']} {x['input_tensor_dtype']} | `{x['input_tensor_sha256']}` |")
        a("\nPer-frame PNG SHA-256 values are in the sealed JSON. The Ubuntu reference recorded "
          "no frame hashes, so these are a Mac-side record, not a cross-platform comparison.\n")
    e = sp["d3_environment_contract"]
    u = e["ubuntu_reference"]
    a("Environment contract:\n")
    a("| Item | Ubuntu R19-T2 reference | Mac |")
    a("|---|---|---|")
    a(f"| D3 device | `{u['device']}` (torch {u['torch']}, CUDA {u['torch_cuda']}) | "
      f"`{e['mac']['device']}` (torch {e['mac']['torch']}) |")
    a(f"| Base platform | {u['base_image']['platform']}, Python {u['base_image']['python']} "
      f"(base `{u['base_image']['image_id'][:19]}`, matches sealed: "
      f"{u['base_image_id_matches_sealed']}) | {e['mac']['platform']}, Python {e['mac']['python']} |")
    a(f"| ffmpeg | {u['base_image']['ffmpeg']} | `{e['mac']['ffmpeg']}` |")
    a(f"| TF32 pinned by sealed R19-T2 contract | {e['tf32_pinned_by_sealed_r19_t2_contract']} | "
      "n/a (CPU, fp32) |")
    a(f"| TF32 set anywhere in R19-T2 source | {e['tf32_set_anywhere_in_r19_t2_source']} | — |")
    a(f"| Decoded frame hashes recorded | {e['decoded_frame_hashes_in_r19_t2_reference']} | "
      "yes (this run) |")
    xp = e["xclip_vision_patch_embedding"]
    a(f"\nX-CLIP vision patch embedding: {xp['layer']}, patch_size {xp['patch_size']}, hidden "
      f"{xp['hidden_size']}.\n")
    a("## 7. Scope and files\n")
    a("- Only the 3 sealed DEV smoke clips were opened; VAL, LOCKED_TEST and other DEV clips were "
      "not accessed. No production, ruleset, threshold or tolerance change.")
    a("- Nothing staged or committed.\n")
    a("```text")
    a(git["status"])
    a("```")
    return "\n".join(L) + "\n"


# --- Ubuntu frame-hash diagnostic (Architect ruling: bounded, read-only, identity-gated) -------

UBUNTU_DIAG = t2.BASELINES / "r19_t2_mac_ubuntu_frame_hash_diagnostic.json"
UBUNTU_DIAG_REPORT = REPO / "docs/ai/r19_t2_mac_ubuntu_frame_hash_diagnostic_report.md"
SCHEMA_UBUNTU_DIAG = "r19-t2-mac-ubuntu-frame-hash-diagnostic-1"
SEALED_SUPPLEMENTAL_SHA256 = "7480be2df41cd3696c41c4ad8391431f78c5c6a339258ada4e2a4956990aac3e"
DIAG_AUTHORITY = ("Architect ruling R19-T2-MAC: NO-GO for R19-T3 on Mac CPU; one bounded "
                  "read-only Ubuntu frame-hash diagnostic, only on a verified historical "
                  "decoding environment; NOT_EVALUABLE gate presentation")


def ubuntu_frame_hash_diagnostic(evidence, r19_manifest_path=t2.MANIFEST, supp_path=SUPPLEMENTAL,
                                 mac_manifest_path=MAC_MANIFEST, parity_path=PARITY,
                                 out_path=UBUNTU_DIAG):
    """Seal the diagnostic outcome. Without a verified historical image it is NOT_EVALUABLE."""
    protected = {Path(p).resolve() for p in (MAC_MANIFEST, PARITY, REPORT, SUPPLEMENTAL,
                                             SUPP_REPORT)}
    if Path(out_path).resolve() in protected:
        raise Refusal("the diagnostic may never write an earlier sealed artifact or report")
    r19 = json.loads(Path(r19_manifest_path).read_text())
    if t2.verify_manifest_seal(r19) != R19_T2_MANIFEST_SHA256:
        raise Refusal("R19-T2 manifest is not the sealed reference")
    _, par, original = verify_original_pilot(mac_manifest_path, parity_path)
    sp = json.loads(Path(supp_path).read_text())
    if (not seal_ok(sp, "supplemental_sha256") or
            sp["supplemental_sha256"] != SEALED_SUPPLEMENTAL_SHA256):
        raise Refusal("the sealed supplemental results do not verify")
    required = {"image_id": r19["container_image"]["image_id"],
                "base_image_id": r19["container_image"]["base_image_id"],
                "platform": "linux/amd64"}
    observed = (evidence.get("identity_check") or {}).get("image_id_observed")
    if observed == required["image_id"]:
        raise Refusal("historical image identity verified: run the approved decode-only "
                      "protocol instead of recording NOT_EVALUABLE")
    mac_hashes = {c["role"]: {"png_listing_sha256": c["decode"]["png_listing_sha256"],
                              "input_tensor_sha256": c["decode"]["input_tensor_sha256"]}
                  for c in (sp["d3_frame_diagnostics"].get("clips") or [])}

    def present(cands, pilot):
        out = {"per_candidate": {cid: {g: {"status": s, "basis": w} for g, (s, w) in
                                       gate_status(p).items()} if p.get("executed") else
                                 "NOT_EVALUABLE (not executed)" for cid, p in cands.items()}}
        if pilot:
            out["pilot_level"] = {g: {"status": s, "basis": w} for g, (s, w) in
                                  pilot_gate_status(cands).items()}
        return out
    payload = {
        "schema_version": SCHEMA_UBUNTU_DIAG, "task_id": "R19-T2-MAC-UBUNTU-FRAME-HASH",
        "authority": DIAG_AUTHORITY, "status": NOT_EVALUABLE,
        "reason": "the exact historical Ubuntu decoding environment could not be located or its "
                  "identity verified; no decode was run and no comparison is possible",
        "required_identity": required, "evidence": evidence,
        "mac_side_hashes_sealed_in_supplemental": mac_hashes,
        "comparison": None, "decode_executions": 0, "detector_inference_executions": 0,
        "clips_accessed": 0, "r19_t3_decision": "NO-GO on the current Mac CPU setup (Architect)",
        "sealed_references": {"r19_t2_manifest_sha256": R19_T2_MANIFEST_SHA256,
                              "mac_manifest_sha256": original["mac_manifest_sha256"],
                              "mac_parity_sha256": original["mac_parity_sha256"],
                              "supplemental_sha256": SEALED_SUPPLEMENTAL_SHA256},
        "corrected_gate_presentation": {
            "rule": "unavailable measurement = NOT_EVALUABLE, never a vacuous PASS; a container "
                    "killed (exit 137) under the sealed memory cap = G_MAC_5 FAIL; sealed "
                    "booleans are unchanged",
            "original_pilot": present(par["candidates"], pilot=True),
            "supplemental": present(sp["candidates"], pilot=False)},
        "locked_test_loaded": False, "val_loaded": False,
    }
    t2.assert_no_discrimination_metrics(payload)
    payload["diagnostic_sha256"] = t2.canonical_sha256(payload, key="diagnostic_sha256")
    Path(out_path).write_text(t1.dumps(payload))
    return payload


def render_ubuntu_diag_report(dg, git):
    L = []
    a = L.append
    a("# R19-T2-MAC — Ubuntu Frame-Hash Diagnostic and Gate-Presentation Correction\n")
    a(f"Authority: {DIAG_AUTHORITY}.  ")
    a(f"Diagnostic record `diagnostic_sha256`: `{dg['diagnostic_sha256']}`.  ")
    a(f"Diagnostic status: **{dg['status']}**. R19-T3: **{dg['r19_t3_decision']}**.  ")
    a("Status: **STOPPED for Architect FINAL PASS.** Nothing staged or committed.\n")
    a("## 1. Frame-hash diagnostic\n")
    a(f"{dg['reason']}. Decode executions: {dg['decode_executions']}; detector inference: "
      f"{dg['detector_inference_executions']}; clips accessed: {dg['clips_accessed']}.\n")
    r = dg["required_identity"]
    a(f"Required identity: image `{r['image_id']}` (`deepguard-r19-eval:local`), base "
      f"`{r['base_image_id']}`, {r['platform']}.\n")
    a("| Step | Searched | Result |")
    a("|---|---|---|")
    for s in dg["evidence"]["steps"]:
        a(f"| {s['step']} | {s['searched']} | {s['result']} |")
    a("\nMac-side hashes that a future verified Ubuntu decode would be compared against "
      "(sealed in the supplemental results):\n")
    a("| Role | PNG listing sha256 | preprocessed input sha256 |")
    a("|---|---|---|")
    for role, h in dg["mac_side_hashes_sealed_in_supplemental"].items():
        a(f"| {role} | `{h['png_listing_sha256']}` | `{h['input_tensor_sha256']}` |")
    a("\n## 2. Corrected gate presentation\n")
    c = dg["corrected_gate_presentation"]
    a(f"Rule: {c['rule']}. The earlier reports are not rewritten: the original STOP report is "
      "preserved as ruled, and the supplemental report's gate table is re-rendered with this "
      "rule (its sealed JSON is unchanged).\n")
    a("### Original pilot (`mac_parity_sha256` "
      f"`{dg['sealed_references']['mac_parity_sha256']}`), pilot level\n")
    a("| Gate | Presented | Basis |")
    a("|---|---|---|")
    for g, v in c["original_pilot"]["pilot_level"].items():
        a(f"| {g} | **{v['status']}** | {v['basis']} |")
    for title, key in (("Original pilot, per candidate", "original_pilot"),
                       ("Supplemental (`supplemental_sha256` "
                        f"`{dg['sealed_references']['supplemental_sha256']}`), per candidate",
                        "supplemental")):
        a(f"\n### {title}\n")
        a("| Candidate | " + " | ".join(GATES) + " |")
        a("|---|" + "---|" * len(GATES))
        for cid, v in c[key]["per_candidate"].items():
            if isinstance(v, str):
                a(f"| `{cid}` | " + " | ".join([v] * len(GATES)) + " |")
            else:
                a(f"| `{cid}` | " + " | ".join(f"**{v[g]['status']}**" for g in GATES) + " |")
    a("\n## 3. Preserved findings (unchanged)\n")
    a("- D3: CROSS_PLATFORM_MISMATCH on 3/3 clips (|Δvideo| 1.05e-2 to 2.90e-2 > 1e-4).")
    a("- CLIPDET: CROSS_PLATFORM_MISMATCH on 3/3 clips (|Δvideo| up to 0.33 > 1e-4); peak RSS "
      "4,119 MB > 4,000 MB.")
    a("- CORVI: both containers killed (exit 137) under the sealed 6 GB cap; the cap is unchanged "
      "and no resource increase or fallback was applied.")
    a("\n## 4. Files\n")
    a("```text")
    a(git["status"])
    a("```")
    return "\n".join(L) + "\n"


def ubuntu_diag_report(path=UBUNTU_DIAG, out=UBUNTU_DIAG_REPORT):
    dg = json.loads(Path(path).read_text())
    if not seal_ok(dg, "diagnostic_sha256"):
        raise Refusal("diagnostic_sha256 does not match the diagnostic record")
    Path(out).write_text(render_ubuntu_diag_report(dg, git_state()))
    return out


def supplemental_report(path=SUPPLEMENTAL, out=SUPP_REPORT):
    sp = json.loads(Path(path).read_text())
    if not seal_ok(sp, "supplemental_sha256"):
        raise Refusal("supplemental_sha256 does not match the supplemental results")
    Path(out).write_text(render_supplemental_report(sp, git_state()))
    return out


# --- report -------------------------------------------------------------------------------------

def _f(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _e(v):
    return "—" if v is None else f"{v:.3e}"


def git_state(run=_run):
    return {"head": run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip(),
            "branch": run(["git", "-C", str(REPO), "branch", "--show-current"]).stdout.strip(),
            "status": run(["git", "-C", str(REPO), "status", "--short"]).stdout.rstrip(),
            "untracked_new": run(["git", "-C", str(REPO), "status", "--short", "--",
                                  "scripts/eval"]).stdout.rstrip()}


def render_report(mac, par, git, pytest_log=None):
    L = []
    a = L.append
    img = mac["container_image"]
    a("# R19-T2-MAC — Apple Silicon CPU Compatibility & Reference Parity Pilot\n")
    a(f"Authority: {AUTHORITY}.  ")
    a(f"Mac CPU manifest `mac_manifest_sha256`: `{mac['mac_manifest_sha256']}`.  ")
    a(f"Parity results `mac_parity_sha256`: `{par['mac_parity_sha256']}`.  ")
    a(f"Outcome: **{par['outcome']}**.  ")
    a("Status: **STOPPED BEFORE COMMIT, awaiting Architect FINAL PASS.**\n")
    a("> CPU compatibility and reproducibility only. No AUROC, AUPRC, ROC, TPR/FPR, separation or "
      "ordering of candidates was computed. Scores are integration telemetry on 3 DEV clips.\n")
    a("## 1. Git preflight and source commit\n")
    a(f"- Branch `{git['branch']}`, HEAD `{git['head']}` (R19-T2 closure commit `f6a3fe6`).")
    a("- Pre-existing modification preserved untouched: `docs/planning/ROADMAP_V2.md`.")
    r = par["references"]
    a(f"- R19-T1 shortlist `{r['shortlist_sha256']}`; R18 freeze file `{r['r18_t3_freeze_file_sha256']}`"
      f", internal `{r['r18_t3_manifest_sha256']}`; R19-T2 manifest `{r['r19_t2_manifest_sha256']}`; "
      f"R19-T2 smoke `{r['r19_t2_smoke_sha256']}`. All verified read-only. Ruleset "
      f"`{r['production_ruleset']}`.\n")
    a("## 2. Restored files and verified SHA-256\n")
    rs = mac["restore"]
    a(f"Source `{rs['archive']}` (backup-recorded sha256 `{rs['archive_recorded_sha256'][:16]}…`; "
      f"the 77.6 GB archive was not re-hashed, every restored file was). Streamed allowlist only; "
      f"counts {rs['counts']}.\n")
    a("| Root | Path | SHA-256 (= pin) | Bytes |")
    a("|---|---|---|---|")
    for f in rs["pinned_files"]:
        a(f"| {f['root']} | `{f['path']}` | `{f['sha256']}` | {f['size_bytes']:,} |")
    for t, v in rs["repo_trees"].items():
        a(f"| cache | `{t}` ({v['files']} files) | HEAD `{v['commit']}` verified | — |")
    a(f"\nNot extracted: {', '.join(rs['not_extracted'])}.\n")
    a("## 3. Docker environment fingerprint\n")
    lv = img["library_versions"]
    a(f"- Image `{img['tag']}` `{img['image_id']}` ({img['image_architecture']}), Dockerfile sha256 "
      f"`{img['dockerfile_sha256']}`.")
    a(f"- Base `{img['base_image_ref']}` (image id `{img['base_image_id']}`).")
    a(f"- Architecture `{img['architecture']}`, Python {img['python']}, CUDA build "
      f"`{img['torch_cuda']}`, cuda_available `{img['cuda_available']}`.")
    a(f"- `{img['ffmpeg']}` / `{img['ffprobe']}`.")
    a("- Libraries: " + ", ".join(f"{k} {v}" for k, v in lv.items()) + ".")
    d = mac["determinism"]
    a(f"- Threads: torch.set_num_threads({d['torch.set_num_threads']}), "
      f"set_num_interop_threads({d['torch.set_num_interop_threads']}), "
      + ", ".join(f"{k}={v}" for k, v in d["thread_env"].items()) +
      f"; seeds {d['seeds']}, PYTHONHASHSEED={d['PYTHONHASHSEED']}, "
      f"use_deterministic_algorithms {d['torch.use_deterministic_algorithms']}.")
    a(f"- Limits: `{' '.join(mac['execution']['resource_flags'])}`, read-only mounts, "
      f"HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, no `--gpus`.")
    iso = img["isolation_probe"]
    a(f"- Pre-inference isolation probe ({iso.get('criterion', 'R19-T2')}): interfaces "
      f"{iso['interfaces']}, control files {iso.get('sysfs_control_files', [])}, IPv4 routes "
      f"{iso.get('ipv4_routes')}, outbound IPv4 `{iso['outbound_connect']}`, IPv6 "
      f"`{iso.get('outbound_connect_v6')}`, cuda_available {iso['cuda_available']}.\n")
    a("## 4. All inference executions\n")
    a(f"Executions: **{par['inference_executions']}** (order: {'; '.join(par['execution_order'])}).\n")
    a("| Candidate | Run | Role | Status | units | video_score | runtime s | peak RSS MB after clip |")
    a("|---|---|---|---|---|---|---|---|")
    for cid in ADMITTED:
        p = par["candidates"][cid]
        if not p["executed"]:
            a(f"| `{cid}` | — | — | NOT EXECUTED ({p['not_executed_reason']}) | | | | |")
            continue
        for run_index, rows in p["runs"].items():
            for x in rows:
                m = x.get("memory_after_clip") or {}
                a(f"| `{cid}` | {run_index} | {x['role']} | {x['status']} {x['error_code'] or ''} | "
                  f"{len(x['unit_scores'])} | {_f(x['video_score'], 10)} | {_f(x['runtime_s'], 2)} | "
                  f"{_f(m.get('peak_rss_mb'), 1)} |")
    a("\n## 5. CPU repeatability (G_MAC_3)\n")
    for cid in ADMITTED:
        p = par["candidates"][cid]
        if p["executed"]:
            dd = p["determinism"]
            a(f"- `{cid}`: {dd['clips_compared']} clips, bit-identical **{_f(dd['all_identical'])}**,"
              f" max_abs_diff {[x['max_abs_diff'] for x in dd['rows']]}")
    a("\n## 6. Ubuntu (R19-T2 run 1) vs Mac CPU (run 1) (G_MAC_4)\n")
    a("| Candidate | Ubuntu device | Role | Ubuntu video | Mac video | video |diff| | max unit |diff| "
      "| tolerance | classification |")
    a("|---|---|---|---|---|---|---|---|---|")
    for cid in ADMITTED:
        p = par["candidates"][cid]
        if not p["executed"]:
            continue
        for x in p["reference_parity"]["rows"]:
            a(f"| `{cid}` | {p['ubuntu_reference_device']} | {x['role']} | "
              f"{_f(x['ubuntu_video_score'], 10)} | {_f(x['mac_video_score'], 10)} | "
              f"{_e(x['video_abs_diff'])} | {_e(x['max_unit_abs_diff'])} | {x['tolerance_abs']:g} | "
              f"**{x['classification']}**{' — ' + '; '.join(x['mismatches']) if x['mismatches'] else ''} |")
    a("\nFrame indices, timestamps, decoded-frame counts, window spans and model input sizes are "
      "compared exactly; every unit's raw and AI-positive score and the video score against the "
      "tolerance. Clip order by video score: " + ", ".join(
          f"`{cid}` {'same' if par['candidates'][cid]['reference_parity']['video_score_order_matches_reference'] else 'DIFFERENT'}"
          for cid in ADMITTED if par["candidates"][cid]["executed"]) + ".\n")
    a("## 7. Peak RSS\n")
    a("| Candidate | peak RSS MB (gate) | limit MB | cgroup memory.peak MB (incl. page cache) |")
    a("|---|---|---|---|")
    for cid in ADMITTED:
        p = par["candidates"][cid]
        if p["executed"]:
            cg = max((m["cgroup_memory_peak_mb"] or 0) for m in p["memory"] if m) if any(
                p["memory"]) else None
            a(f"| `{cid}` | {_f(p['peak_rss_mb'], 1)} | {p['peak_rss_limit_mb']:.0f} | "
              f"{_f(cg, 1)} |")
    a("\n## 8. DEV runtime projections (155 clips)\n")
    a(f"> {par['extrapolation_notice']}\n")
    a("| Candidate | basis | mean s/clip | model load s | projected h | limit h |")
    a("|---|---|---|---|---|---|")
    for cid in ADMITTED:
        p = par["candidates"][cid]
        if p["executed"]:
            b = p["runtime_projection"]
            extra = (f" (Mac {b['s_per_megapixel_frame']} s/MP-frame × {b['dev_megapixel_frames']} "
                     f"± {b['dev_megapixel_frames_rounding_bound']} DEV MP-frames)"
                     if "s_per_megapixel_frame" in b else "")
            a(f"| `{cid}` | {b['basis']}{extra} | {_f(b.get('mean_runtime_s_per_clip'), 2)} | "
              f"{b.get('model_load_s')} | **{_f(b['projected_dev_155_hours'], 2)}** | "
              f"{p['dev_runtime_limit_hours']} |")
    a(f"\nTotal projected sequential DEV runtime: **{_f(par['total_projected_dev_155_hours'], 2)} h**"
      f" (limit {par['total_dev_runtime_limit_hours']} h).\n")
    a("## 9. G_MAC gates\n")
    a("Pilot level, tri-state from the sealed evidence (unavailable measurement = "
      "NOT_EVALUABLE; the sealed booleans stay in the JSON):\n")
    a("| Gate | Result |")
    a("|---|---|")
    for g, (st, why) in pilot_gate_status(par["candidates"]).items():
        a(f"| {g} | **{st}** ({why}) |")
    a(f"| G_MAC_6_fail_closed_guards | {par['G_MAC_6_fail_closed_guards']} |")
    a("\nPer candidate:\n")
    L.extend(gate_table_lines(par["candidates"]))
    a("\n## 10. Seals\n")
    a(f"- `scripts/eval/specs/r19_t2_mac_cpu_manifest.json` `mac_manifest_sha256` "
      f"`{mac['mac_manifest_sha256']}` (sealed before any clip was scored).")
    a(f"- `scripts/eval/baselines/r19_t2_mac_smoke_parity.json` `mac_parity_sha256` "
      f"`{par['mac_parity_sha256']}`.\n")
    a("## 11. Regression tests\n")
    if pytest_log and Path(pytest_log).is_file():
        a("```text")
        a(Path(pytest_log).read_text().strip())
        a("```\n")
    else:
        a("(not attached)\n")
    a("## 12. File changes and remaining limitations\n")
    a("New, uncommitted: `scripts/eval/r19_t2_mac_pilot.py`, "
      "`scripts/eval/tests/test_r19_t2_mac_pilot.py`, `scripts/eval/specs/r19_t2_mac_cpu_manifest.json`, "
      "`scripts/eval/baselines/r19_t2_mac_smoke_parity.json`, this report (docs/ai, untracked); "
      "`docs/ai/handoff.md` updated. Nothing staged or committed.\n")
    a("```text")
    a(git["status"])
    a("```\n")
    for note in REPORT_NOTES:
        a(f"- {note}")
    return "\n".join(L) + "\n"


REPORT_NOTES = [
    "**Network isolation criterion (Architect ruling, Option A).** The first attempt stopped at "
    "G_MAC_2 before sealing: Docker Desktop's LinuxKit kernel shows DOWN fallback tunnel devices "
    "and the `bonding_masters` file under `/sys/class/net` even with `--network none`, so "
    "R19-T2's exact `== ['lo']` check fails. The approved Mac-only check "
    "(`check_mac_network_isolation`, sealed as `network_isolation_criterion`) accepts only `lo` "
    "plus the allowlisted DOWN, address-less tunnel devices, requires no non-lo IPv4/IPv6 route "
    "and failed IPv4 and IPv6 outbound connects, and fails closed on anything else. "
    "`r19_t2_integrate.check_network_isolation` is unchanged; `--network none` stays mandatory.",
    "**Pilot-level gates require all three candidates.** A pilot-level gate is PASS only when "
    "all three candidates executed and passed it. After a STOP, a gate the executed candidate "
    "passed still reads FAIL at pilot level because coverage is incomplete; the per-candidate "
    "gates (section 9) show what each executed candidate actually passed.",
    "**Two R19-T2 tests fail on the host only.** Homebrew ffmpeg 9.0.2 rejects the frozen "
    "`-vsync passthrough`; the full eval suite was rerun inside the pinned ffmpeg 7.1.5 image "
    "(section 11). No R19-T2 code was changed.",
    "**Ubuntu reference devices differ.** R19-T2 scored D3 and clipdet on CUDA (`cuda:0`) and "
    "Corvi2023 on x86 CPU. The D3 / clipdet comparison is therefore CUDA vs arm64 CPU, and the "
    "Corvi comparison is x86 CPU vs arm64 CPU.",
    "**Pillow pinned to 12.3.0**, the version recorded in the sealed R19-T2 image. The plan's list "
    "omits Pillow, but torchvision's bicubic resize of a PIL image (clipdet) runs in Pillow.",
    "**torch / torchvision are the `+cpu` builds** of the pinned 2.13.0 / 0.28.0 from the PyTorch "
    "CPU index (the Ubuntu image used the identical-version `+cu126` builds). PyYAML is unpinned "
    "in the plan; its resolved version and the full `pip freeze` are sealed in the Mac manifest.",
    "**ffmpeg comes from the Debian package of the digest-pinned base**, as in the Ubuntu worker "
    "image. The Ubuntu image's ffmpeg version was not recorded in the R19-T2 manifest, so it cannot "
    "be compared directly; frame indices and timestamps are compared instead.",
    "**Peak RSS gate** uses the larger of the worker process's and its ffmpeg/ffprobe children's "
    "`ru_maxrss` per container. The container's cgroup `memory.peak` (which counts page cache from "
    "reading weight files) is reported alongside, not gated.",
    "**Corvi 155-clip constant** is back-derived from the sealed R19-T2 projection (rounded to "
    "0.01 h and 0.001 s/MP-frame); the rounding bound is reported. No unextracted DEV clip is opened.",
    "**Restore is a pilot subcommand** (`restore`) so the selective-extraction constraints are "
    "under test; the plan's CLI list does not name it.",
    "**Stop rule.** If a candidate fails G_MAC_3, G_MAC_4 or its G_MAC_5 limit, the later "
    "candidates are not executed (task packet: STOP immediately).",
]


def report(mac_manifest_path=MAC_MANIFEST, parity_path=PARITY, out=REPORT, pytest_log=None):
    mac = json.loads(Path(mac_manifest_path).read_text())
    verify_mac_manifest_seal(mac)
    par = json.loads(Path(parity_path).read_text())
    if par.get("mac_manifest_sha256") != mac["mac_manifest_sha256"]:
        raise Refusal("parity results were produced under a different Mac manifest")
    if not seal_ok(par, "mac_parity_sha256"):
        raise Refusal("mac_parity_sha256 does not match the parity results")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(render_report(mac, par, git_state(), pytest_log))
    return out


# --- CLI ----------------------------------------------------------------------------------------

def cmd_verify(args):
    rec = verify_references()
    print(json.dumps(rec, indent=1))
    return rec


def cmd_restore(args):
    rec = restore(Path(args.archive))
    for f in rec["pinned_files"]:
        print(f"  {f['root']}/{f['path']}: {f['sha256']} verified")
    for t, v in rec["repo_trees"].items():
        print(f"  cache/{t}: {v['files']} files @ {v['commit']} verified")
    print(f"restore {rec['counts']}")
    return rec


def cmd_prepare(args):
    references = verify_references()
    restored = restore(Path(args.archive))
    r19 = json.loads(t2.MANIFEST.read_text())
    for cid in ADMITTED:  # sealed upstream hashes, commits and weights, host side
        try:
            t2.verify_candidate_in_container(cid, r19, CACHE)
        except t2.NotRunnable as e:
            raise Refusal(f"{cid}: {e}") from None
    try:
        image = prepare_mac_env()
    except t2.NotRunnable as e:
        raise Refusal(f"STOP {e.code}: {e.detail}") from None
    manifest = build_mac_manifest(references, restored, image, r19)
    state = write_mac_manifest(manifest)
    print(f"Mac manifest {state}: {MAC_MANIFEST.relative_to(REPO)} {manifest['mac_manifest_sha256']}")
    return manifest


def cmd_smoke(args):
    par = smoke_parity()
    for cid, p in par["candidates"].items():
        if p["executed"]:
            print(f"{cid}: {p['census_all_executions']} gates={p['gates']}")
        else:
            print(f"{cid}: not executed ({p['not_executed_reason']})")
    print(f"total projected DEV h {par['total_projected_dev_155_hours']} gates {par['gates']}")
    print(f"{par['outcome']}; sealed {PARITY.relative_to(REPO)} {par['mac_parity_sha256']}")
    return par


def cmd_report(args):
    out = report(pytest_log=args.pytest_log)
    print(f"wrote {Path(out).relative_to(REPO)}")


def cmd_all(args):
    cmd_verify(args)
    cmd_prepare(args)
    cmd_smoke(args)
    cmd_report(args)


def cmd_worker(args):
    res = worker(args.candidate, args.run, json.loads(args.clips))
    print(RESULT_MARK + json.dumps(res, sort_keys=True), flush=True)


def cmd_supplemental(args):
    sp = supplemental()
    for cid, p in sp["candidates"].items():
        print(f"{cid}: {p['census_all_executions']} gates={p['gates']}")
    print(f"D3 frame diagnostics: {sp['d3_frame_diagnostics'].get('status')}")
    print(f"sealed {SUPPLEMENTAL.relative_to(REPO)} {sp['supplemental_sha256']}")


def cmd_supplemental_report(args):
    print(f"wrote {Path(supplemental_report()).relative_to(REPO)}")


def cmd_ubuntu_diag(args):
    dg = ubuntu_frame_hash_diagnostic(json.loads(Path(args.evidence).read_text()))
    print(f"{dg['status']}; sealed {UBUNTU_DIAG.relative_to(REPO)} {dg['diagnostic_sha256']}")
    print(f"wrote {Path(ubuntu_diag_report()).relative_to(REPO)}")


def cmd_publish_redacted(args):
    for name, r in publish_redacted(args.private_dir).items():
        print(f"{name}: original file {r['original_file_sha256'][:16]}… seal "
              f"{r['original_seal'][:16]}… -> publication {r['publication_sha256']} "
              f"{r['replacements']}")


def cmd_d3_frames(args):
    res = d3_frames_worker(json.loads(args.clips))
    print(D3_FRAMES_MARK + json.dumps(res, sort_keys=True), flush=True)


def build_parser():
    p = argparse.ArgumentParser(prog="r19_t2_mac_pilot", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("verify-pins", cmd_verify), ("restore", cmd_restore),
                     ("prepare-mac-env", cmd_prepare), ("smoke-parity", cmd_smoke),
                     ("report", cmd_report), ("all", cmd_all),
                     ("supplemental", cmd_supplemental),
                     ("supplemental-report", cmd_supplemental_report)):
        s = sub.add_parser(name)
        s.add_argument("--archive", default=str(BACKUP_TAR))
        s.add_argument("--pytest-log", default=None)
        s.set_defaults(fn=fn)
    w = sub.add_parser("_worker")  # in-container entry point only
    w.add_argument("--candidate", required=True)
    w.add_argument("--run", type=int, required=True)
    w.add_argument("--clips", required=True)
    w.set_defaults(fn=cmd_worker)
    pr = sub.add_parser("publish-redacted")  # public copies from the private sealed originals
    pr.add_argument("--private-dir", required=True)
    pr.set_defaults(fn=cmd_publish_redacted)
    u = sub.add_parser("ubuntu-frame-diagnostic")
    u.add_argument("--evidence", required=True)
    u.set_defaults(fn=cmd_ubuntu_diag)
    f = sub.add_parser("_d3_frames")  # in-container, model-free D3 frame-hash diagnostic
    f.add_argument("--clips", required=True)
    f.set_defaults(fn=cmd_d3_frames)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except (t2.Refusal, t2.PartitionViolationError, t1.IntegrityError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

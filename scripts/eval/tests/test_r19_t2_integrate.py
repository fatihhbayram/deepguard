"""R19-T2 integration: admitted-only, DEV-only, fail-closed pins (NOT_RUNNABLE), four-state status, T3 gate, --network none isolation, frozen frame protocols, D3 window + negation, clipdet local backbone, Corvi native resolution, determinism, no discrimination metrics."""

import copy
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from eval import r19_t2_integrate as ti

FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")


def make_clip(path, seconds, fps=24, size="320x240"):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc=size={size}:rate={fps}:duration={seconds}", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-y", str(path)], check=True)
    return path


def lo_only(tmp_path, extra=()):
    d = tmp_path / "net"
    for name in ("lo", *extra):
        (d / name).mkdir(parents=True)
    return d


OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


# --- admitted candidates only ------------------------------------------------------------------

@pytest.mark.parametrize("cid", ["REF_NVIDIA_SVD", "CAND_WAVEREP_DINOV2_G4", "CAND_UNKNOWN", ""])
def test_non_admitted_candidates_are_refused(cid):
    with pytest.raises(ti.Refusal, match="S3"):
        ti.require_admitted(cid)


def test_docker_command_and_worker_refuse_non_admitted():
    with pytest.raises(ti.Refusal):
        ti.docker_command("REF_NVIDIA_SVD", 1, "[]", "x")
    with pytest.raises(ti.Refusal):
        ti.worker("CAND_WAVEREP_DINOV2_G4", 1, [])


def test_exactly_three_admitted_with_families():
    assert ti.ADMITTED == (ti.D3, ti.CLIPDET, ti.CORVI)
    assert ti.FAMILY == {ti.D3: "TEMPORAL_CONSISTENCY_MOTION",
                         ti.CLIPDET: "VIT_DINO_REPRESENTATION",
                         ti.CORVI: "SPATIAL_FREQUENCY_DIFFUSION"}
    assert ti.DEVICE[ti.CORVI] == "cpu"


# --- partition guard ---------------------------------------------------------------------------

@pytest.mark.parametrize("split", ["VAL", "LOCKED_TEST", "dev", "ALL"])
def test_partition_guard_refuses_before_opening(split, tmp_path):
    with pytest.raises(ti.PartitionViolationError):
        ti.load_partition(split, freeze_path=tmp_path / "does-not-exist.json")


def test_dev_partition_and_deterministic_smoke_selection():
    dev = ti.load_partition("DEV")
    assert len(dev) == 155 and {r["split"] for r in dev} == {"DEV"}
    a = ti.select_smoke_clips(dev)
    b = ti.select_smoke_clips(list(reversed(dev)))
    assert a == b and [c["role"] for c in a] == [r for r, _ in ti.SMOKE_ROLES]
    ai_face = sorted(r["sha256"] for r in dev if r["ground_truth"] == "VERIFIED_AI"
                     and r["face_present"] is True)[0]
    real = sorted(r["sha256"] for r in dev if r["ground_truth"] == "VERIFIED_REAL")[0]
    assert a[0]["sha256"] == ai_face and a[2]["sha256"] == real
    assert a[1]["face_present"] is False and a[1]["ground_truth"] == "VERIFIED_AI"


# --- pins (R4, fail-closed NOT_RUNNABLE) -------------------------------------------------------

def shortlist():
    return json.loads(ti.SHORTLIST.read_text())


def test_shortlist_pins_equal_task_packet_pins():
    assert ti.pins_from_shortlist(shortlist()) == ti.EXPECTED_PINS
    assert shortlist()["shortlist_sha256"] == ti.SHORTLIST_SHA256


@pytest.mark.parametrize("mutate", [
    lambda s: s["t2_reproducibility_requirements"]["per_candidate"][ti.D3]["code"].update(
        commit="0" * 40),
    lambda s: s["t2_reproducibility_requirements"]["per_candidate"][ti.CLIPDET]["weights"][
        "backbone"].update(revision="main"),
    lambda s: s["t2_reproducibility_requirements"]["per_candidate"][ti.CORVI]["weights"].update(
        lfs_sha256="f" * 64),
    lambda s: s["t2_reproducibility_requirements"]["per_candidate"][ti.D3][
        "score_orientation"].update(ai_positive_score="dis_2nd_std"),
])
def test_tampered_shortlist_pins_stop(mutate):
    s = shortlist()
    mutate(s)
    with pytest.raises(ti.Refusal):
        ti.pins_from_shortlist(s)


def test_cached_weight_with_wrong_sha_is_not_runnable(tmp_path):
    kind, repo, rev, path, sha = ti.EXPECTED_PINS[ti.CORVI]["weights"][0]
    dest = tmp_path / ti.artifact_rel(kind, repo, rev, path)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"not the pinned checkpoint")
    with pytest.raises(ti.NotRunnable) as e:
        ti.ensure_artifact(kind, repo, rev, path, sha, root=tmp_path,
                           get=lambda *a, **k: pytest.fail("must not re-download"))
    assert e.value.code == ti.PIN_SHA256


def test_downloaded_weight_with_wrong_sha_is_discarded(tmp_path):
    kind, repo, rev, path, sha = ti.EXPECTED_PINS[ti.D3]["weights"][0]

    def get(url, dest, timeout=0):
        assert rev in url
        Path(dest).write_bytes(b"substituted weights")
    with pytest.raises(ti.NotRunnable) as e:
        ti.ensure_artifact(kind, repo, rev, path, sha, root=tmp_path, get=get)
    assert e.value.code == ti.PIN_SHA256
    assert not list(tmp_path.rglob("model.safetensors*"))


def test_unreachable_weight_is_missing_artifact(tmp_path):
    def get(url, dest, timeout=0):
        raise OSError("network down")
    with pytest.raises(ti.NotRunnable) as e:
        ti.ensure_artifact(*ti.EXPECTED_PINS[ti.CLIPDET]["weights"][1], root=tmp_path, get=get)
    assert e.value.code == ti.MISSING_ARTIFACT


def test_hf_revision_mismatch_is_not_runnable():
    with pytest.raises(ti.NotRunnable) as e:
        ti.verify_hf_revision(ti.LAION_REPO, ti.LAION_REV,
                              get=lambda url: json.dumps({"sha": "1" * 40}).encode())
    assert e.value.code == ti.PIN_REVISION
    assert ti.verify_hf_revision(ti.LAION_REPO, ti.LAION_REV,
                                 get=lambda url: json.dumps({"sha": ti.LAION_REV}).encode())


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_repo_at_wrong_commit_is_not_runnable(tmp_path):
    root = tmp_path / "cache"
    d = ti.repo_dir(ti.D3_REPO, root)
    d.mkdir(parents=True)
    git("init", "-q", cwd=d)
    git("remote", "add", "origin", ti.D3_REPO, cwd=d)
    (d / "f").write_text("x")
    git("add", "f", cwd=d)
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x", cwd=d)
    entry = ti.candidate_preparation(ti.D3, root=root)
    assert entry["pin_status"] == ti.NOT_RUNNABLE and entry["error_code"] == ti.PIN_COMMIT


def fake_cache(tmp_path, cid=ti.CORVI):
    """A minimal cache + manifest entry that verify_candidate_in_container accepts."""
    root = tmp_path / "cache"
    repo = ti.repo_dir(ti.EXPECTED_PINS[cid]["code"][0], root)
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text(ti.EXPECTED_PINS[cid]["code"][1] + "\n")
    (repo / "src.py").write_text("upstream")
    weights = []
    for kind, r, rev, path, sha in ti.EXPECTED_PINS[cid]["weights"]:
        p = root / ti.artifact_rel(kind, r, rev, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"w")
        weights.append({"kind": kind, "repo": r, "revision": rev, "file": path,
                        "cache_path": str(p.relative_to(root)), "sha256": sha})
    entry = {"candidate_id": cid, "pin_status": "VERIFIED",
             "code": {"repo": ti.EXPECTED_PINS[cid]["code"][0],
                      "commit": ti.EXPECTED_PINS[cid]["code"][1],
                      "cache_path": str(repo.relative_to(root))},
             "upstream_files_sha256": {"src.py": ti.sha256_file(repo / "src.py")},
             "weights": weights, "aux_files": []}
    return root, {"candidates": {cid: entry}}


def test_container_pin_check_rejects_tampered_weight_and_commit(tmp_path, monkeypatch):
    root, manifest = fake_cache(tmp_path)
    with pytest.raises(ti.NotRunnable) as e:  # b"w" is not the pinned checkpoint
        ti.verify_candidate_in_container(ti.CORVI, manifest, root)
    assert e.value.code == ti.PIN_SHA256
    monkeypatch.setattr(ti, "sha256_file", lambda p: ti.CORVI_SHA if p.name == "weights.pth"
                        else ti.hashlib.sha256(Path(p).read_bytes()).hexdigest())
    assert ti.verify_candidate_in_container(ti.CORVI, manifest, root)
    repo = root / manifest["candidates"][ti.CORVI]["code"]["cache_path"]
    (repo / ".git" / "HEAD").write_text("0" * 40)
    with pytest.raises(ti.NotRunnable) as e:
        ti.verify_candidate_in_container(ti.CORVI, manifest, root)
    assert e.value.code == ti.PIN_COMMIT


def test_worker_marks_every_clip_not_runnable_on_pin_mismatch(tmp_path, monkeypatch):
    root, manifest = fake_cache(tmp_path)
    monkeypatch.setattr(ti, "check_network_isolation", lambda: {"network_isolated": True})
    monkeypatch.setattr(ti, "verify_manifest_seal", lambda m: "x")
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(manifest))
    clips = [{"sha256": "a", "role": "R1", "canonical_path": "x.mp4"},
             {"sha256": "b", "role": "R2", "canonical_path": "y.mp4"}]
    out = ti.worker(ti.CORVI, 1, clips, cache_root=root, corpus_root=tmp_path,
                    manifest_path=mpath)
    assert out["candidate_status"]["status"] == ti.NOT_RUNNABLE
    assert [r["status"] for r in out["results"]] == [ti.NOT_RUNNABLE] * 2
    assert all(r["error_code"] == ti.PIN_SHA256 and r["video_score"] is None
               for r in out["results"])


def test_worker_refuses_to_score_when_network_not_isolated(tmp_path, monkeypatch):
    def leaky():
        raise ti.NotRunnable(ti.NETWORK_NOT_ISOLATED, "eth0 present")
    monkeypatch.setattr(ti, "check_network_isolation", leaky)
    out = ti.worker(ti.D3, 1, [{"sha256": "a", "role": "R", "canonical_path": "x"}],
                    cache_root=tmp_path, corpus_root=tmp_path, manifest_path=tmp_path / "none")
    assert out["results"][0]["status"] == ti.NOT_RUNNABLE
    assert out["results"][0]["error_code"] == ti.NETWORK_NOT_ISOLATED


# --- network isolation (Fix 2) ------------------------------------------------------------------

def test_isolation_accepts_loopback_only(tmp_path):
    rec = ti.check_network_isolation(lo_only(tmp_path), OFFLINE, probe=lambda: "ENETUNREACH")
    assert rec["network_isolated"] is True and rec["interfaces"] == ["lo"]


@pytest.mark.parametrize("extra,env,probe", [
    (("eth0",), OFFLINE, "ENETUNREACH"),
    ((), {"HF_HUB_OFFLINE": "1"}, "ENETUNREACH"),
    ((), {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"}, "ENETUNREACH"),
    ((), OFFLINE, "CONNECTED"),
    ((), OFFLINE, "TIMEOUT"),
])
def test_isolation_refuses_any_leak(tmp_path, extra, env, probe):
    with pytest.raises(ti.NotRunnable) as e:
        ti.check_network_isolation(lo_only(tmp_path, extra), env, probe=lambda: probe)
    assert e.value.code == ti.NETWORK_NOT_ISOLATED


def test_inference_command_is_network_none_read_only_offline():
    for cid in ti.ADMITTED:
        cmd = ti.docker_command(cid, 1, "[]", "n")
        assert cmd[:5] == ["docker", "run", "--rm", "--network", "none"]
        mounts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-v"]
        assert len(mounts) == 3 and all(m.endswith(":ro") for m in mounts)
        assert "HF_HUB_OFFLINE=1" in cmd and "TRANSFORMERS_OFFLINE=1" in cmd
        assert ("--gpus" in cmd) == (cid != ti.CORVI)


@pytest.mark.parametrize("cmd", [
    ["docker", "run", "--rm", "-v", "/a:/b:ro", "img"],
    ["docker", "run", "--rm", "--network", "none", "-v", "/a:/b", "img"],
    ["docker", "run", "--rm", "--network", "none", "--network=host", "-v", "/a:/b:ro", "img"],
    ["docker", "compose", "run", "--network", "none", "-v", "/a:/b:ro", "img"],
])
def test_non_isolated_inference_command_is_refused(cmd):
    with pytest.raises(ti.Refusal, match="S4"):
        ti.assert_isolated_command(cmd)


# --- frozen protocols (Fix 1) ------------------------------------------------------------------

def test_uniform_8_midpoint_timestamps():
    assert ti.uniform_timestamps(8.0) == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    ts = ti.uniform_timestamps(5.041667)
    assert len(ts) == 8 and ts == [round((k + 0.5) * 5.041667 / 8, 6) for k in range(8)]
    for bad in (0, -1.0, float("nan"), float("inf"), None):
        with pytest.raises(ti.ClipFailure):
            ti.uniform_timestamps(bad)


def test_frozen_protocol_values():
    p = ti.frozen_protocols()
    u, w = p["DETERMINISTIC_UNIFORM_8_PNG"], p["DETERMINISTIC_FIXED_WINDOW"]
    assert u["frames"] == 8 and "(k + 0.5) * D / 8" in u["timestamp_formula"]
    assert u["applies_to"] == [ti.CLIPDET, ti.CORVI] and "never JPEG" in u["frame_format"]
    assert (w["window_start_s"], w["window_duration_s"], w["fps"]) == (0.0, 3.0, 8)
    assert w["applies_to"] == [ti.D3] and "never JPEG" in w["frame_format"]
    assert p["score_orientation"][ti.D3]["ai_positive_score"] == "-dis_2nd_std"


def sealed_manifest():
    return ti.build_manifest({"v": 1}, [{"candidate_id": c, "pin_status": "VERIFIED"}
                                        for c in ti.ADMITTED], {"tag": ti.IMAGE}, [])


def test_manifest_seal_detects_tampering():
    m = sealed_manifest()
    assert ti.verify_manifest_seal(m) == m["manifest_sha256"]
    bad = copy.deepcopy(m)
    bad["frozen_protocols"]["DETERMINISTIC_UNIFORM_8_PNG"]["frames"] = 16
    with pytest.raises(ti.Refusal):
        ti.verify_manifest_seal(bad)
    resealed = dict(bad, manifest_sha256=ti.canonical_sha256(bad))
    with pytest.raises(ti.Refusal, match="frozen protocols"):  # resealed, but not the frozen one
        ti.verify_manifest_seal(resealed)


def test_manifest_cannot_change_after_smoke_results(tmp_path):
    m, smoke = tmp_path / "m.json", tmp_path / "s.json"
    first = sealed_manifest()
    assert ti.write_manifest(first, m, smoke) == "written"
    assert ti.write_manifest(first, m, smoke) == "unchanged"
    smoke.write_text("{}")
    other = ti.build_manifest({"v": 2}, [], {"tag": ti.IMAGE}, [])
    with pytest.raises(ti.Refusal, match="S6"):
        ti.write_manifest(other, m, smoke)


# --- decoding, four-state status (Fix 3) --------------------------------------------------------

class StubRunner:
    """Uses the real frame extraction; returns a fixed raw score per unit."""

    def __init__(self, cid, raw=1.25):
        self.cid, self.raw = cid, raw

    def score(self, path, workdir):
        if self.cid == ti.D3:
            _, n, used, _ = ti.extract_d3_window(path, workdir)
            return [{"index": 0, "frame_or_window_span": "w", "raw_score": self.raw,
                     "ai_positive_score": -self.raw}], {"frames_used": used}
        frames, _ = ti.extract_uniform_frames(path, workdir)
        return [{"index": k, "frame_or_window_span": "f", "raw_score": self.raw,
                 "ai_positive_score": self.raw} for _, _, k in frames], {}


@needs_ffmpeg
def test_short_valid_clip_on_d3_is_not_applicable_never_failed(tmp_path):
    clip = make_clip(tmp_path / "short.mp4", 0.5)  # 0.5 s -> 4 frames at 8 fps
    r = ti.score_clip(StubRunner(ti.D3), ti.D3, clip, "cpu", {})
    assert r["status"] == ti.NOT_APPLICABLE and r["error_code"] == ti.TOO_FEW_FRAMES
    assert r["video_score"] is None and r["unit_scores"] == []
    ok = ti.score_clip(StubRunner(ti.CLIPDET), ti.CLIPDET, clip, "cpu", {})
    assert ok["status"] == ti.SUCCESS  # same clip is eligible for the uniform protocol


@needs_ffmpeg
@pytest.mark.parametrize("cid", ti.ADMITTED)
def test_corrupt_stream_is_failed_decode_error(tmp_path, cid):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 8)
    r = ti.score_clip(StubRunner(cid), cid, bad, "cpu", {})
    assert r["status"] == ti.FAILED and r["error_code"] == ti.DECODE_ERROR


@needs_ffmpeg
def test_d3_fixed_window_png_and_frame_counts(tmp_path):
    long_clip = make_clip(tmp_path / "long.mp4", 5)
    d = tmp_path / "w"
    d.mkdir()
    _, n, used, _ = ti.extract_d3_window(long_clip, d)
    assert n == 24 and used == 16  # [0, 3) s at 8 fps, first 16
    pngs = sorted(d.glob("*.png"))
    assert all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in pngs)
    mid = make_clip(tmp_path / "mid.mp4", 1.5)
    d2 = tmp_path / "w2"
    d2.mkdir()
    assert ti.extract_d3_window(mid, d2)[1:3] == (12, 8)
    assert [ti.d3_frames_used(n) for n in (0, 7, 8, 15, 16, 99)] == [None, None, 8, 8, 16, 16]


@needs_ffmpeg
def test_uniform_8_png_native_resolution(tmp_path):
    from PIL import Image
    clip = make_clip(tmp_path / "c.mp4", 4, size="640x360")
    frames, probe = ti.extract_uniform_frames(clip, tmp_path)
    assert len(frames) == 8 and probe["mode"] == "UNIFORM_8"
    assert [ts for _, ts, _ in frames] == ti.uniform_timestamps(probe["duration_s"])
    for png, _, _ in frames:
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert Image.open(png).size == (640, 360)
    # 24 fps x 4 s: frame displayed at t_k = floor(t_k * 24)
    assert [fi for *_, fi in frames] == [int(t * 24) for t in ti.uniform_timestamps(4.0)]
    tiny = make_clip(tmp_path / "t.mp4", 0.25)  # 6 frames -> decode all, in order
    d = tmp_path / "t"
    d.mkdir()
    frames, probe = ti.extract_uniform_frames(tiny, d)
    assert probe["mode"] == "ALL_FRAMES_LT8" and [k for *_, k in frames] == list(range(6))
    edge = make_clip(tmp_path / "e.mp4", 0.5)  # 12 frames: t_7 = 0.469 s lies inside frame 11
    d = tmp_path / "e"
    d.mkdir()
    frames, probe = ti.extract_uniform_frames(edge, d)
    assert probe["mode"] == "UNIFORM_8" and frames[-1][2] == 11 and len(frames) == 8


def test_frame_displayed_at_timestamp():
    times = [0.0, 0.5, 1.0, 1.5]
    assert ti.frames_at(times, [0.0, 0.49, 0.5, 1.2, 9.0]) == [0, 0, 1, 2, 3]


def test_non_finite_score_is_failed():
    class Inf:
        def score(self, path, wd):
            return [{"index": 0, "frame_or_window_span": "f", "raw_score": math.inf,
                     "ai_positive_score": math.inf}], {}
    r = ti.score_clip(Inf(), ti.CLIPDET, Path("x"), "cpu", {})
    assert r["status"] == ti.FAILED and r["error_code"] == ti.NON_FINITE


def test_cuda_oom_is_failed_not_not_runnable():
    class OutOfMemoryError(RuntimeError):
        pass

    class Boom:
        def score(self, path, wd):
            raise OutOfMemoryError("CUDA out of memory")

    class FakeCuda:
        synchronize = reset_peak_memory_stats = staticmethod(lambda: None)
        max_memory_allocated = staticmethod(lambda: 0)

    class FakeTorch:
        cuda = FakeCuda
    r = ti.score_clip(Boom(), ti.D3, Path("x"), "cuda:0", {}, torch_mod=FakeTorch)
    assert r["status"] == ti.FAILED and r["error_code"] == ti.CUDA_OOM


def test_non_success_results_carry_no_scores():
    r = ti.score_result(ti.D3, ti.NOT_APPLICABLE, "cuda:0", error_code=ti.TOO_FEW_FRAMES,
                        units=[{"ai_positive_score": 1.0}])
    assert r["unit_scores"] == [] and r["video_score"] is None


# --- T3 advancement gate ------------------------------------------------------------------------

def res(*statuses):
    return [{"status": s} for s in statuses]


def test_t3_gate_requires_at_least_one_success():
    assert ti.eligible_for_t3(ti.census(res(ti.SUCCESS, ti.SUCCESS, ti.SUCCESS)))
    assert ti.eligible_for_t3(ti.census(res(ti.SUCCESS, ti.NOT_APPLICABLE, ti.NOT_APPLICABLE)))
    all_na = ti.census(res(ti.NOT_APPLICABLE, ti.NOT_APPLICABLE, ti.NOT_APPLICABLE))
    assert all_na["failed_count"] == 0 and all_na["not_runnable_count"] == 0
    assert ti.eligible_for_t3(all_na) is False
    assert not ti.eligible_for_t3(ti.census(res(ti.SUCCESS, ti.SUCCESS, ti.FAILED)))
    assert not ti.eligible_for_t3(ti.census(res(ti.SUCCESS, ti.NOT_RUNNABLE)))
    assert not ti.eligible_for_t3(ti.census([]))
    with pytest.raises(ti.Refusal):
        ti.census(res("ABSTAINED"))


# --- adapters -----------------------------------------------------------------------------------

def test_d3_score_is_negated_dis_2nd_std(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(ti, "extract_d3_window", lambda p, w: (Path(w), 24, 16, {}))
    r = ti.D3Runner.__new__(ti.D3Runner)
    r.torch, r.device, r.trans = torch, "cpu", None
    r.read_video = lambda folder, trans: torch.zeros(16, 3, 224, 224)
    r.model = lambda x: (None, None, torch.tensor([1.5]))
    units, meta = r.score(Path("x"), tmp_path)
    assert units[0]["raw_score"] == 1.5 and units[0]["ai_positive_score"] == -1.5
    assert ti.video_score_of(ti.D3, units) == -1.5 and meta["frame_indices"] == list(range(16))


def test_d3_encoder_must_load_every_vision_tensor_from_the_pinned_checkpoint():
    ok = {"missing_keys": [], "unexpected_keys": ["text_model.x", "mit.y", "prompts_generator.z"],
          "mismatched_keys": [], "error_msgs": []}
    assert ti.check_encoder_loaded(ok)["unused_non_vision_keys"] == 3
    # transformers 5.16.1 behaviour: flattened names, vision tensors unused, encoder random
    broken = {"missing_keys": ["encoder.layers.0.mlp.fc1.weight"],
              "unexpected_keys": ["vision_model.encoder.layers.0.mlp.fc1.weight"],
              "mismatched_keys": [], "error_msgs": []}
    for info in (broken, dict(ok, unexpected_keys=["vision_model.post_layernorm.bias"]),
                 dict(ok, mismatched_keys=[("embeddings.x", (1,), (2,))])):
        with pytest.raises(ti.NotRunnable) as e:
            ti.check_encoder_loaded(info)
        assert e.value.code == ti.WEIGHTS_NOT_LOADED


def test_clipdet_backbone_resolves_only_to_the_verified_local_file(tmp_path):
    local = tmp_path / ti.LAION_FILE
    resolve = ti.pinned_hub_resolver(local)
    assert resolve(ti.LAION_REPO, ti.LAION_FILE) == str(local)
    for args, kw in (((ti.LAION_REPO, "open_clip_model.safetensors"), {}),
                     (("laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K", ti.LAION_FILE), {}),
                     ((ti.LAION_REPO, ti.LAION_FILE), {"revision": "main"})):
        with pytest.raises(ti.NotRunnable) as e:
            resolve(*args, **kw)
        assert e.value.code == ti.PIN_REVISION


def test_corvi_native_resolution_and_clipdet_clip224(monkeypatch):
    """Transform composition, with a recording stand-in for torchvision.transforms."""
    import sys
    import types
    fake = types.ModuleType("torchvision.transforms")
    fake.InterpolationMode = types.SimpleNamespace(BICUBIC="BICUBIC")
    fake.Resize = lambda size, interpolation=None: ("Resize", size, interpolation)
    fake.CenterCrop = lambda size: ("CenterCrop", size)
    fake.Compose = lambda steps: ("Compose", steps)
    monkeypatch.setitem(sys.modules, "torchvision", types.ModuleType("torchvision"))
    monkeypatch.setitem(sys.modules, "torchvision.transforms", fake)
    norm = ("Normalize",)
    assert ti.grip_transform(None, norm) == ("Compose", [norm])  # native: no resize/crop/tiling
    assert ti.grip_transform("Clip224", norm) == ("Compose", [("Resize", 224, "BICUBIC"),
                                                              ("CenterCrop", (224, 224)), norm])
    with pytest.raises(ti.NotRunnable):
        ti.grip_transform(512, norm)
    assert ti.GRIP_PATCH == {ti.CLIPDET: "Clip224", ti.CORVI: None}
    assert ti.DEVICE[ti.CORVI] == "cpu" and "no tiling" in ti.PREPROCESSING[ti.CORVI]["transform"]


def test_grip_video_score_is_mean_of_frames():
    units = [{"ai_positive_score": v} for v in (1.0, 2.0, 4.0, -1.0)]
    assert ti.video_score_of(ti.CORVI, units) == 1.5


# --- determinism and D4 -------------------------------------------------------------------------

def succ(sha, vals):
    return {"sha256": sha, "role": "R", "status": ti.SUCCESS, "error_code": None,
            "unit_scores": [{"raw_score": v, "ai_positive_score": v} for v in vals],
            "video_score": sum(vals) / len(vals)}


def test_repeat_run_determinism_is_bit_exact():
    same = ti.determinism([succ("a", [0.1, 0.2])], [succ("a", [0.1, 0.2])])
    assert same["all_identical"] and same["rows"][0]["max_abs_diff"] == 0.0
    ulp = ti.determinism([succ("a", [0.1, 0.2])], [succ("a", [0.1, math.nextafter(0.2, 1)])])
    assert not ulp["all_identical"] and ulp["rows"][0]["max_abs_diff"] > 0
    flip = ti.determinism([succ("a", [0.1])], [dict(succ("a", [0.1]), status=ti.FAILED,
                                                    error_code=ti.RUNTIME_EXCEPTION)])
    assert not flip["all_identical"]
    assert ti.determinism([succ("a", [0.1])], [])["all_identical"] is False  # nothing compared


def test_no_discrimination_metrics_anywhere():
    assert ti.assert_no_discrimination_metrics({"candidates": {"x": {"runtime_s": 1}}})
    for key in ("auroc", "AUPRC", "roc_curve", "dev_tpr", "rank", "threshold"):
        with pytest.raises(ti.Refusal, match="S6"):
            ti.assert_no_discrimination_metrics({"a": [{key: 0.5}]})
    src = Path(ti.__file__).read_text()
    assert "sklearn" not in src and "roc_auc_score" not in src


def test_smoke_end_to_end_with_fake_containers(tmp_path, monkeypatch):
    """Smoke wiring with a stubbed launcher: census, T3 gate, determinism, gates, seal."""
    dev = ti.load_partition("DEV")
    clips = ti.select_smoke_clips(dev)
    cands = [{"candidate_id": c, "pin_status": "VERIFIED"} for c in ti.ADMITTED]
    manifest = ti.build_manifest({"v": 1}, cands, {"tag": ti.IMAGE}, clips)
    mpath, spath = tmp_path / "m.json", tmp_path / "s.json"
    mpath.write_text(json.dumps(manifest))
    monkeypatch.setattr(ti, "sha256_file", lambda p: next(
        c["sha256"] for c in clips if str(p).endswith(c["canonical_path"])))
    monkeypatch.setattr(ti, "probe_dev_resolutions", lambda recs: [0.9216] * len(recs))
    iso = {"network_isolated": True, "interfaces": ["lo"], "outbound_connect": "ENETUNREACH"}
    seen = []

    def launch(cmd, name, timeout):
        ti.assert_isolated_command(cmd)
        cid = cmd[cmd.index("--candidate") + 1]
        sel = json.loads(cmd[cmd.index("--clips") + 1])
        seen.append((cid, len(sel)))
        rows = []
        for c in sel:
            if cid == ti.D3 and c["role"] == "SMOKE_3_REAL_CONTROL":
                r = ti.score_result(cid, ti.NOT_APPLICABLE, ti.DEVICE[cid],
                                    error_code=ti.TOO_FEW_FRAMES, runtime_s=0.1)
            else:
                units = [{"index": 0, "frame_or_window_span": "f", "raw_score": 0.5,
                          "ai_positive_score": 0.5}]
                r = ti.score_result(cid, ti.SUCCESS, ti.DEVICE[cid], units=units, runtime_s=2.0,
                                    peak_vram_mb=1000.0 if cid != ti.CORVI else None,
                                    metadata={"model_input_hw": [[720, 1280]]})
            rows.append(dict(r, sha256=c["sha256"], role=c["role"]))
        return {"isolation": iso, "model_load_s": 3.0, "results": rows}, None
    sm = ti.smoke(manifest_path=mpath, out_path=spath, launch=launch)
    assert seen == [(ti.D3, 3), (ti.D3, 3), (ti.CLIPDET, 3), (ti.CLIPDET, 3), (ti.CORVI, 3),
                    (ti.CORVI, 1)]
    d3 = sm["candidates"][ti.D3]
    assert d3["census_all_executions"]["not_applicable_count"] == 2
    assert d3["eligible_for_t3"] and d3["smoke_gate_passed"]
    corvi = sm["candidates"][ti.CORVI]
    assert corvi["determinism"]["clips_compared"] == 1 and corvi["peak_vram_mb"] is None
    assert corvi["budget_projection"]["projected_dev_155_hours"] > 0
    assert sm["smoke_sha256"] == ti.canonical_sha256(sm, key="smoke_sha256")
    assert json.loads(spath.read_text())["val_loaded"] is False

"""R19-T2-MAC pilot: seals, selective restore, CPU-only / network-isolated command, frozen protocol
reuse, pinned environment, sequential execution, bit-exact repeats, cross-platform parity
(CROSS_PLATFORM_MISMATCH), RSS and 17 h budget gates, fail-closed stop, R19-T2 immutability."""

import copy
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import pytest

from eval import r19_t2_integrate as t2
from eval import r19_t2_mac_pilot as mp

FROZEN_R19_T2 = [t2.MANIFEST, t2.SMOKE, Path(t2.__file__),
                 t2.REPO / "scripts/eval/tests/test_r19_t2_integrate.py", t2.SHORTLIST, t2.FREEZE]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hashes(paths):
    return {str(p): sha(Path(p).read_bytes()) for p in paths}


@pytest.fixture(scope="module")
def ref():
    return json.loads(t2.SMOKE.read_text())


@pytest.fixture(scope="module")
def r19():
    return json.loads(t2.MANIFEST.read_text())


# --- seals and immutability --------------------------------------------------------------------

def test_sealed_r19_t2_references_verify_and_match_task_packet(r19, ref):
    assert t2.verify_manifest_seal(r19) == mp.R19_T2_MANIFEST_SHA256
    assert t2.canonical_sha256(ref, key="smoke_sha256") == ref["smoke_sha256"] == \
        mp.R19_T2_SMOKE_SHA256
    assert sha(t2.FREEZE.read_bytes()) == mp.R18_T3_FILE_SHA256
    assert mp.SHORTLIST_SHA256 == t2.SHORTLIST_SHA256


def test_pilot_outputs_never_alias_frozen_r19_t2_files():
    outs = {mp.MAC_MANIFEST, mp.PARITY, mp.REPORT}
    assert not outs & {t2.MANIFEST, t2.SMOKE, t2.REPORT, Path(t2.__file__)}
    assert mp.MAC_IMAGE != t2.IMAGE


def stub_pins():
    return {"shortlist": {"shortlist_sha256": mp.SHORTLIST_SHA256},
            "r18": {"frozen_file_sha256": {"r18_t3_freeze": mp.R18_T3_FILE_SHA256},
                    "r18_t3_manifest_sha256": mp.R18_T3_MANIFEST_SHA256, "verified": True},
            "production": {"active_ruleset_version": "r9-v5.0.0"}}


def test_verify_references_accepts_the_sealed_files():
    rec = mp.verify_references(pins=stub_pins)
    assert rec["verified"] and rec["r19_t2_smoke_sha256"] == mp.R19_T2_SMOKE_SHA256


@pytest.mark.parametrize("which", ["manifest", "smoke"])
def test_verify_references_refuses_tampered_r19_t2_seal(tmp_path, which):
    m, s = tmp_path / "m.json", tmp_path / "s.json"
    m.write_text(t2.MANIFEST.read_text())
    s.write_text(t2.SMOKE.read_text())
    target = m if which == "manifest" else s
    payload = json.loads(target.read_text())
    payload["task_id"] = "TAMPERED"
    target.write_text(json.dumps(payload))
    with pytest.raises(t2.Refusal):
        mp.verify_references(m, s, pins=stub_pins)


def test_verify_references_refuses_wrong_r18_seal():
    def bad():
        p = stub_pins()
        p["r18"]["r18_t3_manifest_sha256"] = "0" * 64
        return p
    with pytest.raises(mp.Refusal, match="R18"):
        mp.verify_references(pins=bad)


def fake_mac_manifest(r19):
    image = {"tag": mp.MAC_IMAGE, "library_versions": {"torch": "2.13.0+cpu"},
             "isolation_probe": {"interfaces": ["lo"], "outbound_connect": "ENETUNREACH",
                                 "cuda_available": False}}
    return mp.build_mac_manifest({"verified": True}, {"pinned_files": []}, image, r19)


def test_mac_manifest_seal_detects_tampering(r19):
    m = fake_mac_manifest(r19)
    assert mp.verify_mac_manifest_seal(m) == m["mac_manifest_sha256"]
    for mutate in (lambda x: x["limits"]["reference_tolerance_abs"].update({mp.CORVI: 1e-3}),
                   lambda x: x["determinism"].update(seeds=1),
                   lambda x: x["container_image"].update(image_id="sha256:other")):
        bad = copy.deepcopy(m)
        mutate(bad)
        with pytest.raises(mp.Refusal):
            mp.verify_mac_manifest_seal(bad)


def test_mac_manifest_records_frozen_protocols_and_cpu_runners(r19):
    m = fake_mac_manifest(r19)
    assert m["frozen_protocols"] == r19["frozen_protocols"] == t2.frozen_protocols()
    assert m["frozen_protocols_equal_r19_t2_sealed"] is True
    assert {c["device"] for c in m["candidates"].values()} == {"cpu"}
    assert m["determinism"]["torch.set_num_threads"] == 8
    assert m["determinism"]["torch.set_num_interop_threads"] == 1
    assert set(m["determinism"]["thread_env"].values()) == {"8"}


def test_mac_manifest_cannot_change_after_parity_results(tmp_path, r19):
    path, parity = tmp_path / "m.json", tmp_path / "p.json"
    m = fake_mac_manifest(r19)
    assert mp.write_mac_manifest(m, path, parity) == "written"
    assert mp.write_mac_manifest(m, path, parity) == "unchanged"
    parity.write_text("{}")
    m2 = copy.deepcopy(m)
    m2["container_image"]["image_id"] = "sha256:x"
    m2["mac_manifest_sha256"] = t2.canonical_sha256(m2, key="mac_manifest_sha256")
    with pytest.raises(mp.Refusal, match="S6"):
        mp.write_mac_manifest(m2, path, parity)


# --- selective restore -------------------------------------------------------------------------

CLIP_A, CLIP_B = b"clip-a-bytes", b"clip-b-bytes"


def add(tar, name, data=b"", kind=tarfile.REGTYPE, linkname=""):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = linkname
    if kind == tarfile.REGTYPE:
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    else:
        tar.addfile(info)


@pytest.fixture
def small_allowlist(monkeypatch):
    monkeypatch.setattr(mp, "SMOKE_CLIP_FILES", {"dev/a.mp4": sha(CLIP_A)})
    monkeypatch.setattr(mp, "CACHE_PINNED_FILES", {"hf/x/rev/w.bin": sha(b"weights")})
    monkeypatch.setattr(mp, "CACHE_REPO_TREES", {"repos/R/": "c" * 40})


def build_archive(path, extra=()):
    h = mp.ARCHIVE_HOME
    with tarfile.open(path, "w") as tar:
        add(tar, h + "deepguard-corpus/dev/a.mp4", CLIP_A)
        add(tar, h + "deepguard-corpus/dev/b_other_dev.mp4", CLIP_B)
        add(tar, h + "deepguard-corpus/val/v.mp4", b"val")
        add(tar, h + "deepguard-corpus/locked_test/l.mp4", b"locked")
        add(tar, h + "deepguard-r19-cache/hf/x/rev/w.bin", b"weights")
        add(tar, h + "deepguard-r19-cache/docker/Dockerfile", b"FROM cuda")
        add(tar, h + "deepguard-r19-cache/repos/R", kind=tarfile.DIRTYPE)
        add(tar, h + "deepguard-r19-cache/repos/R/.git/HEAD", b"c" * 40 + b"\n")
        add(tar, h + "deepguard-r19-cache/repos/R/code.py", b"print(1)")
        add(tar, h + "deepguard.tar.zst", b"zst")
        for args in extra:
            add(tar, *args)
    return path


def test_restore_extracts_only_the_allowlist(tmp_path, small_allowlist):
    archive = build_archive(tmp_path / "b.tar")
    home = tmp_path / "home"
    rec = mp.restore(archive, home=home)
    got = sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
    assert got == ["deepguard-corpus/dev/a.mp4", "deepguard-r19-cache/hf/x/rev/w.bin",
                   "deepguard-r19-cache/repos/R/.git/HEAD", "deepguard-r19-cache/repos/R/code.py"]
    assert rec["corpus_files_restored"] == 1 and rec["counts"]["written"] == 4
    assert rec["repo_trees"]["repos/R/"]["commit_verified"]
    assert all(f["verified"] for f in rec["pinned_files"])
    again = mp.restore(archive, home=home)  # idempotent, never rewrites
    assert again["counts"] == {"written": 0, "unchanged": 4, "directories": 1}


@pytest.mark.parametrize("name", [
    "home/adentechio/deepguard-corpus/val/v.mp4",
    "home/adentechio/deepguard-corpus/locked_test/l.mp4",
    "home/adentechio/deepguard-corpus/r18_t2_intake/some/other_dev_clip.mp4",
    "home/adentechio/deepguard.tar.zst",
    "home/adentechio/deepguard-r19-cache/docker/build.log",
    "/" + mp.ARCHIVE_HOME + "deepguard-corpus/" + next(iter(mp.SMOKE_CLIP_FILES)),
    "home/adentechio/deepguard-r19-cache/repos/D3/../../../../etc/passwd",
    "home/adentechio/x/../deepguard-corpus/" + next(iter(mp.SMOKE_CLIP_FILES)),
])
def test_restore_target_refuses_everything_outside_the_allowlist(name):
    assert mp.restore_target(name) is None


def test_restore_target_covers_the_real_pins():
    for rel in mp.SMOKE_CLIP_FILES:
        assert mp.restore_target(mp.ARCHIVE_HOME + "deepguard-corpus/" + rel) == ("corpus", rel)
    for rel in list(mp.CACHE_PINNED_FILES) + ["repos/D3/models/D3_model.py", "repos/D3"]:
        assert mp.restore_target(mp.ARCHIVE_HOME + "deepguard-r19-cache/" + rel) == ("cache", rel)
    assert len(mp.SMOKE_CLIP_FILES) == 3 and len(mp.CACHE_PINNED_FILES) == 5


@pytest.mark.parametrize("rel", ["../x", "a/../../x", "/abs", "a//b", "./a", ""])
def test_safe_destination_refuses_traversal(tmp_path, rel):
    with pytest.raises(mp.Refusal):
        mp.safe_destination(tmp_path, rel)


def test_restore_refuses_link_members(tmp_path, small_allowlist):
    archive = build_archive(tmp_path / "b.tar", extra=[
        (mp.ARCHIVE_HOME + "deepguard-r19-cache/repos/R/evil", b"", tarfile.SYMTYPE, "/etc/passwd")])
    with pytest.raises(mp.Refusal, match="not a regular file"):
        mp.restore(archive, home=tmp_path / "home")


def test_restore_refuses_hash_mismatch(tmp_path, small_allowlist, monkeypatch):
    monkeypatch.setattr(mp, "SMOKE_CLIP_FILES", {"dev/a.mp4": "0" * 64})
    with pytest.raises(mp.Refusal, match="PIN_MISMATCH_SHA256"):
        mp.restore(build_archive(tmp_path / "b.tar"), home=tmp_path / "home")


def test_restore_refuses_wrong_repo_commit(tmp_path, small_allowlist, monkeypatch):
    monkeypatch.setattr(mp, "CACHE_REPO_TREES", {"repos/R/": "d" * 40})
    with pytest.raises(mp.Refusal, match="PIN_MISMATCH_COMMIT"):
        mp.restore(build_archive(tmp_path / "b.tar"), home=tmp_path / "home")


def test_restore_never_overwrites_a_differing_file(tmp_path, small_allowlist):
    home = tmp_path / "home"
    dest = home / "deepguard-corpus/dev/a.mp4"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"something else")
    with pytest.raises(mp.Refusal, match="refusing to overwrite"):
        mp.restore(build_archive(tmp_path / "b.tar"), home=home)
    assert dest.read_bytes() == b"something else"


def test_restore_refuses_stray_corpus_content(tmp_path, small_allowlist):
    home = tmp_path / "home"
    (home / "deepguard-corpus/val").mkdir(parents=True)
    (home / "deepguard-corpus/val/v.mp4").write_bytes(b"val")
    with pytest.raises(mp.Refusal, match="outside the 3 smoke clips"):
        mp.restore(build_archive(tmp_path / "b.tar"), home=home)


def test_restore_refuses_missing_archive(tmp_path):
    with pytest.raises(mp.Refusal, match="not found"):
        mp.restore(tmp_path / "absent.tar", home=tmp_path)


# --- CPU-only, network-isolated command ---------------------------------------------------------

def test_inference_command_is_arm64_cpu_only_isolated_and_limited():
    cmd = mp.docker_command(mp.CORVI, 1, "[]", "n")
    s = " ".join(cmd)
    for frag in ("docker run --rm --platform linux/arm64 --network none --cpus 8.0 --memory 6g "
                 "--memory-swap 6g", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
                 "PYTHONHASHSEED=0", "OMP_NUM_THREADS=8", "MKL_NUM_THREADS=8",
                 "OPENBLAS_NUM_THREADS=8", "VECLIB_MAXIMUM_THREADS=8", "NUMEXPR_NUM_THREADS=8",
                 "scripts.eval.r19_t2_mac_pilot _worker"):
        assert frag in s
    assert "--gpus" not in cmd and mp.MAC_IMAGE in cmd
    assert all(cmd[i + 1].endswith(":ro") for i, a in enumerate(cmd) if a == "-v")


@pytest.mark.parametrize("mutate", [
    lambda c: c[:c.index("--network")] + c[c.index("--network") + 2:],
    lambda c: c[:3] + ["--gpus", "all"] + c[3:],
    lambda c: c[:3] + ["--gpus=all"] + c[3:],
    lambda c: c[:3] + ["--device", "/dev/nvidia0"] + c[3:],
    lambda c: c[:3] + ["--privileged"] + c[3:],
    lambda c: [a.replace(":ro", ":rw") for a in c],
    lambda c: c[:c.index("--memory-swap")] + c[c.index("--memory-swap") + 2:],
    lambda c: [("4.0" if a == "8.0" else a) for a in c],
    lambda c: [("linux/amd64" if a == "linux/arm64" else a) for a in c],
    lambda c: c[:3] + ["--cpus", "10"] + c[3:],
    lambda c: [a for a in c if a != "HF_HUB_OFFLINE=1"],
])
def test_non_isolated_or_unlimited_command_is_refused(mutate):
    cmd = mp.docker_command(mp.D3, 1, "[]", "n")
    with pytest.raises(t2.Refusal):
        mp.assert_mac_isolated_command(mutate(cmd))


def test_docker_command_refuses_non_admitted():
    with pytest.raises(t2.Refusal, match="S3"):
        mp.docker_command("REF_NVIDIA_SVD", 1, "[]", "n")


class FakeTorch:
    __version__ = "2.13.0+cpu"

    def __init__(self, cuda=False, threads=8, interop=1):
        self._cuda, self._threads, self._interop = cuda, threads, interop
        self.cuda = type("C", (), {"is_available": staticmethod(lambda: self._cuda)})()

    def manual_seed(self, s): pass
    def set_num_threads(self, n): pass
    def set_num_interop_threads(self, n): pass
    def use_deterministic_algorithms(self, *a, **k): pass
    def get_num_threads(self): return self._threads
    def get_num_interop_threads(self): return self._interop
    def are_deterministic_algorithms_enabled(self): return True


@pytest.fixture
def thread_env(monkeypatch):
    for k, v in mp.THREAD_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("PYTHONHASHSEED", "0")


def test_configure_torch_accepts_the_frozen_cpu_settings(thread_env):
    got = mp.configure_torch(FakeTorch())
    assert got["cuda_available"] is False and got["num_threads"] == 8


def test_visible_gpu_is_not_runnable(thread_env):
    with pytest.raises(t2.NotRunnable) as e:
        mp.configure_torch(FakeTorch(cuda=True))
    assert e.value.code == mp.GPU_VISIBLE


@pytest.mark.parametrize("kw", [{"threads": 10}, {"interop": 8}])
def test_wrong_thread_settings_are_not_runnable(thread_env, kw):
    with pytest.raises(t2.NotRunnable):
        mp.configure_torch(FakeTorch(**kw))


def test_wrong_thread_env_is_not_runnable(thread_env, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with pytest.raises(t2.NotRunnable):
        mp.configure_torch(FakeTorch())


def test_worker_refuses_to_score_when_network_not_isolated(monkeypatch):
    def leak():
        raise t2.NotRunnable(t2.NETWORK_NOT_ISOLATED, "eth0 present")
    monkeypatch.setattr(mp, "check_mac_network_isolation", leak)
    clips = [{"sha256": "a", "role": "R", "canonical_path": "x.mp4"}]
    out = mp.worker(mp.D3, 1, clips)
    assert out["results"][0]["status"] == t2.NOT_RUNNABLE
    assert out["results"][0]["error_code"] == t2.NETWORK_NOT_ISOLATED
    assert out["results"][0]["unit_scores"] == [] and out["results"][0]["video_score"] is None


# --- Mac-only network isolation (Option A) ------------------------------------------------------

DOCKER_DESKTOP_TUNNELS = {"erspan0": (1, 0x1002), "gre0": (778, 0x80), "gretap0": (1, 0x1002),
                          "ip6_vti0": (769, 0x80), "ip6gre0": (823, 0x80),
                          "ip6tnl0": (769, 0x80), "ip_vti0": (768, 0x80), "sit0": (776, 0x80),
                          "tunl0": (768, 0x80)}  # observed under Docker Desktop --network none


def fake_netns(tmp_path, devices=None, lo=(772, 0x9, "unknown"), control="file", route4="",
               route6=None, inet6=None):
    net, proc = tmp_path / "sys_class_net", tmp_path / "proc_net"
    net.mkdir()
    proc.mkdir()
    devs = {n: (t, f, "down") for n, (t, f) in DOCKER_DESKTOP_TUNNELS.items()} \
        if devices is None else devices
    if lo is not None:
        devs = {"lo": lo, **devs}
    for name, (typ, flags, oper) in devs.items():
        d = net / name
        d.mkdir()
        (d / "type").write_text(f"{typ}\n")
        (d / "flags").write_text(f"{flags:#x}\n")
        (d / "operstate").write_text(f"{oper}\n")
    if control == "file":
        (net / "bonding_masters").write_text("\n")
    elif control == "dir":
        (net / "bonding_masters").mkdir()
    elif control == "symlink":
        (net / "bonding_masters").symlink_to(tmp_path)
    header = "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
    (proc / "route").write_text(header + route4)
    lo6 = ("00000000000000000000000000000001 80 00000000000000000000000000000000 00 "
           "00000000000000000000000000000000 00000000 00000001 00000000 00200001       lo\n")
    (proc / "ipv6_route").write_text(lo6 if route6 is None else route6)
    (proc / "if_inet6").write_text("00000000000000000000000000000001 01 80 10 80       lo\n"
                                   if inet6 is None else inet6)
    return net, proc


OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def mac_check(net, proc, env=OFFLINE_ENV, v4="ENETUNREACH", v6="ENETUNREACH", addr=None):
    return mp.check_mac_network_isolation(net, proc, env=env, probe_v4=lambda: v4,
                                          probe_v6=lambda: v6, addr_v4=addr or (lambda n: None))


def test_mac_isolation_accepts_the_observed_docker_desktop_namespace(tmp_path):
    rec = mac_check(*fake_netns(tmp_path))
    assert rec["network_isolated"] and rec["sysfs_control_files"] == ["bonding_masters"]
    assert rec["interfaces"] == sorted(["lo", *DOCKER_DESKTOP_TUNNELS])
    assert rec["outbound_connect"] == rec["outbound_connect_v6"] == "ENETUNREACH"


def test_mac_isolation_accepts_loopback_only(tmp_path):
    assert mac_check(*fake_netns(tmp_path, devices={}, control=None))["interfaces"] == ["lo"]


def test_mac_isolation_accepts_absent_ipv6_stack(tmp_path):
    assert mac_check(*fake_netns(tmp_path), v6="EAFNOSUPPORT")["network_isolated"]


def test_original_r19_t2_check_is_unchanged_and_still_strict(tmp_path):
    net, _ = fake_netns(tmp_path)
    with pytest.raises(t2.NotRunnable):
        t2.check_network_isolation(net, env=OFFLINE_ENV, probe=lambda: "ENETUNREACH")


@pytest.mark.parametrize("kw", [
    {"devices": {"eth0": (1, 0x1002, "down")}},                      # unexpected interface
    {"devices": {"wg0": (65534, 0x80, "down")}},                     # not allowlisted
    {"devices": {"gre0": (778, 0x81, "down")}},                      # IFF_UP set
    {"devices": {"gre0": (778, 0x80, "up")}},                        # operstate up
    {"devices": {"sit0": (776, 0x80, "unknown")}},                   # operstate not down
    {"devices": {"gre0": (1, 0x80, "down")}},                        # wrong link type
    {"lo": None},                                                    # no loopback
    {"lo": (772, 0x8, "unknown")},                                   # loopback down
    {"lo": (1, 0x9, "unknown")},                                     # lo not a loopback
    {"control": "dir"},                                              # bonding_masters not a file
    {"control": "symlink"},
    {"route4": "eth0\t00000000\t0100A8C0\t0003\t0\t0\t0\t00000000\t0\t0\t0\n"},
    {"route4": "gre0\t0000000A\t00000000\t0001\t0\t0\t0\t000000FF\t0\t0\t0\n"},
    {"route6": "20010db8000000000000000000000000 20 00000000000000000000000000000000 00 "
               "00000000000000000000000000000000 00000400 00000001 00000000 00000001     sit0\n"},
    {"inet6": "20010db8000000000000000000000001 05 40 00 80     sit0\n"},
])
def test_mac_isolation_fails_closed_on_namespace_violations(tmp_path, kw):
    with pytest.raises(t2.NotRunnable) as e:
        mac_check(*fake_netns(tmp_path, **kw))
    assert e.value.code == t2.NETWORK_NOT_ISOLATED


def test_mac_isolation_refuses_stray_sysfs_file(tmp_path):
    net, proc = fake_netns(tmp_path)
    (net / "unexpected_file").write_text("x")
    with pytest.raises(t2.NotRunnable):
        mac_check(net, proc)


def test_mac_isolation_refuses_an_addressed_tunnel(tmp_path):
    with pytest.raises(t2.NotRunnable, match="IPv4 address"):
        mac_check(*fake_netns(tmp_path), addr=lambda n: "10.0.0.2" if n == "tunl0" else None)


def test_mac_isolation_refuses_failed_address_query(tmp_path):
    def boom(n):
        raise OSError(1, "EPERM")
    with pytest.raises(t2.NotRunnable):
        mac_check(*fake_netns(tmp_path), addr=boom)


@pytest.mark.parametrize("v4,v6", [("CONNECTED", "ENETUNREACH"), ("TIMEOUT", "ENETUNREACH"),
                                   ("ECONNREFUSED", "ENETUNREACH"), ("ENETUNREACH", "CONNECTED"),
                                   ("ENETUNREACH", "TIMEOUT"), ("ENETUNREACH", "ECONNREFUSED")])
def test_mac_isolation_requires_failed_ipv4_and_ipv6_outbound(tmp_path, v4, v6):
    with pytest.raises(t2.NotRunnable, match="outbound"):
        mac_check(*fake_netns(tmp_path), v4=v4, v6=v6)


@pytest.mark.parametrize("env", [{}, {"HF_HUB_OFFLINE": "1"}, {"HF_HUB_OFFLINE": "0",
                                                                "TRANSFORMERS_OFFLINE": "1"}])
def test_mac_isolation_requires_offline_env(tmp_path, env):
    with pytest.raises(t2.NotRunnable):
        mac_check(*fake_netns(tmp_path), env=env)


def test_mac_isolation_refuses_unreadable_routes(tmp_path):
    net, proc = fake_netns(tmp_path)
    (proc / "route").unlink()
    with pytest.raises(t2.NotRunnable, match="route"):
        mac_check(net, proc)


def test_sealed_isolation_criterion_cannot_change(r19):
    m = fake_mac_manifest(r19)
    assert m["network_isolation_criterion"]["allowlisted_tunnel_devices"] == mp.MAC_TUNNEL_DEVICES
    bad = copy.deepcopy(m)
    bad["network_isolation_criterion"]["allowlisted_tunnel_devices"]["eth0"] = 1
    bad["mac_manifest_sha256"] = t2.canonical_sha256(bad, key="mac_manifest_sha256")
    with pytest.raises(mp.Refusal, match="isolation criterion"):
        mp.verify_mac_manifest_seal(bad)


def test_every_container_command_keeps_network_none():
    for cmd in (mp.docker_command(c, r, "[]", "n") for c in mp.ADMITTED for r in (1, 2)):
        assert cmd[cmd.index("--network") + 1] == "none"
    assert "--network none" in mp.MAC_ISOLATION_CRITERION["docker_network"]


def test_worker_refuses_non_admitted():
    with pytest.raises(t2.Refusal):
        mp.worker("CAND_WAVEREP_DINOV2_G4", 1, [])


# --- frozen preprocessing / model loading / dependency pins ------------------------------------

def test_runners_are_the_sealed_r19_t2_implementations():
    assert mp.RUNNERS == {mp.D3: t2.D3Runner, mp.CLIPDET: t2.GripRunner, mp.CORVI: t2.GripRunner}
    assert mp.DEVICE == "cpu" and mp.CPU_THREADS == t2.CPU_THREADS == 8
    assert t2.PROTOCOL_D3["window_duration_s"] == 3.0 and t2.UNIFORM_N == 8


def test_dockerfile_pins_exact_versions_from_a_digest_base():
    text = mp.dockerfile("python:3.12-slim@sha256:" + "a" * 64)
    assert "FROM python:3.12-slim@sha256:" in text
    for pin in ["torch==2.13.0", "torchvision==0.28.0", "transformers==4.57.0",
                "huggingface_hub==0.36.2", "tokenizers==0.22.2", "open_clip_torch==4.2.2",
                "timm==1.0.31", "albumentations==2.0.8", "numpy==2.5.3",
                "opencv-python-headless==5.0.0.93", "pandas==3.0.5", "pydantic==2.13.5",
                "scipy==1.18.1", "safetensors==0.8.0", "pillow==12.3.0"]:
        assert pin in text
    assert "download.pytorch.org/whl/cpu" in text and "cu126" not in text


def good_versions():
    lv = {s.split("==")[0]: s.split("==")[1] for s in mp.TORCH_PINS + mp.PACKAGE_PINS if "==" in s}
    lv["torch"], lv["torchvision"] = "2.13.0+cpu", "0.28.0+cpu"
    return {"library_versions": lv, "architecture": "aarch64", "cuda_available": False,
            "torch_cuda": None, "python": "3.12.13"}


def test_pinned_environment_is_accepted():
    assert mp.check_pinned_versions(good_versions())


@pytest.mark.parametrize("mutate", [
    lambda v: v["library_versions"].update(transformers="5.16.1"),
    lambda v: v["library_versions"].update(torch="2.13.0+cu126"),
    lambda v: v["library_versions"].update(torch="2.12.0"),
    lambda v: v["library_versions"].update(pillow="12.2.0"),
    lambda v: v["library_versions"].pop("numpy"),
    lambda v: v.update(architecture="x86_64"),
    lambda v: v.update(cuda_available=True),
    lambda v: v.update(torch_cuda="12.6"),
    lambda v: v.update(python="3.13.1"),
])
def test_unpinned_environment_is_not_runnable_never_substituted(mutate):
    v = good_versions()
    mutate(v)
    with pytest.raises(t2.NotRunnable) as e:
        mp.check_pinned_versions(v)
    assert e.value.code == t2.ENVIRONMENT


# --- parity, determinism, budget ----------------------------------------------------------------

def shifted(rows, d_unit=0.0, d_video=0.0, k=0):
    rows = copy.deepcopy(rows)
    for r in rows:
        r["unit_scores"][k]["raw_score"] += d_unit
        r["unit_scores"][k]["ai_positive_score"] += d_unit
        r["video_score"] += d_video
    return rows


def test_identical_scores_match(ref):
    for cid in mp.ADMITTED:
        p = mp.compare_to_reference(cid, ref["candidates"][cid]["runs"]["1"],
                                    ref["candidates"][cid]["runs"]["1"])
        assert p["parity_passed"] and p["cross_platform_mismatch_count"] == 0
        assert p["clips_compared"] == 3 and p["max_video_abs_diff"] == 0.0


@pytest.mark.parametrize("cid,d,ok", [(mp.D3, 5e-5, True), (mp.D3, 2e-4, False),
                                      (mp.CLIPDET, 9e-5, True), (mp.CLIPDET, 1.1e-4, False),
                                      (mp.CORVI, 5e-6, True), (mp.CORVI, 5e-5, False)])
def test_unit_score_tolerance_per_candidate(ref, cid, d, ok):
    base = ref["candidates"][cid]["runs"]["1"]
    p = mp.compare_to_reference(cid, shifted(base, d_unit=d), base)
    assert p["parity_passed"] is ok
    assert all(r["classification"] == (mp.MATCH if ok else mp.MISMATCH) for r in p["rows"])


@pytest.mark.parametrize("cid", [mp.CLIPDET, mp.CORVI])
def test_video_score_breach_alone_is_a_mismatch(ref, cid):
    base = ref["candidates"][cid]["runs"]["1"]
    p = mp.compare_to_reference(cid, shifted(base, d_video=1e-3), base)
    assert not p["parity_passed"]
    assert all("video_score" in " ".join(r["mismatches"]) for r in p["rows"])


@pytest.mark.parametrize("mutate", [
    lambda r: r[0]["unit_scores"][0].update(frame_or_window_span="t9.9s_frame1"),
    lambda r: r[0]["unit_scores"][0].update(index=7),
    lambda r: r[0]["metadata"].update(frame_indices=[0] * 8),
    lambda r: r[0]["metadata"].update(frame_timestamps_s=[0.0] * 8),
    lambda r: r[0]["metadata"].update(model_input_hw=[[224, 224]] * 8),
    lambda r: r[0]["metadata"].update(frames_decoded=1),
    lambda r: r[0].update(status=t2.FAILED),
    lambda r: r[0]["unit_scores"].pop(),
    lambda r: r.pop(),
])
def test_index_span_or_metadata_mismatch_is_cross_platform_mismatch(ref, mutate):
    base = ref["candidates"][mp.CORVI]["runs"]["1"]
    mac = copy.deepcopy(base)
    mutate(mac)
    p = mp.compare_to_reference(mp.CORVI, mac, base)
    assert not p["parity_passed"]


def test_nan_score_is_never_within_tolerance(ref):
    base = ref["candidates"][mp.D3]["runs"]["1"]
    mac = copy.deepcopy(base)
    mac[0]["video_score"] = float("nan")
    assert not mp.compare_to_reference(mp.D3, mac, base)["parity_passed"]


def test_repeat_runs_must_be_bit_identical(ref):
    run1 = ref["candidates"][mp.CORVI]["runs"]["1"]
    assert t2.determinism(run1, copy.deepcopy(run1))["all_identical"]
    tiny = shifted(run1, d_unit=5e-16)
    assert not t2.determinism(run1, tiny)["all_identical"]


def test_d3_and_clipdet_runtime_projection():
    rows = [{"status": t2.SUCCESS, "runtime_s": s} for s in (10.0, 20.0, 30.0)]
    b = mp.project_runtime(mp.D3, rows, 6.0)
    assert b["projected_dev_155_hours"] == round((20.0 * 155 + 6.0) / 3600, 3)
    assert b["notice"] == mp.EXTRAPOLATION_NOTICE


def test_corvi_projection_scales_the_sealed_dev_megapixel_constant(ref):
    rc = ref["candidates"][mp.CORVI]
    dev_mp, bound = mp.dev_megapixel_frames(rc)
    assert 1830 < dev_mp < 1845 and 0 < bound < 2
    # Ubuntu's own run-1 timings must reproduce Ubuntu's sealed projection.
    b = mp.project_runtime(mp.CORVI, rc["runs"]["1"], rc["model_load_s"]["1"], rc)
    assert b["projected_dev_155_hours"] == pytest.approx(
        rc["budget_projection"]["projected_dev_155_hours"], abs=0.01)
    assert b["s_per_megapixel_frame"] == pytest.approx(
        rc["budget_projection"]["s_per_megapixel_frame"], abs=1e-3)


def test_failed_smoke_execution_gives_no_projection():
    rows = [{"status": t2.SUCCESS, "runtime_s": 1.0}, {"status": t2.FAILED, "runtime_s": 1.0}]
    assert mp.project_runtime(mp.D3, rows, 1.0)["projected_dev_155_hours"] is None


def gate_inputs(peak=1000.0, hours=1.0):
    det = {"all_identical": True, "clips_compared": 3}
    cen = {"not_runnable_count": 0}
    iso = [{"network_isolated": True}] * 2
    env = [{"cuda_available": False}] * 2
    return det, {"parity_passed": True}, peak, {"projected_dev_155_hours": hours}, iso, env, cen


@pytest.mark.parametrize("cid,peak,hours,ok", [
    (mp.D3, 3999.0, 1.9, True), (mp.D3, 4001.0, 1.0, False), (mp.D3, 100.0, 2.01, False),
    (mp.CLIPDET, 4000.0, 3.0, True), (mp.CLIPDET, 4100.0, 1.0, False),
    (mp.CLIPDET, 1.0, 3.5, False), (mp.CORVI, 5500.0, 12.0, True),
    (mp.CORVI, 5600.0, 1.0, False), (mp.CORVI, 1.0, 12.5, False), (mp.CORVI, None, 1.0, False)])
def test_memory_and_runtime_limits(cid, peak, hours, ok):
    g = mp.candidate_gates(cid, *gate_inputs(peak, hours))
    assert g["G_MAC_5_memory_and_runtime"] is ok


def test_gpu_visible_or_leaky_container_fails_isolation_gate():
    det, par, peak, b, iso, env, cen = gate_inputs()
    assert not mp.candidate_gates(mp.D3, det, par, peak, b, [None, iso[0]], env, cen)[
        "G_MAC_2_network_and_gpu_isolation"]
    assert not mp.candidate_gates(mp.D3, det, par, peak, b, iso, [{"cuda_available": True}] * 2,
                                  cen)["G_MAC_2_network_and_gpu_isolation"]


# --- end to end with fake containers ------------------------------------------------------------

def fake_launcher(ref, tweak=None, calls=None, busy=None):
    busy = busy if busy is not None else [False]

    def launch(cmd, name, timeout_s):
        assert not busy[0], "containers must run one at a time"
        busy[0] = True
        mp.assert_mac_isolated_command(cmd)
        cid = cmd[cmd.index("--candidate") + 1]
        run = int(cmd[cmd.index("--run") + 1])
        (calls if calls is not None else []).append((cid, run))
        rows = copy.deepcopy(ref["candidates"][cid]["runs"]["1"])
        if tweak:
            rows = tweak(cid, run, rows)
        busy[0] = False
        return ({"isolation": {"network_isolated": True}, "environment": {"cuda_available": False},
                 "model_load_s": 2.0, "results": rows,
                 "memory": {"peak_rss_mb": 1500.0, "cgroup_memory_peak_mb": 2500.0}}, None, 1.0)
    return launch


@pytest.fixture
def e2e(tmp_path, monkeypatch, r19):
    mac_path = tmp_path / "mac.json"
    mac_path.write_text(json.dumps(fake_mac_manifest(r19)))
    paths = {c["canonical_path"]: c["sha256"] for c in r19["smoke_selection"]["clips"]}
    real = t2.sha256_file
    monkeypatch.setattr(t2, "sha256_file", lambda p: next(
        (s for k, s in paths.items() if str(p).endswith(k)), None) or real(p))
    refs = {"verified": True, "production_ruleset": "r9-v5.0.0"}
    return lambda **kw: mp.smoke_parity(mac_manifest_path=mac_path, out_path=tmp_path / "p.json",
                                        references=refs, corpus=tmp_path, **kw)


def test_end_to_end_runs_18_executions_sequentially_and_seals(e2e, ref, tmp_path):
    before = file_hashes(FROZEN_R19_T2)
    calls = []
    par = e2e(launch=fake_launcher(ref, calls=calls))
    assert calls == [(c, r) for c in mp.ADMITTED for r in (1, 2)]
    assert par["inference_executions"] == 18
    assert par["outcome"] == "PASS" and all(par["gates"].values())
    assert set(par["gates"]) == {"G_MAC_1_pins_and_seals", "G_MAC_2_network_and_gpu_isolation",
                                 "G_MAC_3_repeat_determinism", "G_MAC_4_reference_parity",
                                 "G_MAC_5_memory_and_17h_runtime_budget"}
    assert par["extrapolation_notice"] == mp.EXTRAPOLATION_NOTICE
    assert par["total_projected_dev_155_hours"] <= 17.0
    saved = json.loads((tmp_path / "p.json").read_text())
    assert t2.canonical_sha256(saved, key="mac_parity_sha256") == saved["mac_parity_sha256"]
    t2.assert_no_discrimination_metrics(saved)
    assert file_hashes(FROZEN_R19_T2) == before  # R19-T2 artifacts byte-identical


def test_repeat_difference_stops_the_pilot(e2e, ref):
    def tweak(cid, run, rows):
        return shifted(rows, d_unit=1e-12) if (cid, run) == (mp.D3, 2) else rows
    calls = []
    par = e2e(launch=fake_launcher(ref, tweak, calls))
    assert calls == [(mp.D3, 1), (mp.D3, 2)]  # STOP: CLIPDET and CORVI never launched
    assert not par["candidates"][mp.D3]["gates"]["G_MAC_3_repeat_determinism"]
    assert not par["candidates"][mp.CLIPDET]["executed"]
    assert par["outcome"].startswith("STOPPED_FOR_ARCHITECT_REVIEW")
    assert not all(par["gates"].values())


def test_cross_platform_mismatch_stops_the_pilot(e2e, ref):
    def tweak(cid, run, rows):
        return shifted(rows, d_unit=1e-3, d_video=1e-3) if cid == mp.CLIPDET else rows
    calls = []
    par = e2e(launch=fake_launcher(ref, tweak, calls))
    assert calls[-1] == (mp.CLIPDET, 2) and len(calls) == 4
    p = par["candidates"][mp.CLIPDET]["reference_parity"]
    assert p["cross_platform_mismatch_count"] == 3
    assert {r["classification"] for r in p["rows"]} == {mp.MISMATCH}
    assert not par["candidates"][mp.CORVI]["executed"]


def test_total_budget_over_17h_fails_gate5(e2e, ref):
    # D3 1.98 h + clipdet 2.97 h are within their limits; Corvi at 2x the Ubuntu CPU speed
    # (~20 h) breaches both its 12 h limit and the 17 h total (2 + 3 + 12 = 17, so the total can
    # only be exceeded together with a per-candidate limit).
    def tweak(cid, run, rows):
        for r in rows:
            r["runtime_s"] = {mp.D3: 46.0, mp.CLIPDET: 69.0}.get(cid, r["runtime_s"] * 2)
        return rows
    par = e2e(launch=fake_launcher(ref, tweak))
    assert par["candidates"][mp.D3]["gates"]["G_MAC_5_memory_and_runtime"]
    assert par["candidates"][mp.CLIPDET]["gates"]["G_MAC_5_memory_and_runtime"]
    assert not par["candidates"][mp.CORVI]["gates"]["G_MAC_5_memory_and_runtime"]
    assert par["total_projected_dev_155_hours"] > 17.0
    assert not par["gates"]["G_MAC_5_memory_and_17h_runtime_budget"]
    assert par["outcome"].startswith("STOPPED")


def test_sealed_limits_cannot_be_relaxed_at_runtime(e2e, ref, monkeypatch):
    monkeypatch.setattr(mp, "TOLERANCE", {mp.D3: 1.0, mp.CLIPDET: 1.0, mp.CORVI: 1.0})
    with pytest.raises(mp.Refusal, match="limits differ"):
        e2e(launch=fake_launcher(ref))


def test_worker_container_failure_is_not_runnable_and_stops(e2e):
    par = e2e(launch=lambda cmd, name, t: (None, "exit 137: OOMKilled", 5.0))
    d3 = par["candidates"][mp.D3]
    assert d3["census_all_executions"]["not_runnable_count"] == 6
    assert {r["error_code"] for r in d3["runs"]["1"]} == {t2.WORKER_ERROR}
    assert not d3["gates"]["G_MAC_1_pins_and_seals"] and not par["candidates"][mp.CORVI]["executed"]


def test_report_states_the_extrapolation_notice_and_gates(e2e, ref, tmp_path, r19):
    par = e2e(launch=fake_launcher(ref))
    mac = fake_mac_manifest(r19)
    mac["restore"] = {"archive": "a.tar", "archive_recorded_sha256": "0" * 64, "counts": {},
                      "pinned_files": [], "repo_trees": {}, "not_extracted": ["VAL"]}
    mac["container_image"].update(image_id="x", image_architecture="linux/arm64",
                                  dockerfile_sha256="d", base_image_ref="b", base_image_id="i",
                                  architecture="aarch64", python="3.12", torch_cuda=None,
                                  cuda_available=False, ffmpeg="ffmpeg", ffprobe="ffprobe")
    par["references"].update(shortlist_sha256="s", r18_t3_freeze_file_sha256="f",
                             r18_t3_manifest_sha256="m", r19_t2_manifest_sha256="r",
                             r19_t2_smoke_sha256="k")
    text = mp.render_report(mac, par, {"branch": "main", "head": "h", "status": ""})
    assert mp.EXTRAPOLATION_NOTICE in text
    assert "G_MAC_4_reference_parity" in text and "G_MAC_6_fail_closed_guards" in text
    assert "STOPPED BEFORE COMMIT" in text


def test_no_discrimination_metric_keys_in_outputs():
    with pytest.raises(t2.Refusal):
        t2.assert_no_discrimination_metrics({"candidates": {"x": {"auroc": 0.5}}})


# --- supplemental diagnostic follow-up (CLIPDET + CORVI; D3 read-only) -------------------------

needs_sealed_pilot = pytest.mark.skipif(not (mp.MAC_MANIFEST.exists() and mp.PARITY.exists()),
                                        reason="the sealed R19-T2-MAC pilot artifacts are absent")
SEALED_IMAGE = lambda ref: json.loads(mp.MAC_MANIFEST.read_text())["container_image"]["image_id"]  # noqa: E731


@pytest.mark.parametrize("cands", [(mp.D3,), (mp.D3, mp.CLIPDET), ("REF_NVIDIA_SVD",)])
def test_supplemental_refuses_d3_inference_and_unknown_candidates(cands, tmp_path):
    with pytest.raises(mp.Refusal, match="only CLIPDET and CORVI"):
        mp.supplemental(candidates=cands, out_path=tmp_path / "s.json")


@pytest.mark.parametrize("target", [mp.MAC_MANIFEST, mp.PARITY, mp.REPORT])
def test_supplemental_never_writes_original_pilot_artifacts(target):
    with pytest.raises(mp.Refusal, match="never write"):
        mp.supplemental(out_path=target)


def test_supplemental_writes_a_separate_file():
    assert mp.SUPPLEMENTAL not in {mp.MAC_MANIFEST, mp.PARITY, mp.REPORT, t2.SMOKE, t2.MANIFEST}
    assert mp.SUPP_REPORT != mp.REPORT and mp.SUPPLEMENTAL_CANDIDATES == (mp.CLIPDET, mp.CORVI)


@needs_sealed_pilot
def test_original_pilot_verifies_as_sealed_and_stays_a_recorded_fail():
    _, _, o = mp.verify_original_pilot()
    assert o["mac_parity_sha256"] == mp.SEALED_PARITY_SHA256
    assert o["d3_G_MAC_4_reference_parity"] is False and o["d3_cross_platform_mismatch_count"] == 3
    assert o["original_outcome"].startswith("STOPPED_FOR_ARCHITECT_REVIEW")


@needs_sealed_pilot
@pytest.mark.parametrize("which", ["mac", "parity"])
def test_tampered_original_pilot_is_refused(tmp_path, which):
    m, p = tmp_path / "m.json", tmp_path / "p.json"
    m.write_text(mp.MAC_MANIFEST.read_text())
    p.write_text(mp.PARITY.read_text())
    target = m if which == "mac" else p
    payload = json.loads(target.read_text())
    payload["task_id"] = "REINTERPRETED"
    target.write_text(json.dumps(payload))
    with pytest.raises(t2.Refusal):
        mp.verify_original_pilot(m, p)


def frames_ok(cmd, name, timeout_s):
    mp.assert_mac_isolated_command(cmd)
    assert "_d3_frames" in cmd and "_worker" not in cmd
    return {"status": "OK", "model_constructed": False, "clips": []}, None, None


@pytest.fixture
def supp(tmp_path, monkeypatch, r19):
    paths = {c["canonical_path"]: c["sha256"] for c in r19["smoke_selection"]["clips"]}
    real = t2.sha256_file
    monkeypatch.setattr(t2, "sha256_file", lambda p: next(
        (s for k, s in paths.items() if str(p).endswith(k)), None) or real(p))
    refs = {"verified": True, "production_ruleset": "r9-v5.0.0"}
    return lambda **kw: mp.supplemental(**{"out_path": tmp_path / "s.json", "references": refs,
                                           "corpus": tmp_path, "image_check": SEALED_IMAGE,
                                           "frames_launch": frames_ok, **kw})


@needs_sealed_pilot
def test_supplemental_runs_only_clipdet_and_corvi_and_seals_separately(supp, ref, tmp_path):
    protected = [mp.MAC_MANIFEST, mp.PARITY, mp.REPORT]
    before = file_hashes(protected + FROZEN_R19_T2)
    calls = []
    sp = supp(launch=fake_launcher(ref, calls=calls))
    assert calls == [(mp.CLIPDET, 1), (mp.CLIPDET, 2), (mp.CORVI, 1), (mp.CORVI, 2)]
    assert sp["execution_order"][0].startswith("D3 read-only frame-hash")
    assert sp["inference_executions"] == 12 and sp["d3_inference_executions"] == 0
    assert set(sp["candidates"]) == {mp.CLIPDET, mp.CORVI}
    assert all(p["all_gates_passed"] for p in sp["candidates"].values())
    assert sp["original_pilot"]["d3_G_MAC_4_reference_parity"] is False
    assert sp["extrapolation_notice"] == mp.EXTRAPOLATION_NOTICE
    saved = json.loads((tmp_path / "s.json").read_text())
    assert t2.canonical_sha256(saved, key="supplemental_sha256") == saved["supplemental_sha256"]
    t2.assert_no_discrimination_metrics(saved)
    assert file_hashes(protected + FROZEN_R19_T2) == before


@needs_sealed_pilot
def test_supplemental_records_failures_without_relaxing_tolerance(supp, ref):
    def tweak(cid, run, rows):
        return shifted(rows, d_unit=5e-5) if cid == mp.CORVI else rows  # > 1e-5
    sp = supp(launch=fake_launcher(ref, tweak))
    c = sp["candidates"][mp.CORVI]
    assert not c["gates"]["G_MAC_4_reference_parity"]
    assert c["reference_parity"]["tolerance_abs"] == 1e-5
    assert {r["classification"] for r in c["reference_parity"]["rows"]} == {mp.MISMATCH}
    assert sp["candidates"][mp.CLIPDET]["all_gates_passed"]


@needs_sealed_pilot
def test_supplemental_refuses_a_rebuilt_image(supp, ref):
    with pytest.raises(mp.Refusal, match="sealed image"):
        supp(launch=fake_launcher(ref), image_check=lambda r: "sha256:rebuilt")


@needs_sealed_pilot
def test_supplemental_refuses_if_a_protected_artifact_changes(supp, ref, tmp_path):
    guard = tmp_path / "guard.json"
    guard.write_text("{}")

    def launch(cmd, name, t):
        guard.write_text('{"changed": true}')
        return fake_launcher(ref)(cmd, name, t)
    with pytest.raises(mp.Refusal, match="changed during"):
        supp(launch=launch, protected=(mp.MAC_MANIFEST, mp.PARITY, guard))


@needs_sealed_pilot
def test_d3_frame_container_failure_is_recorded_not_fatal(supp, ref):
    sp = supp(launch=fake_launcher(ref), frames_launch=lambda c, n, t: (None, "exit 1: boom", None))
    assert sp["d3_frame_diagnostics"]["status"].startswith("CONTAINER_ERROR")


def test_d3_environment_contract_is_read_only_record(r19):
    mac = {"container_image": {"library_versions": {"torch": "2.13.0+cpu"},
                               "image_architecture": "linux/arm64", "python": "3.12.16",
                               "ffmpeg": "ffmpeg version 7.1.5", "image_id": "sha256:x"}}
    cfg = {"vision_config": {"patch_size": 16, "hidden_size": 768}}
    e = mp.d3_environment_contract(r19, mac, source_text="no flags here", xclip_config=cfg)
    assert e["ubuntu_reference"]["device"] == "cuda:0" and e["mac"]["device"] == "cpu"
    assert e["ubuntu_reference"]["base_image_id_matches_sealed"] is True
    assert e["tf32_pinned_by_sealed_r19_t2_contract"] is False
    assert e["tf32_set_anywhere_in_r19_t2_source"] is False
    assert e["decoded_frame_hashes_in_r19_t2_reference"] is False
    assert mp.d3_environment_contract(r19, mac, source_text="allow_tf32 = False",
                                      xclip_config=cfg)["tf32_set_anywhere_in_r19_t2_source"]


def test_d3_frames_worker_refuses_without_isolation(monkeypatch):
    def leak():
        raise t2.NotRunnable(t2.NETWORK_NOT_ISOLATED, "eth0")
    monkeypatch.setattr(mp, "check_mac_network_isolation", leak)
    out = mp.d3_frames_worker([{"sha256": "a", "role": "R", "canonical_path": "x.mp4"}])
    assert out["status"].startswith("NOT_RUNNABLE") and out["clips"] == []
    assert out["model_constructed"] is False


@needs_sealed_pilot
def test_supplemental_report_keeps_d3_a_recorded_fail(supp, ref):
    sp = supp(launch=fake_launcher(ref))
    text = mp.render_supplemental_report(sp, {"status": ""})
    assert "stays a recorded FAIL" in text and mp.EXTRAPOLATION_NOTICE in text
    assert "No FINAL PASS is claimed" in text


def test_d3_diagnostic_keys_pass_the_no_metric_guard():
    rec = {"d3_frame_diagnostics": {"torch_tf32_defaults": {
        "torch.backends.cudnn.allow_tf32": True, "torch.backends.cuda.matmul.allow_tf32": False,
        "torch.float32_matmul_mode": "highest", "torch": "2.13.0+cpu"}}}
    assert t2.assert_no_discrimination_metrics(rec)
    src = Path(mp.__file__).read_text()
    assert '"torch.get_float32_matmul_precision":' not in src  # a key ending in _precision is refused


@needs_sealed_pilot
def test_metric_like_diagnostic_key_is_refused_before_any_inference(supp, ref):
    calls = []

    def bad_frames(cmd, name, t):
        return {"status": "OK", "clips": [], "x_precision": 1}, None, None
    with pytest.raises(t2.Refusal, match="S6"):
        supp(launch=fake_launcher(ref, calls=calls), frames_launch=bad_frames)
    assert calls == []  # no CLIPDET / CORVI container was launched


# --- tri-state gate presentation and the identity-gated Ubuntu diagnostic ----------------------

needs_supp = pytest.mark.skipif(not mp.SUPPLEMENTAL.exists(), reason="no sealed supplemental")


@needs_supp
def test_unavailable_measurements_are_not_evaluable_never_vacuous_pass():
    sp = json.loads(mp.SUPPLEMENTAL.read_text())
    corvi = mp.gate_status(sp["candidates"][mp.CORVI])
    assert sp["candidates"][mp.CORVI]["gates"]["G_MAC_3_repeat_determinism"] is True  # sealed
    for g in mp.GATES[:4]:
        assert corvi[g][0] == mp.NOT_EVALUABLE
    assert corvi["G_MAC_5_memory_and_runtime"][0] == mp.FAIL  # exit 137 under the 6 GB cap
    clip = mp.gate_status(sp["candidates"][mp.CLIPDET])
    assert [clip[g][0] for g in mp.GATES] == [mp.PASS, mp.PASS, mp.PASS, mp.FAIL, mp.FAIL]


@needs_sealed_pilot
def test_original_pilot_presentation_marks_incomplete_coverage_not_evaluable():
    par = json.loads(mp.PARITY.read_text())
    d3 = mp.gate_status(par["candidates"][mp.D3])
    assert [d3[g][0] for g in mp.GATES] == [mp.PASS, mp.PASS, mp.PASS, mp.FAIL, mp.PASS]
    pl = mp.pilot_gate_status(par["candidates"])
    assert pl["G_MAC_4_reference_parity"][0] == mp.FAIL
    for g in ("G_MAC_1_pins_and_seals", "G_MAC_2_network_and_gpu_isolation",
              "G_MAC_3_repeat_determinism", "G_MAC_5_memory_and_runtime"):
        assert pl[g][0] == mp.NOT_EVALUABLE  # passed by D3, but CLIPDET/CORVI not executed


def test_all_executed_and_passed_is_pass(ref):
    p = {"executed": True, "gates": {g: True for g in mp.GATES},
         "isolation": [{"network_isolated": True}] * 2,
         "environment": [{"cuda_available": False}] * 2,
         "runs": {"1": copy.deepcopy(ref["candidates"][mp.D3]["runs"]["1"]),
                  "2": copy.deepcopy(ref["candidates"][mp.D3]["runs"]["1"])},
         "determinism": t2.determinism(ref["candidates"][mp.D3]["runs"]["1"],
                                       ref["candidates"][mp.D3]["runs"]["1"]),
         "peak_rss_mb": 1000.0, "runtime_projection": {"projected_dev_155_hours": 0.1}}
    assert {s for s, _ in mp.gate_status(p).values()} == {mp.PASS}
    assert {s for s, _ in mp.pilot_gate_status({c: p for c in mp.ADMITTED}).values()} == {mp.PASS}
    q = copy.deepcopy(p)
    q["isolation"] = [{"network_isolated": False}, None]
    assert mp.gate_status(q)["G_MAC_2_network_and_gpu_isolation"][0] == mp.FAIL


EVIDENCE = {"steps": [{"step": "x", "searched": "y", "result": "not found"}],
            "identity_check": {"image_id_observed": None, "reachable": False}}


@needs_supp
@needs_sealed_pilot
def test_unverified_identity_is_sealed_not_evaluable(tmp_path):
    before = file_hashes([mp.MAC_MANIFEST, mp.PARITY, mp.REPORT, mp.SUPPLEMENTAL])
    dg = mp.ubuntu_frame_hash_diagnostic(EVIDENCE, out_path=tmp_path / "d.json")
    assert dg["status"] == mp.NOT_EVALUABLE and dg["comparison"] is None
    assert dg["decode_executions"] == dg["detector_inference_executions"] == dg["clips_accessed"] == 0
    assert len(dg["mac_side_hashes_sealed_in_supplemental"]) == 3
    saved = json.loads((tmp_path / "d.json").read_text())
    assert t2.canonical_sha256(saved, key="diagnostic_sha256") == saved["diagnostic_sha256"]
    sup = saved["corrected_gate_presentation"]["supplemental"]["per_candidate"][mp.CORVI]
    assert sup["G_MAC_3_repeat_determinism"]["status"] == mp.NOT_EVALUABLE
    assert file_hashes([mp.MAC_MANIFEST, mp.PARITY, mp.REPORT, mp.SUPPLEMENTAL]) == before
    text = mp.render_ubuntu_diag_report(saved, {"status": ""})
    assert "NOT_EVALUABLE" in text and "NO-GO" in text and "6 GB cap" in text


@needs_supp
@needs_sealed_pilot
def test_verified_identity_refuses_to_record_not_evaluable(tmp_path, r19):
    ev = {"steps": [], "identity_check": {"image_id_observed": r19["container_image"]["image_id"]}}
    with pytest.raises(mp.Refusal, match="decode-only protocol"):
        mp.ubuntu_frame_hash_diagnostic(ev, out_path=tmp_path / "d.json")


@pytest.mark.parametrize("target", ["MAC_MANIFEST", "PARITY", "REPORT", "SUPPLEMENTAL",
                                    "SUPP_REPORT"])
def test_diagnostic_never_writes_earlier_artifacts(target):
    with pytest.raises(mp.Refusal, match="never write"):
        mp.ubuntu_frame_hash_diagnostic(EVIDENCE, out_path=getattr(mp, target))


# --- publication copies (public repo): redaction + publication seals ---------------------------

FAKE_HOME, FAKE_REPO = "/Users/someone", "/Users/someone/Documents/GitHub/deepguard"


def sealed_original(seal_key="mac_parity_sha256"):
    p = {"schema_version": "x", "score": -1.6653039455413818, "status": "SUCCESS",
         "gates": {"G_MAC_4_reference_parity": False},
         "cmd": f"docker run -v {FAKE_HOME}/deepguard-corpus:/r19_corpus:ro -v {FAKE_REPO}:/w:ro",
         "paths": {f"{FAKE_REPO}/scripts/x.json": "abc"},
         "evidence": "host ai-ubuntu (192.168.7.9) alias 100.90.1.2; test-net 192.0.2.1 kept"}
    p[seal_key] = t2.canonical_sha256(p, key=seal_key)
    return t1.dumps(p).encode()


from eval import r19_t1_admit as t1  # noqa: E402


def test_publication_copy_redacts_paths_and_private_hosts_only():
    raw = sealed_original()
    pub = mp.publication_copy(raw, "mac_parity_sha256", FAKE_HOME, FAKE_REPO)
    text = t1.dumps(pub)
    assert FAKE_HOME not in text and "192.168.7.9" not in text and "100.90.1.2" not in text
    assert "<repo>:/w:ro" in pub["cmd"] and "~/deepguard-corpus" in pub["cmd"]
    assert "<repo>/scripts/x.json" in pub["paths"]
    assert "192.0.2.1" in pub["evidence"]  # documentation address, not private
    orig = json.loads(raw)
    for k in ("score", "status", "gates", "mac_parity_sha256"):
        assert pub[k] == orig[k]  # scores, decisions, gates and the original seal unchanged
    assert pub["publication"]["original_file_sha256"] == sha(raw)
    assert pub["publication"]["replacements"] == {"home directory": 1, "private IPv4 address": 2,
                                                  "repository working path": 2}
    assert "not byte-identical" in pub["publication"]["notice"]


def test_publication_copy_is_deterministic():
    raw = sealed_original()
    a = t1.dumps(mp.publication_copy(raw, "mac_parity_sha256", FAKE_HOME, FAKE_REPO))
    b = t1.dumps(mp.publication_copy(raw, "mac_parity_sha256", FAKE_HOME, FAKE_REPO))
    assert a == b


def test_publication_seal_verifies_and_original_seal_does_not():
    pub = mp.publication_copy(sealed_original(), "mac_parity_sha256", FAKE_HOME, FAKE_REPO)
    assert mp.seal_ok(pub, "mac_parity_sha256")
    assert t2.canonical_sha256(pub, key="mac_parity_sha256") != pub["mac_parity_sha256"]


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(score=0.0),
    lambda p: p["gates"].update(G_MAC_4_reference_parity=True),
    lambda p: p.update(mac_parity_sha256="0" * 64),
    lambda p: p["publication"].update(original_seal_key="supplemental_sha256"),
    lambda p: p["publication"].update(redacted=False),
])
def test_tampered_publication_copy_fails_its_seal(mutate):
    pub = mp.publication_copy(sealed_original(), "mac_parity_sha256", FAKE_HOME, FAKE_REPO)
    mutate(pub)
    assert not mp.seal_ok(pub, "mac_parity_sha256")


def test_publication_refuses_tampered_or_already_published_input():
    orig = json.loads(sealed_original())
    orig["score"] = 1.0
    with pytest.raises(mp.Refusal, match="does not verify"):
        mp.publication_copy(t1.dumps(orig).encode(), "mac_parity_sha256", FAKE_HOME, FAKE_REPO)
    pub = mp.publication_copy(sealed_original(), "mac_parity_sha256", FAKE_HOME, FAKE_REPO)
    with pytest.raises(mp.Refusal, match="already a publication copy"):
        mp.publication_copy(t1.dumps(pub).encode(), "mac_parity_sha256", FAKE_HOME, FAKE_REPO)


def test_publish_redacted_refuses_a_private_original_that_does_not_match_its_sum(tmp_path):
    for name in mp.PUBLISHED:
        (tmp_path / name).write_bytes(b"{}")
    (tmp_path / "SHA256SUMS").write_text("".join(f"{'0' * 64}  {n}\n" for n in mp.PUBLISHED))
    with pytest.raises(mp.Refusal, match="SHA256SUMS"):
        mp.publish_redacted(tmp_path, FAKE_HOME, FAKE_REPO)


PUBLIC_FILES = [mp.MAC_MANIFEST, mp.PARITY, mp.SUPPLEMENTAL, mp.UBUNTU_DIAG]


@pytest.mark.skipif(not all(p.exists() for p in PUBLIC_FILES), reason="published files absent")
def test_committed_artifacts_are_sealed_publication_copies_without_local_details():
    originals = {"mac_manifest_sha256": mp.SEALED_MAC_MANIFEST_SHA256,
                 "mac_parity_sha256": mp.SEALED_PARITY_SHA256,
                 "supplemental_sha256": mp.SEALED_SUPPLEMENTAL_SHA256}
    user_home = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+")  # any machine's absolute home
    for path in PUBLIC_FILES:
        key = mp.PUBLISHED[path.name]
        text = path.read_text()
        payload = json.loads(text)
        assert payload["publication"]["redacted"] is True and mp.seal_ok(payload, key)
        assert key not in originals or payload[key] == originals[key]
        assert not user_home.search(text) and not mp.PRIVATE_IPV4.search(text)

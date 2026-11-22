"""R19-T1 admission gate: R18 seals, G_T1_1..G_T1_7, licence separation, quotas, fail-closed ADMISSION_BLOCKED, NVIDIA supplemental-only, malformed metadata, deterministic sealed shortlist, report, CLI."""

import copy
import hashlib
import json
import shutil

import pytest

from eval import r19_t1_admit as ad

FAKE_ANCHORS = {"ruleset_version": "r9-v5.0.0", "svd_t_high": 0.9550971388816833,
                "face_t_high": 0.9867589175701141, "lip_t_high": 0.22962537594139576,
                "risk_engine_worktree_matches_head": True}


def introspect(**over):
    a = dict(FAKE_ANCHORS, **over)
    return lambda: a


def cand(cid, family="TEMPORAL_CONSISTENCY_MOTION", tier=ad.PROMOTABLE, dep=ad.LOCAL, vram=1000,
         cpu=True, video=True, **over):
    """A well-formed catalog record that passes G_T1_1..G_T1_5 unless overridden."""
    base = copy.deepcopy(next(c for c in ad.CATALOG if c["candidate_id"] == "CAND_D3_XCLIP16"))
    commercial = tier == ad.PROMOTABLE
    base.update(candidate_id=cid, detector_family=family, license_tier=tier, dependency_tier=dep,
                video_native=video, code_commercial_use=commercial,
                weights_commercial_use=commercial)
    base["hardware_feasibility"].update(estimated_vram_mb=vram, cpu_fallback_viable=cpu)
    for k, v in over.items():
        if k in ad.REQUIRED_IC:
            base["inference_contract"][k] = v
        else:
            base[k] = v
    return base


def nvidia():
    return copy.deepcopy(next(c for c in ad.CATALOG if c["candidate_id"] == "REF_NVIDIA_SVD"))


def status(audit, cid):
    return next(r for r in audit["rows"] if r["candidate_id"] == cid)


@pytest.fixture(scope="module")
def verification():
    return ad.verify_r18_seals(introspect=introspect())


@pytest.fixture(scope="module")
def shortlist(verification):
    return ad.build_shortlist(verification, ad.audit_candidates())


# --- G_T1_7: frozen R18 integrity -------------------------------------------------------------

def test_r18_seals_verify_and_keep_digest_kinds_apart(verification):
    v = verification
    assert v["G_T1_7_r18_frozen_evidence_integrity"] is True
    assert v["internal_digests"]["r18_t3_manifest_sha256"].startswith("8197e024")
    assert v["frozen_files"]["r18_t3_freeze"]["file_sha256"].startswith("7b1d7007")
    assert v["internal_digests"]["r18_t3_manifest_sha256"] != \
        v["frozen_files"]["r18_t3_freeze"]["file_sha256"]
    assert v["frozen_files"]["r18_t5_val_evaluation"]["file_sha256"].startswith("75c60b66")
    assert v["r18_t6_decision"]["verdict"] == "NO_PROMOTION"
    assert v["locked_test_status"] == {"state": "SEALED_UNSCORED", "cases_preserved": 91,
                                       "clusters_preserved": 74, "loaded_by_r19_t1": False}
    assert v["production_ruleset"] == "r9-v5.0.0"


def test_plan_reference_digest_is_recorded_not_trusted(verification):
    d = verification["plan_reference_discrepancy"]
    assert d["plan_value"] == ad.PLAN_T3_REFERENCE
    assert d["matches_manifest_sha256"] is False and d["matches_file_sha256"] is False
    assert d["shared_prefix_with_manifest_sha256"] == "8197e024"


def test_tampered_frozen_artifact_is_rejected(tmp_path):
    src = ad.REPO / ad.FROZEN["r18_t6_promotion_decision"][0]
    bad = tmp_path / "decision.json"
    bad.write_bytes(src.read_bytes() + b" ")
    with pytest.raises(ad.IntegrityError, match="r18_t6_promotion_decision: file sha256"):
        ad.verify_r18_seals(paths={"r18_t6_promotion_decision": bad}, introspect=introspect())


def test_missing_frozen_artifact_is_rejected(tmp_path):
    with pytest.raises(ad.IntegrityError, match="missing"):
        ad.verify_r18_seals(paths={"r18_t4_detector_scores": tmp_path / "absent.json"},
                            introspect=introspect())


def test_incorrect_trusted_digest_is_rejected():
    wrong = {"r18_t3_freeze": ad.PLAN_T3_REFERENCE}  # the plan's non-matching value
    with pytest.raises(ad.IntegrityError, match="r18_t3_freeze"):
        ad.verify_r18_seals(expected=wrong, introspect=introspect())


def test_bytes_must_match_the_committed_blob(tmp_path):
    # A copy that matches the pinned digest but whose committed blob differs (forged history).
    copy_path = tmp_path / "scores.json"
    shutil.copy(ad.REPO / ad.FROZEN["r18_t4_detector_scores"][0], copy_path)
    with pytest.raises(ad.IntegrityError, match="committed"):
        ad.verify_r18_seals(paths={"r18_t4_detector_scores": copy_path},
                            blob=lambda ref, rel: b"forged", introspect=introspect())


def test_altered_production_ruleset_is_rejected():
    with pytest.raises(ad.IntegrityError, match="ruleset"):
        ad.verify_r18_seals(introspect=introspect(ruleset_version="r9-v5.0.1"))


def test_t6_decision_content_checks(tmp_path):
    raw = (ad.REPO / ad.FROZEN["r18_t6_promotion_decision"][0]).read_bytes()
    d = json.loads(raw)
    d["locked_test_status"]["state"] = "SCORED"
    forged = (json.dumps(d) + "\n").encode()
    p = tmp_path / "d.json"
    p.write_bytes(forged)
    digest = hashlib.sha256(forged).hexdigest()
    with pytest.raises(ad.IntegrityError, match="LOCKED_TEST state"):
        ad.verify_r18_seals(paths={"r18_t6_promotion_decision": p},
                            expected={"r18_t6_promotion_decision": digest},
                            blob=lambda ref, rel: forged if "t6" in rel else
                            (ad.REPO / rel).read_bytes(),
                            introspect=introspect())


# --- per-candidate gates ----------------------------------------------------------------------

def test_g1_rejects_missing_code_weights_or_pins():
    for over in ({"has_public_code": False}, {"has_downloadable_weights": False},
                 {"commit_or_tag": ""}, {"weights_url_or_id": "  "}):
        trace, reasons = ad.gate_trace(cand("X", **over))
        assert trace["G_T1_1_runnable_code_weights"] is False
        assert any(r.startswith("G_T1_1") for r in reasons)


def test_g1_rejects_gated_and_unreleased_catalog_entries():
    a = ad.audit_candidates()
    for cid in ("CAND_STALL_DINOV3", "CAND_DEMAMBA_XCLIP", "CAND_RESTRAV_DINOV2"):
        assert status(a, cid)["gate_trace"]["G_T1_1_runnable_code_weights"] is False
        assert status(a, cid)["admission_status"] == ad.REJECTED


def test_g2_local_vram_limit_and_cpu_fallback():
    assert ad.gate_trace(cand("X", vram=5500, cpu=False))[0]["G_T1_2_dependency_hardware"]
    assert not ad.gate_trace(cand("X", vram=5501, cpu=False))[0]["G_T1_2_dependency_hardware"]
    assert ad.gate_trace(cand("X", vram=9000, cpu=True))[0]["G_T1_2_dependency_hardware"]


def test_g2_external_provider_never_passes():
    trace, reasons = ad.gate_trace(cand("X", dep=ad.EXTERNAL))
    assert trace["G_T1_2_dependency_hardware"] is False
    assert "EXTERNAL_PROVIDER_API" in reasons[0]


def test_cloud_gpu_quota_at_most_one():
    cat = [cand("C1", "VIT_DINO_REPRESENTATION", dep=ad.CLOUD, vram=16000, cpu=False),
           cand("C2", "TEMPORAL_CONSISTENCY_MOTION", dep=ad.CLOUD, vram=16000, cpu=False)]
    assert ad.audit_candidates(cat)["outcome"] == ad.OUTCOME_BLOCKED
    cat.append(cand("L1", "WAVELET_SPECTRAL_FORENSIC"))
    a = ad.audit_candidates(cat)
    tiers = [c["dependency_tier"] for c in a["primary"]]
    assert a["outcome"] == ad.OUTCOME_ADMITTED and tiers.count(ad.CLOUD) == 1


def test_g3_code_and_weights_licences_are_evaluated_separately():
    t, r = ad.gate_trace(cand("X", weights_commercial_use=False))
    assert t["G_T1_3_license_policy"] is False and "weights" in r[0]
    t, r = ad.gate_trace(cand("X", code_commercial_use=False))
    assert t["G_T1_3_license_policy"] is False and "code" in r[0]
    assert not ad.gate_trace(cand("X", tier=ad.UNUSABLE))[0]["G_T1_3_license_policy"]


def test_research_only_never_promotion_track_and_capped_at_one():
    cat = [cand("R1", "VIT_DINO_REPRESENTATION", tier=ad.RESEARCH),
           cand("R2", "WAVELET_SPECTRAL_FORENSIC", tier=ad.RESEARCH),
           cand("P1", "TEMPORAL_CONSISTENCY_MOTION")]
    a = ad.audit_candidates(cat)
    lic = [c["license_tier"] for c in a["primary"]]
    assert lic.count(ad.RESEARCH) == 1 and lic.count(ad.PROMOTABLE) == 1
    for cid in ("R1", "R2"):
        assert status(a, cid)["promotion_track_eligible"] is False
    assert status(a, "P1")["promotion_track_eligible"] is True


def test_at_least_one_promotable_required():
    cat = [cand("R1", "VIT_DINO_REPRESENTATION", tier=ad.RESEARCH),
           cand("R2", "WAVELET_SPECTRAL_FORENSIC", tier=ad.RESEARCH)]
    a = ad.audit_candidates(cat)
    assert a["outcome"] == ad.OUTCOME_BLOCKED and a["primary"] == []
    assert any("PROMOTABLE_COMMERCIAL" in r for r in a["blocked_reasons"])


def test_g4_face_only_detector_rejected():
    a = ad.audit_candidates()
    r = status(a, "CAND_FTCN_TT")
    assert r["gate_trace"]["G_T1_4_general_synthetic_relevance"] is False
    assert ad.gate_trace(cand("X", supports_faceless_video=False))[0][
        "G_T1_4_general_synthetic_relevance"] is False


def test_g5_continuous_deterministic_contract():
    assert not ad.gate_trace(cand("X", output_score_type="BINARY"))[0][
        "G_T1_5_deterministic_contract"]
    assert not ad.gate_trace(cand("X", supports_deterministic_eval=False))[0][
        "G_T1_5_deterministic_contract"]


# --- G_T1_6 and fail-closed behaviour ---------------------------------------------------------

def test_two_family_diversity_required():
    cat = [cand("A", "VIT_DINO_REPRESENTATION"), cand("B", "VIT_DINO_REPRESENTATION")]
    a = ad.audit_candidates(cat)
    assert a["outcome"] == ad.OUTCOME_BLOCKED
    assert any("family" in r for r in a["blocked_reasons"])


def test_shortlist_size_bounded_two_to_three():
    fams = ad.FAMILIES
    a = ad.audit_candidates([cand(f"P{i}", fams[i]) for i in range(5)])
    assert len(a["primary"]) == 3
    assert len({c["detector_family"] for c in a["primary"]}) == 3
    a = ad.audit_candidates([cand("P0", fams[0])])
    assert a["outcome"] == ad.OUTCOME_BLOCKED and a["primary"] == []


def test_admission_blocked_never_forces_a_shortlist():
    cat = [cand("P0", tier=ad.UNUSABLE), cand("P1", "VIT_DINO_REPRESENTATION")]
    a = ad.audit_candidates(cat)
    assert a["outcome"] == ad.OUTCOME_BLOCKED
    assert all(r["admission_status"] != ad.ADMITTED for r in a["rows"])
    assert any("only 1 candidate" in r for r in a["blocked_reasons"])


def test_selection_is_performance_blind_and_deterministic():
    a1 = ad.audit_candidates()
    a2 = ad.audit_candidates(list(reversed(copy.deepcopy(ad.CATALOG))))
    assert [c["candidate_id"] for c in a1["primary"]] == [c["candidate_id"] for c in a2["primary"]]
    for r in a1["rows"]:
        assert not any(k in json.dumps(r["record"]["inference_contract"]).lower()
                       for k in ("auroc", "auprc"))


def test_real_catalog_outcome_and_quotas(shortlist):
    s = shortlist["summary"]
    assert s["outcome"] == ad.OUTCOME_ADMITTED
    assert 2 <= s["admitted_primary_count"] <= 3
    assert len(s["admitted_families"]) >= 2
    assert len(s["admitted_promotable_commercial_ids"]) >= 1
    assert len(s["admitted_research_eval_only_ids"]) <= 1
    assert s["all_quotas_satisfied"] and s["G_T1_6_yagni_cap_family_diversity"]
    assert s["survey_coverage"]["satisfied"]
    assert s["survey_coverage"]["surveyed_primary_candidates"] >= 8
    assert len(s["survey_coverage"]["surveyed_families"]) >= 5


def test_admitted_candidates_pass_every_per_candidate_gate(shortlist):
    for c in shortlist["candidates"]:
        if c["admission_status"] == ad.ADMITTED:
            assert all(c["gate_trace"].values())
            assert c["dependency_tier"] != ad.EXTERNAL
            if c["license_tier"] == ad.RESEARCH:
                assert c["promotion_track_eligible"] is False


# --- NVIDIA SVD ---------------------------------------------------------------------------------

def test_nvidia_svd_is_supplemental_only(shortlist):
    n = next(c for c in shortlist["candidates"] if c["candidate_id"] == "REF_NVIDIA_SVD")
    assert n["admission_status"] == ad.SUPPLEMENTAL and n["admitted_to_t2"] is False
    assert n["promotion_track_eligible"] is False
    assert "REF_NVIDIA_SVD" not in shortlist["summary"]["admitted_primary_ids"]


def test_nvidia_never_primary_even_with_few_candidates():
    a = ad.audit_candidates([nvidia(), cand("P1")])
    assert a["outcome"] == ad.OUTCOME_BLOCKED
    assert status(a, "REF_NVIDIA_SVD")["admission_status"] == ad.SUPPLEMENTAL


# --- malformed metadata -----------------------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda c: c.pop("license_tier"),
    lambda c: c.update(license_tier="MAYBE_OK"),
    lambda c: c.update(detector_family="MAGIC"),
    lambda c: c.update(has_public_code="yes"),
    lambda c: c["hardware_feasibility"].update(estimated_vram_mb="small"),
    lambda c: c["inference_contract"].update(output_granularity="PIXEL_LEVEL"),
    lambda c: c.update(supplemental_reference=True),
])
def test_malformed_metadata_is_rejected_not_repaired(mutate):
    bad = cand("BAD", "VIT_DINO_REPRESENTATION")
    mutate(bad)
    a = ad.audit_candidates([bad, cand("P1"), cand("P2", "WAVELET_SPECTRAL_FORENSIC")])
    r = status(a, "BAD")
    assert r["admission_status"] == ad.REJECTED and r["malformed"]
    assert r["rejection_reasons"][0].startswith("MALFORMED_METADATA")
    assert "BAD" not in [c["candidate_id"] for c in a["primary"]]


def test_duplicate_candidate_ids_refused():
    with pytest.raises(ad.Refusal, match="duplicate"):
        ad.audit_candidates([cand("P1"), cand("P1", "VIT_DINO_REPRESENTATION")])


# --- serialization and sealing ----------------------------------------------------------------

def test_shortlist_seal_and_byte_identical_rebuild(verification, shortlist):
    assert shortlist["shortlist_sha256"] == ad.canonical_sha256(shortlist)
    again = ad.build_shortlist(ad.verify_r18_seals(introspect=introspect()), ad.audit_candidates())
    assert ad.dumps(again) == ad.dumps(shortlist)
    ad.verify_shortlist_seal(json.loads(ad.dumps(shortlist)))
    tampered = copy.deepcopy(shortlist)
    tampered["summary"]["admitted_primary_ids"].append("REF_NVIDIA_SVD")
    with pytest.raises(ad.Refusal, match="shortlist_sha256"):
        ad.verify_shortlist_seal(tampered)


def test_cli_freeze_twice_is_byte_identical_and_report_renders(tmp_path):
    out, rep = tmp_path / "s.json", tmp_path / "r.md"
    args = ["--out", str(out), "--shortlist", str(out), "--report-out", str(rep)]
    assert ad.main(["all", *args]) == 0
    first, report1 = out.read_bytes(), rep.read_text()
    assert ad.main(["all", *args]) == 0
    assert out.read_bytes() == first and rep.read_text() == report1
    for heading in ("## 1. R18 integrity", "## 7. Admission gates", "## 9. Rejected",
                    "## 10. R19-T2 inference interface", "## 11. Known limitations"):
        assert heading in report1
    assert "SUPPLEMENTAL_REFERENCE" in report1


def test_committed_shortlist_matches_a_fresh_build(shortlist):
    if not ad.SHORTLIST.exists():
        pytest.skip("shortlist not frozen yet")
    assert ad.SHORTLIST.read_text() == ad.dumps(shortlist)


def test_ruling_r1_waverep_rejected_corvi_admitted(shortlist):
    by_id = {c["candidate_id"]: c for c in shortlist["candidates"]}
    w = by_id["CAND_WAVEREP_DINOV2_G4"]
    assert w["admission_status"] == ad.REJECTED and w["license_tier"] == ad.UNUSABLE
    assert w["gate_trace"]["G_T1_3_license_policy"] is False
    assert any("profit-oriented" in r for r in w["rejection_reasons"])
    s = shortlist["summary"]
    assert s["admitted_primary_ids"] == ["CAND_D3_XCLIP16", "CAND_CLIPDET_LATENT10K_PLUS",
                                         "CAND_CORVI2023_RES50NODOWN"]
    assert s["admitted_research_eval_only_ids"] == []
    assert len(s["admitted_promotable_commercial_ids"]) == 3
    corvi = by_id["CAND_CORVI2023_RES50NODOWN"]
    assert corvi["hardware_feasibility"]["fits_local_rtx_a2000_6gb"] is False
    assert corvi["hardware_feasibility"]["cpu_fallback_viable"] is True
    assert shortlist["architect_rulings"]["verdict"] == "PASS WITH FIXES"


def test_corvi_dev_cpu_cost_recorded(shortlist):
    (b,) = shortlist["compute_budget"]
    assert b["candidate_id"] == "CAND_CORVI2023_RES50NODOWN" and b["device"] == "cpu"
    assert b["estimated_dev_cpu_seconds"] == 52 * 16 * 155
    assert 35 <= b["estimated_dev_cpu_hours"] <= 37


def test_ruling_r4_t2_pins_fail_closed(shortlist):
    rq = shortlist["t2_reproducibility_requirements"]
    assert sorted(rq["per_candidate"]) == sorted(shortlist["summary"]["admitted_primary_ids"])
    assert "NOT_RUNNABLE" in rq["common"] and "substitut" in rq["common"]
    for req in rq["per_candidate"].values():
        assert req["on_failure"] == ad.NOT_RUNNABLE
    d3 = rq["per_candidate"]["CAND_D3_XCLIP16"]
    assert d3["frame_selection"]["policy"] == "DETERMINISTIC_FIXED_WINDOW"
    assert d3["frame_selection"]["window_start_s"] == 0.0
    assert d3["score_orientation"]["ai_positive_score"] == "-dis_2nd_std"
    bb = rq["per_candidate"]["CAND_CLIPDET_LATENT10K_PLUS"]["weights"]["backbone"]
    assert bb["revision"] == "d979a50bf428edbb14b32c4dce7da2d49f7f46ed"
    assert len(bb["sha256"]) == 64
    assert "NOT_RUNNABLE" in shortlist["t2_inference_interface"]["ScoreResult"]["status"]


def test_admitted_candidate_without_t2_pins_is_refused(verification, monkeypatch):
    pins = dict(ad.T2_REPRODUCIBILITY)
    pins.pop("CAND_D3_XCLIP16")
    monkeypatch.setattr(ad, "T2_REPRODUCIBILITY", pins)
    with pytest.raises(ad.Refusal, match="reproducibility pins"):
        ad.build_shortlist(verification, ad.audit_candidates())


def test_downstream_rules_recorded(shortlist):
    rules = shortlist["downstream_binding_rules"]
    assert any("2-3 DEV smoke clips" in r for r in rules["R19-T2"])
    assert any("rank" in r for r in rules["R19-T2"])
    assert any("AUROC >= 0.70" in r for r in rules["R19-T3"])
    assert any("R19-HN-DEV" in r for r in rules["R19-T4"])
    assert any("LOCKED_TEST" in r for r in rules["R19-T4"])

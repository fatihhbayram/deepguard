"""R19-T4: Fix 1 eligibility, Fix 2 lineage and paired reporting, Fix 3/5 descriptor-only leakage with
nullable subject_id, Fix 4/6 sealed MECE methodology, the scoring guards and original-first sealing."""

import copy
import hashlib
import itertools
import json
from pathlib import Path

import pytest

from eval import r18_t3_freeze_split as t3
from eval import r19_t2_integrate as t2
from eval import r19_t2_mac_pilot as mp
from eval import r19_t4_expand_and_validate as m

FAKE_HOME, FAKE_REPO = "/home/tester", "/home/tester/src/deepguard"
H0 = "0" * 16


def frames(h=H0):
    return [h] * 8


def rec(sha, split, cluster=None, subject=None, origin="R19", **kw):
    return dict({"sha256": sha, "split": split, "source_cluster_id": cluster or f"c-{sha}",
                 "partition_unit_id": cluster or f"c-{sha}", "subject_id": subject,
                 "frames": frames(kw.pop("h", H0)), "origin": origin}, **kw)


def far(i):
    """A 16-hex dHash far (>10 bits) from H0 and from far(j), j != i."""
    return f"{(0xFFFF << (16 * (i % 4))) & 0xFFFFFFFFFFFFFFFF:016x}"


# --- Fix 1: capture origin vs post-processing; pre-admission eligibility ---------------------------

@pytest.mark.parametrize("origin,post,want", [
    (m.SYNTHETIC, m.NONE_STD, m.PRIMARY_BIN),
    (m.SYNTHETIC, m.CODEC, m.PRIMARY_BIN),
    (m.CAMERA, m.NONE_STD, m.PRIMARY_BIN),
    (m.CAMERA, m.CODEC, m.PRIMARY_BIN),
    (m.CAMERA, m.SIGNAL, m.PRIMARY_BIN),
    (m.CAMERA, m.BG_SEG, m.STRESS),
    (m.CAMERA, m.BEAUTY, m.STRESS),
    (m.SCREEN, m.NONE_STD, m.STRESS),
    (m.CAMERA, m.VFX, m.EXCLUDED),
    (m.CAMERA, m.INTERP, m.EXCLUDED),
    (m.MIXED, m.NONE_STD, m.EXCLUDED),
    (m.UNKNOWN, m.CODEC, m.EXCLUDED),
    (m.SCREEN, m.VFX, m.EXCLUDED),
])
def test_eligibility_separates_origin_from_post_processing(origin, post, want):
    assert m.eligibility(origin, post) == want


def test_eligibility_refuses_unknown_labels():
    with pytest.raises(m.Refusal):
        m.eligibility("CAMERA", m.NONE_STD)


def test_stress_and_excluded_never_enter_the_primary_denominator():
    rs = [{"binary_eval_eligibility": e} for e in (m.PRIMARY_BIN, m.STRESS, m.EXCLUDED)]
    assert m.primary_binary(rs) == [rs[0]]


def test_profiles_carry_the_fix1_classes():
    classes = {p: (s["post"], m.eligibility(m.CAMERA, s["post"])) for p, s in m.PROFILES.items()}
    assert classes["HN_BEAUTY_BILATERAL_FILTER"] == (m.BEAUTY, m.STRESS)
    assert classes["HN_DIAGNOSTIC_STANDIN_CENTER_ELLIPSE_BG_BLUR"] == (m.BG_SEG, m.STRESS)
    for p in ("HN_SOCIAL_RECOMPRESS_CRF34", "HN_LOW_BITRATE_400K", "HN_MOTION_DEFOCUS_BLUR",
              "HN_LOWLIGHT_SENSOR_NOISE", *m.FMT_PROFILES):
        assert classes[p][1] == m.PRIMARY_BIN
    assert m.PROFILES["HN_DIAGNOSTIC_STANDIN_CENTER_ELLIPSE_BG_BLUR"]["diagnostic_stand_in"]
    assert "NOT person segmentation" in m.STANDIN_LABEL


def test_r18_ground_truth_is_untouched():
    assert t2.sha256_file(m.FREEZE_R18) == mp.R18_T3_FILE_SHA256
    assert t2.sha256_file(m.ADJUDICATIONS) == m.ADJUDICATIONS_SHA256


# --- Fix 2: transforms, lineage, paired blocks, caveat ------------------------------------------------

def test_ffmpeg_args_trim_only_fmt_and_use_filter_complex_for_the_stand_in():
    fmt = m.ffmpeg_args("FMT_SYM_5S_24FPS_540P_CRF23", "a.mp4", "b.mp4")
    hn = m.ffmpeg_args("HN_LOW_BITRATE_400K", "a.mp4", "b.mp4")
    st = m.ffmpeg_args("HN_DIAGNOSTIC_STANDIN_CENTER_ELLIPSE_BG_BLUR", "a.mp4", "b.mp4")
    assert fmt[fmt.index("-t") + 1] == "5.0" and "-t" not in hn and "-filter_complex" in st
    assert "-an" in fmt and "-bitexact" in fmt and fmt[-1] == "b.mp4"
    assert hn[hn.index("-b:v") + 1] == "400k"


def test_derivative_jobs_follow_the_parent_rules():
    dev = [{"sha256": "a" * 64, "canonical_path": "x/a.mp4", "ground_truth": m.AI,
            "face_present": True},
           {"sha256": "b" * 64, "canonical_path": "x/b.mp4", "ground_truth": m.REAL,
            "face_present": False},
           {"sha256": "c" * 64, "canonical_path": "x/c.mp4", "ground_truth": m.REAL,
            "face_present": True}]
    jobs = m.derivative_jobs(dev)
    by = {p: {j["parent_sha256"][0] for j in jobs if j["profile_id"] == p} for p in m.PROFILES}
    for p in m.FMT_PROFILES:
        assert by[p] == {"a", "b", "c"}
    assert by["HN_SOCIAL_RECOMPRESS_CRF34"] == {"b", "c"}
    assert by["HN_BEAUTY_BILATERAL_FILTER"] == {"c"}
    assert len({j["dst"] for j in jobs}) == len(jobs)


def test_more_than_one_derivative_per_parent_is_refused():
    with pytest.raises(m.Refusal):
        m.assert_one_per_parent([{"parent_sha256": "p"}, {"parent_sha256": "p"}])
    m.assert_one_per_parent([{"parent_sha256": "p"}, {"parent_sha256": "q"}])


def _case(sha, truth, score, parent=None, profile=None, cluster=None):
    e = {"status": m.SUCCESS, "video_score": score, "unit_scores": []}
    return {"sha256": sha, "ground_truth": truth, "parent_sha256": parent,
            "transform_profile_id": profile, "source_cluster_id": cluster or f"c{sha}",
            "detectors": {m.CLIPDET: e, m.D3: e}}


def test_paired_blocks_report_real_and_ai_separately():
    originals = {"r1": _case("r1", m.REAL, -1.0), "r2": _case("r2", m.REAL, 0.9),
                 "a1": _case("a1", m.AI, 2.0), "a2": _case("a2", m.AI, 0.5)}
    der = [_case("d1", m.REAL, -0.5, "r1"), _case("d2", m.REAL, 0.2, "r2"),
           _case("d3", m.AI, 1.0, "a1"), _case("d4", m.AI, 0.1, "a2")]
    real = m.paired_block(m.paired_rows(originals, der, m.CLIPDET, m.REAL), m.CLIPDET, "REAL")
    ai = m.paired_block(m.paired_rows(originals, der, m.CLIPDET, m.AI), m.CLIPDET, "AI")
    assert real["pairs"] == 2 and real["delta"]["median"] == pytest.approx(-0.1)
    assert real["false_positives_at_t3_0fp"] == {"threshold": m.T_ZERO_FP, "original": 1,
                                                  "transformed": 0, "change": -1}
    assert ai["recall_at_t3_0fp"] == {"original": 0.5, "transformed": 0.5}
    assert ai["delta"]["max_abs"] == pytest.approx(1.0)


def test_paired_delta_auroc_is_zero_for_identical_scores():
    m0 = {f"p{i}": {"y": i % 2, "score": float(i), "cluster": f"c{i}"} for i in range(10)}
    out = m.paired_delta_auroc(m0, copy.deepcopy(m0))
    assert out["delta_auroc"] == 0.0 and out["ci"] == [0.0, 0.0]


def test_confound_caveat_is_frozen_and_reported():
    body = m.methodology_body()
    assert body["fix2_format_confound"]["caveat"] == m.CONFOUND_CAVEAT
    assert "does NOT eliminate" in m.CONFOUND_CAVEAT


# --- Fix 3 / Fix 5: descriptor-only leakage, nullable subject_id ---------------------------------------

def test_frozen_r18_descriptors_load_without_media():
    r18, adj = m.load_r18_descriptors()
    assert len(r18) == 306 and len(adj["frame_hashes"]) == 306
    assert m.subject_census(r18) == {"records": 306, "known_subject": 136, "null_subject": 170}
    assert {r["split"] for r in r18} == {m.DEV, m.VAL, m.TEST}


def test_missing_subject_key_stops_but_null_subject_is_valid():
    good = {"sha256": "a" * 64, "source_cluster_id": "c", "partition_unit_id": "u",
            "split": t3.DEV, "subject_id": None}
    fh = {"a" * 64: {"frames": frames()}}
    assert m.check_r18_schema([good], fh)[0]["subject_id"] is None
    bad = {k: v for k, v in good.items() if k != "subject_id"}
    with pytest.raises(m.Refusal, match="subject_id"):
        m.check_r18_schema([bad], fh)
    with pytest.raises(m.Refusal, match="dHash"):
        m.check_r18_schema([good], {"a" * 64: {"frames": frames()[:7]}})
    with pytest.raises(m.Refusal, match="source_cluster_id"):
        m.check_r18_schema([dict(good, source_cluster_id=None)], fh)


def test_null_subjects_never_join_but_known_subjects_must_not_cross_splits():
    rs = [rec("a", m.DEV, subject=None, h=far(0)), rec("b", m.TEST, subject=None, h=far(1))]
    assert m.identity_conflicts(rs)["subject_id"] == []
    rs = [rec("a", m.DEV, subject="Person-1"), rec("b", m.TEST, subject=" person-1 ")]
    assert m.identity_conflicts(rs)["subject_id"] == ["person-1"]
    with pytest.raises(m.Refusal):
        m.identity_conflicts([{k: v for k, v in rec("a", m.DEV).items() if k != "subject_id"}])


def test_null_subject_is_not_evidence_of_independence_perceptual_match_still_quarantines():
    r18 = [rec("t" * 64, m.TEST, origin="R18", subject=None)]
    r19 = [rec("n" * 64, m.DEV, subject=None, parent_sha256=None)]
    out = m.leakage_audit(r18, r19, {"candidates": []})
    assert out["quarantined_sha256"] == ["n" * 64] and out["status"] == "CLEAN"


def test_derivatives_get_no_exemption_even_with_a_frozen_independent_parent_pair():
    parent, test = "p" * 64, "t" * 64
    adj = {"candidates": [{"pair_id": t3.pair_id(parent, test),
                           "adjudication_state": t3.INDEPENDENT}]}
    r18 = [rec(parent, m.DEV, origin="R18", h=far(0)), rec(test, m.TEST, origin="R18")]
    der = rec("d" * 64, m.DEV, cluster=f"c-{parent}", parent_sha256=parent)
    out = m.leakage_audit(r18, [der], adj)
    assert out["quarantined_sha256"] == ["d" * 64]
    match = out["matches"][0]
    assert match["resolution"] == "UNRESOLVED_QUARANTINE_R19"
    assert match["parent_r18_t3_adjudication_info_only"] == t3.INDEPENDENT
    assert out["summary"]["cross_split_perceptual_matches_after"] == 0


def test_same_split_matches_and_far_pairs_are_admitted():
    r18 = [rec("d" * 64, m.DEV, origin="R18"), rec("t" * 64, m.TEST, origin="R18", h=far(1))]
    r19 = [rec("x" * 64, m.DEV, h=H0), rec("y" * 64, m.TEST, h=far(2))]
    out = m.leakage_audit(r18, r19, {"candidates": []})
    assert out["quarantined_sha256"] == [] and len(out["admitted"]) == 2


def test_cross_split_cluster_overlap_stops_the_freeze():
    r18 = [rec("a" * 64, m.TEST, cluster="shared", origin="R18", h=far(0))]
    r19 = [rec("b" * 64, m.DEV, cluster="shared", h=far(1))]
    with pytest.raises(m.Refusal, match="identity overlap"):
        m.leakage_audit(r18, r19, {"candidates": []})


def test_r19_record_without_subject_key_stops():
    r = {k: v for k, v in rec("a" * 64, m.DEV).items() if k != "subject_id"}
    with pytest.raises(m.Refusal, match="subject_id"):
        m.leakage_audit([], [r], {"candidates": []})


def test_only_dev_records_are_ever_marked_for_scoring():
    ok = {"records": [{"scoring_state": "TO_SCORE_DEV", "split": m.DEV,
                       "storage_root": "scoring_corpus"},
                      {"scoring_state": "SEALED_UNSCORED", "split": m.TEST,
                       "storage_root": "sealed_media"}]}
    assert len(m.dev_records(ok)) == 1
    bad = {"records": [{"scoring_state": "TO_SCORE_DEV", "split": m.VAL,
                        "storage_root": "scoring_corpus"}]}
    with pytest.raises(m.Refusal):
        m.dev_records(bad)


def test_external_groups_split_deterministically_three_one_two():
    groups = sorted({m.nfi_group(d) for d in m.NFI_PROVIDERS})
    a, b = m.assign_group_splits(groups), m.assign_group_splits(list(reversed(groups)))
    assert a == b and sorted(a.values()).count(m.DEV) == 3
    assert list(a.values()).count(m.VAL) == 1 and list(a.values()).count(m.TEST) == 2


# --- Fix 4 / Fix 6: sealed preregistered MECE methodology -----------------------------------------------

def test_repository_methodology_seal_verifies():
    assert m.verify_methodology() == json.loads(m.METHODOLOGY.read_text())["methodology_sha256"]


def test_unsealed_or_modified_methodology_is_refused(tmp_path):
    with pytest.raises(m.Refusal, match="not sealed"):
        m.verify_methodology(tmp_path / "missing.json")
    p = tmp_path / "meth.json"
    body = json.loads(m.METHODOLOGY.read_text())
    body["outcome_dimensions"]["NON_RAPIDATA_AI_OUTCOME"]["boundaries"][0]["value"] = 10
    p.write_text(json.dumps(body))
    with pytest.raises(m.Refusal, match="modified"):
        m.verify_methodology(p)
    body["methodology_sha256"] = t2.canonical_sha256(body, key="methodology_sha256")
    p.write_text(json.dumps(body))
    with pytest.raises(m.Refusal, match="differs"):
        m.verify_methodology(p)


def test_every_boundary_is_an_exploratory_heuristic_and_nothing_authorizes():
    body = m.methodology_body()
    bounds = [b for d in body["outcome_dimensions"].values() for b in d["boundaries"]]
    assert bounds and all(b["boundary_nature"] == m.EXPL for b in bounds)
    assert {b["value"] for b in bounds} >= {0.25, 0.5, 0.20, 15, 5}
    assert "automatically authorizes" in body["no_automatic_authorization"]
    for d in body["outcome_dimensions"].values():
        rules = d["rules"]
        assert [r["order"] for r in rules] == [1, 2, 3, 4]
        assert rules[0]["category"] == "INSUFFICIENT_EVIDENCE" and rules[-1]["condition"] == "else"


def _cohort(ai=72, real=83, reps=1000, low=0.9, tpr=0.6, dai=0.0, dre=0.0):
    return {"usable_ai": ai, "usable_real": real, "valid_replicates": reps, "ci_low": low,
            "tpr_le1": tpr, "median_delta_ai": dai, "median_delta_real": dre}


def _d1(gap=2.0, **k):
    return {"m0_gap": gap, "cohorts": {"M0": _cohort(), "M1": _cohort(**k), "M2": _cohort(),
                                       "M3": _cohort()}}


@pytest.mark.parametrize("x,want", [
    (_d1(ai=71), "INSUFFICIENT_EVIDENCE"),
    (_d1(real=80, low=0.4, tpr=0.0), "INSUFFICIENT_EVIDENCE"),  # rule 1 wins over rule 2
    (_d1(gap=0.0), "INSUFFICIENT_EVIDENCE"),
    (_d1(reps=0), "INSUFFICIENT_EVIDENCE"),
    (_d1(low=0.5), "DOMINATED_BY_FORMAT_CONFOUND"),
    (_d1(tpr=0.0, dai=5.0), "DOMINATED_BY_FORMAT_CONFOUND"),  # rule 2 wins over rule 3
    (_d1(tpr=0.29), "PARTIALLY_FORMAT_SENSITIVE"),
    (_d1(dre=-0.5), "PARTIALLY_FORMAT_SENSITIVE"),
    (_d1(tpr=0.31, dai=0.49), "FORMAT_ROBUST_SEPARATION"),
])
def test_dimension1_precedence(x, want):
    assert m.classify_dim1(x) == want


@pytest.mark.parametrize("x,want", [
    ({"n_ext": 60, "k_ext": 3, "ci_low": 0.9, "recall_t3_0fp": 0.5}, "INSUFFICIENT_EVIDENCE"),
    ({"n_ext": 14, "k_ext": 6, "ci_low": 0.2, "recall_t3_0fp": 0.0}, "INSUFFICIENT_EVIDENCE"),
    ({"n_ext": 20, "k_ext": 5, "ci_low": None, "recall_t3_0fp": 0.0}, "INSUFFICIENT_EVIDENCE"),
    ({"n_ext": 20, "k_ext": 5, "ci_low": 0.5, "recall_t3_0fp": 0.0}, "FAILS_ON_NON_RAPIDATA_AI"),
    ({"n_ext": 20, "k_ext": 5, "ci_low": 0.6, "recall_t3_0fp": 0.0},
     "SEPARATES_BUT_SHIFTED_OPERATING_POINT"),
    ({"n_ext": 20, "k_ext": 5, "ci_low": 0.6, "recall_t3_0fp": 0.1},
     "GENERALIZES_TO_NON_RAPIDATA_AI"),
])
def test_dimension2_precedence(x, want):
    assert m.classify_dim2(x) == want


@pytest.mark.parametrize("x,want", [
    ({"n": 0, "median": None, "max": None, "flag_rate": None}, "INSUFFICIENT_EVIDENCE"),
    ({"n": 5, "median": 0.0, "max": 2.0, "flag_rate": 0.0}, "SYSTEMATIC_FALSE_POSITIVE_DOMAIN"),
    ({"n": 5, "median": -1.0, "max": 2.0, "flag_rate": 0.2}, "SYSTEMATIC_FALSE_POSITIVE_DOMAIN"),
    ({"n": 5, "median": -1.0, "max": 0.78, "flag_rate": 0.19}, "TAIL_BREACH_ABOVE_T3_MAX_REAL"),
    ({"n": 5, "median": -1.0, "max": m.T_ZERO_FP, "flag_rate": 0.2},
     "SYSTEMATIC_FALSE_POSITIVE_DOMAIN"),
    ({"n": 5, "median": -1.0, "max": 0.5, "flag_rate": 0.0}, "BOUNDED_BELOW_T3_MAX_REAL"),
])
def test_dimension3_precedence(x, want):
    assert m.classify_dim3(x) == want


def test_dimensions_are_collectively_exhaustive_and_mutually_exclusive():
    cats = {d: [r["category"] for r in v["rules"]] for d, v in m.DIMENSIONS.items()}
    grid = itertools.product([0, 14, 20], [3, 5], [None, 0.4, 0.6], [0.0, 0.3])
    for n, k, lo, rc in grid:
        assert m.classify_dim2({"n_ext": n, "k_ext": k, "ci_low": lo, "recall_t3_0fp": rc}) in \
            cats["NON_RAPIDATA_AI_OUTCOME"]
    for n, med, mx, fr in itertools.product([0, 3], [-1.0, 0.0], [0.1, 1.0], [0.0, 0.5]):
        x = {"n": n, "median": med, "max": mx, "flag_rate": fr}
        assert m.classify_dim3(x) in cats["HARD_NEGATIVE_REAL_OUTCOME"]
    assert [c for c, _ in m.DIM1_RULES] == cats["FORMAT_CONFOUND_OUTCOME"]
    assert [c for c, _ in m.DIM2_RULES] == cats["NON_RAPIDATA_AI_OUTCOME"]
    assert [c for c, _ in m.DIM3_RULES] == cats["HARD_NEGATIVE_REAL_OUTCOME"]


def test_rollup_is_worst_case_and_empty_is_insufficient():
    assert m.rollup([]) == "INSUFFICIENT_EVIDENCE"
    assert m.rollup(["BOUNDED_BELOW_T3_MAX_REAL", "INSUFFICIENT_EVIDENCE"]) == \
        "INSUFFICIENT_EVIDENCE"
    assert m.rollup(["INSUFFICIENT_EVIDENCE", "TAIL_BREACH_ABOVE_T3_MAX_REAL",
                     "SYSTEMATIC_FALSE_POSITIVE_DOMAIN"]) == "SYSTEMATIC_FALSE_POSITIVE_DOMAIN"


@pytest.mark.parametrize("args,want", [
    (("NOT_CLEAN", "FORMAT_ROBUST_SEPARATION", "GENERALIZES_TO_NON_RAPIDATA_AI",
      ["BOUNDED_BELOW_T3_MAX_REAL"]), "INSUFFICIENT_EVIDENCE"),
    (("CLEAN", "INSUFFICIENT_EVIDENCE", "FAILS_ON_NON_RAPIDATA_AI", []), "INSUFFICIENT_EVIDENCE"),
    (("CLEAN", "FORMAT_ROBUST_SEPARATION", "GENERALIZES_TO_NON_RAPIDATA_AI",
      ["INSUFFICIENT_EVIDENCE"]), "INSUFFICIENT_EVIDENCE"),
    (("CLEAN", "DOMINATED_BY_FORMAT_CONFOUND", "INSUFFICIENT_EVIDENCE",
      ["BOUNDED_BELOW_T3_MAX_REAL"]), "CONFOUNDED_OR_NON_GENERALIZING_EVIDENCE"),
    (("CLEAN", "FORMAT_ROBUST_SEPARATION", "INSUFFICIENT_EVIDENCE",
      ["BOUNDED_BELOW_T3_MAX_REAL"]), "CAVEATED_EVIDENCE_REQUIRES_ARCHITECT_RULING"),
    (("CLEAN", "FORMAT_ROBUST_SEPARATION", "GENERALIZES_TO_NON_RAPIDATA_AI",
      ["BOUNDED_BELOW_T3_MAX_REAL", "TAIL_BREACH_ABOVE_T3_MAX_REAL"]),
     "CAVEATED_EVIDENCE_REQUIRES_ARCHITECT_RULING"),
    (("CLEAN", "FORMAT_ROBUST_SEPARATION", "GENERALIZES_TO_NON_RAPIDATA_AI",
      ["BOUNDED_BELOW_T3_MAX_REAL"]), "UNCONFOUNDED_DEV_EVIDENCE_FOR_ARCHITECT_T5_REVIEW"),
])
def test_dimension4_precedence(args, want):
    assert m.classify_dim4(*args) == want


# --- containers, smoke gate and scoring guards ----------------------------------------------------------

def test_transform_container_allows_exactly_one_writable_mount(tmp_path):
    cmd = m.rw_command("n", "_transform", ["--jobs", "j.json"], tmp_path, tmp_path / "out")
    assert sum(1 for a in cmd if a == "-v") == 4 and "--network" in cmd
    two = cmd[:cmd.index("-w")] + ["-v", f"{tmp_path}:/elsewhere"] + cmd[cmd.index("-w"):]
    with pytest.raises(m.Refusal):
        m.assert_rw_command(two)
    ro = m.ro_command("n", "_diagnose", ["--clips", "[]"], tmp_path)
    assert all(ro[i + 1].endswith(":ro") for i, a in enumerate(ro[:-1]) if a == "-v")


def test_score_dev_refuses_without_a_passing_smoke_preflight(tmp_path, monkeypatch):
    clip = tmp_path / "corpus" / "r19_t4_fmt_dev" / "a.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"x")
    sha = hashlib.sha256(b"x").hexdigest()
    freeze = {"records": [{"sha256": sha, "canonical_path": "r19_t4_fmt_dev/a.mp4", "split": m.DEV,
                           "storage_root": "scoring_corpus", "scoring_state": "TO_SCORE_DEV",
                           "cohort": "R19-FMT-DEV"}], "freeze_sha256": "f"}
    monkeypatch.setattr(m, "verify_methodology", lambda *a: "meth")
    monkeypatch.setattr(m, "load_freeze", lambda *a: freeze)
    launched = []
    for pre in (None, {"verdict": "SMOKE_PREFLIGHT_MISMATCH: x"}):
        with pytest.raises(m.Refusal, match="SMOKE_PREFLIGHT"):
            m.score_dev(lambda *a: launched.append(a), tmp_path / "work", tmp_path / "corpus",
                        tmp_path / "seals", preflight=pre)
    assert launched == []


def test_smoke_gate_requires_bit_identical_scores():
    unit = {"index": 0, "frame_or_window_span": "w", "raw_score": 0.5, "ai_positive_score": 0.5}
    ref = [{"sha256": s, "status": m.SUCCESS, "unit_scores": [unit], "video_score": 0.5}
           for s in "abc"]
    assert m.t3c.bit_identical(copy.deepcopy(ref), ref)["bit_identical"]
    moved = copy.deepcopy(ref)
    moved[1]["video_score"] = 0.5 + 1e-15
    out = m.t3c.bit_identical(moved, ref)
    assert not out["bit_identical"] and out["max_abs_diff"] > 0.0


# --- original-first sealing and lossless redaction ---------------------------------------------------------

def test_publish_seals_the_original_first_then_redacts_losslessly(tmp_path):
    payload = {"schema": "x", "note": f"{FAKE_REPO}/scripts and {FAKE_HOME}/data at 10.0.0.7",
               "records": [{"sha256": "a" * 64, "score": 0.123456789}]}
    payload["freeze_sha256"] = t2.canonical_sha256(payload, key="freeze_sha256")
    out = tmp_path / "pub.json"
    check = m.publish(m.FREEZE_NAME, payload, tmp_path / "seals", out, FAKE_HOME, FAKE_REPO)
    raw, orig = m.load_sealed(m.FREEZE_NAME, tmp_path / "seals")
    pub = json.loads(out.read_text())
    assert orig == payload and check["lossless"] and check["residual_sensitive"] == 0
    assert FAKE_HOME not in out.read_text() and "10.0.0.7" not in out.read_text()
    assert pub["records"] == payload["records"] and pub["freeze_sha256"] == orig["freeze_sha256"]
    assert oct((tmp_path / "seals").stat().st_mode)[-3:] == "700"
    assert oct((tmp_path / "seals" / m.FREEZE_NAME).stat().st_mode)[-3:] == "600"


def test_a_tampered_sealed_original_is_refused(tmp_path):
    payload = {"schema": "x"}
    payload["freeze_sha256"] = t2.canonical_sha256(payload, key="freeze_sha256")
    m.publish(m.FREEZE_NAME, payload, tmp_path, tmp_path / "pub.json", FAKE_HOME, FAKE_REPO)
    p = tmp_path / m.FREEZE_NAME
    p.chmod(0o600)
    p.write_text(p.read_text().replace('"x"', '"y"'))
    with pytest.raises(m.Refusal):
        m.load_sealed(m.FREEZE_NAME, tmp_path)

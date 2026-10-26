"""R18-T6: promotion-eligibility gate over the frozen R18-T5 VAL evidence, and R18 closure.

    PYTHONPATH=scripts python3 scripts/eval/r18_t6_promote.py verify-inputs
    PYTHONPATH=scripts python3 scripts/eval/r18_t6_promote.py evaluate-gate
    PYTHONPATH=scripts python3 scripts/eval/r18_t6_promote.py decide
    PYTHONPATH=scripts python3 scripts/eval/r18_t6_promote.py report
    PYTHONPATH=scripts python3 scripts/eval/r18_t6_promote.py all   # the four above, in order

Applies `r18_t6_implementation_plan.md` (rev 2) and decides nothing beyond it.

**Frozen inputs only.** T6 reads the R18-T3 freeze and the four R18-T5 artifacts and verifies
each against its full approved digest (plan §5; the challenger spec's by Architect ruling),
before anything else runs. A digest names
the identity that artifact already carries: the freeze's `manifest_sha256` (records sorted by
sha256, canonical JSON), the registry's and the policy's `seal.sha256` (canonical JSON without
`seal`), and the raw file bytes of the VAL evaluation and the challenger spec, which carry no
seal. Any mismatch, missing file or wrong schema stops with an IntegrityError; nothing is
written. No frozen artifact is ever written.

**No LOCKED_TEST.** T6 never calls `load_partition` and never scores, calibrates, selects or
evaluates anything. Recomputing the freeze digest hashes every record, LOCKED_TEST's included,
as an integrity check only. LOCKED_TEST counts come from the freeze's own `split_summary`.

**The gate is computed.** Each candidate's census is rebuilt from its frozen VAL per-case
outcomes and must agree with the frozen metrics. G1-G3 are then applied to that census:
    G1  observed_fp_count == 0 on decided REAL; NOT_EVALUABLE (a failure) when nothing
        REAL was decided, so abstaining is never safety (no minimum coverage invented)
    G2  end_to_end_ai_recall > 0.0 and decided_ai_tpr > 0.0
    G3  end_to_end_ai_recall > the production baseline reference recall (0.0)
No significance test, effect size or new threshold is introduced. `decide` refuses to write a
decision for an outcome the plan does not define (any candidate admitted).

**Production is read, not touched.** `r9-v5.0.0` and its thresholds are parsed from
`git show HEAD:apps/api/app/risk_engine.py` by R18-T4's `ast` introspection: no import, service,
container, database or network.
"""

import argparse
import json
import sys
from pathlib import Path

from eval import r18_t3_freeze_split as t3
from eval import r18_t4_characterize as t4
from eval import r18_t5_calibrate as t5

REPO = t4.REPO
FREEZE = t4.FREEZE
REGISTRY = t5.REGISTRY
POLICY = t5.POLICY
VAL_EVALUATION = t5.VAL_EVALUATION
SPEC = t5.SPEC
DECISION = t5.SPECS / "r18_t6_promotion_decision.json"
REPORT = REPO / "docs/ai/r18_t6_locked_evaluation_report.md"
AUTHORITY = "r18_t6_implementation_plan.md (rev 2)"

SCHEMA_DECISION = "r18-t6-promotion-decision-v1"
DECISION_TIMESTAMP = "2026-10-26T12:00:00Z"  # plan §5; never the runtime clock
GATE_NAME = "R18_VAL_PROMOTION_ELIGIBILITY_GATE"

# Inputs: name -> (default path, digest kind, schema, approved full SHA-256 from plan §5).
MANIFEST, SEAL, FILE = "manifest_sha256", "seal.sha256", "file_bytes"
INPUTS = {
    "r18_t3_freeze": (FREEZE, MANIFEST, "r18-t3-freeze-v1",
                      "8197e0243f441865c00f28ef56132c47afb155079d3cf63b80424c85981f694b"),
    "r18_t5_candidate_registry": (REGISTRY, SEAL, t5.SCHEMA_REGISTRY,
                                  "e4bdc956f302174cb84a7a7a14d5ae4b3610a640babb560e55a60be9c204d472"),
    "r18_t5_selection_policy": (POLICY, SEAL, t5.SCHEMA_POLICY,
                                "1f6ea091cc29165d0f128e604d2294e64efae562bbc924441565b8fc77e86cc2"),
    "r18_t5_val_evaluation": (VAL_EVALUATION, FILE, t5.SCHEMA_VAL_EVALUATION,
                              "75c60b6621b22c58515d76448a9cbad3c2348698caf3985ed850c72d8502215d"),
    "r18_t5_challenger_spec": (SPEC, FILE, t5.SCHEMA_SPEC,
                               "6ce9d91c88e5f922c72065a0e51a518feb4d644a1a553e53304fcaabe1f13699"),
}
EXPECTED_DIGESTS = {name: v[3] for name, v in INPUTS.items()}
# The challenger spec digest is the raw-file SHA-256 of the committed artifact (81880af), per the
# Architect ruling of 2026-10-26 that replaced the plan's unsupported `138bb67f…`.

RULESET = "r9-v5.0.0"
PRODUCTION_ANCHORS = {"SVD_T_HIGH": 0.9550971388816833, "FACE_T_HIGH": 0.9867589175701141,
                      "LIP_T_HIGH": 0.22962537594139576}
PRODUCTION_BASELINE_REFERENCE_RECALL = 0.0  # plan §3.1 G3: r9-v5.0.0 detects 0/29 VAL AI
EXPECTED_CANDIDATES = 15

GATE_DEFINITIONS = {
    "G1_safety_coverage_aware": "NOT_EVALUABLE (fails) when decided_real == 0; otherwise PASS iff "
                                "observed_val_fp_count == 0 on decided REAL controls; coverage "
                                "reported, no minimum coverage rule",
    "G2_positive_detection": "end_to_end_ai_recall > 0.0 AND decided_ai_tpr > 0.0",
    "G3_baseline_superiority": "candidate_end_to_end_ai_recall > "
                               "production_baseline_reference_recall",
}
PASSED, FAILED = "PASSED", "FAILED"
G1_NOT_EVALUABLE = "NOT_EVALUABLE"
NO_VIABLE = "NO_VIABLE_CHALLENGER_ADMITTED"
NO_PROMOTION = "NO_PROMOTION"
RETAIN = "RETAIN_PRODUCTION_UNMODIFIED"
SEALED_UNSCORED = "SEALED_UNSCORED"
LOCKED_TEST_WORDING = ("LOCKED_TEST was never used post-freeze for detector scoring, calibration, "
                       "challenger selection, or promotion evaluation.")

AI, REAL = t5.AI, t5.REAL
FLAG, INCONCLUSIVE = t5.FLAG, t5.INCONCLUSIVE
CENSUS_KEYS = ("total_real", "decided_real", "inconclusive_real", "observed_fp_count",
               "total_ai", "decided_ai", "inconclusive_ai", "tp")
RATIO_KEYS = ("real_coverage", "empirical_fpr_on_decided", "ai_coverage", "decided_ai_tpr",
              "end_to_end_ai_recall")


class IntegrityError(t5.Refusal):
    """A frozen input is missing, altered or malformed: nothing is evaluated or written."""


class Refusal(t5.Refusal):
    """A stop condition: nothing is written."""


# --- inputs -----------------------------------------------------------------------------------

def default_paths():
    return {name: v[0] for name, v in INPUTS.items()}


def load_json(path, name):
    path = Path(path)
    if not path.is_file():
        raise IntegrityError(f"{name}: missing ({path})")
    try:
        return json.loads(path.read_text())
    except ValueError as e:
        raise IntegrityError(f"{name}: not valid JSON ({e})") from None


def digest_of(kind, path, payload):
    if kind == MANIFEST:
        return t3.manifest_digest(payload.get("records") or [])
    if kind == SEAL:
        return t5.canonical_sha256(payload)
    return t4.sha256_file(path)


def verify_inputs(paths=None, expected=None):
    """{name: payload} of every frozen input, after its exact digest, schema and links verify."""
    paths, expected = paths or default_paths(), expected or EXPECTED_DIGESTS
    loaded, digests = {}, {}
    for name, (_, kind, schema, _) in INPUTS.items():
        payload = load_json(paths[name], name)
        if payload.get("schema") != schema:
            raise IntegrityError(f"{name}: schema {payload.get('schema')!r}, expected {schema!r}")
        got = digest_of(kind, paths[name], payload)
        if got != expected[name]:
            raise IntegrityError(f"{name}: {kind} {got} does not match the approved {expected[name]}")
        loaded[name], digests[name] = payload, got
    fr, reg, pol = loaded["r18_t3_freeze"], loaded["r18_t5_candidate_registry"], \
        loaded["r18_t5_selection_policy"]
    ev, spec = loaded["r18_t5_val_evaluation"], loaded["r18_t5_challenger_spec"]
    if fr.get("manifest_sha256") != digests["r18_t3_freeze"]:
        raise IntegrityError("r18_t3_freeze: recorded manifest_sha256 disagrees with its records")
    for name, p in (("r18_t5_candidate_registry", reg), ("r18_t5_selection_policy", pol)):
        if (p.get("seal") or {}).get("sha256") != digests[name]:
            raise IntegrityError(f"{name}: recorded seal disagrees with its content")
    links = [
        (reg.get("freeze", {}).get("manifest_sha256"), digests["r18_t3_freeze"], "registry -> freeze"),
        (ev.get("inputs", {}).get("candidate_registry_sha256"), digests["r18_t5_candidate_registry"],
         "evaluation -> registry"),
        (ev.get("inputs", {}).get("selection_policy_sha256"), digests["r18_t5_selection_policy"],
         "evaluation -> policy"),
        (spec.get("inputs", {}).get("val_evaluation_sha256"), digests["r18_t5_val_evaluation"],
         "spec -> evaluation"),
    ]
    for recorded, actual, what in links:
        if recorded != actual:
            raise IntegrityError(f"{what}: recorded {recorded} but the input is {actual}")
    if ev.get("partition") != t3.VAL:
        raise IntegrityError(f"r18_t5_val_evaluation: partition {ev.get('partition')!r}, not VAL")
    ids = [c["candidate_id"] for c in reg.get("candidates", [])]
    if sorted(ids) != sorted(ev.get("val", {})):
        raise IntegrityError("evaluation candidates differ from the sealed registry")
    if len(ids) != EXPECTED_CANDIDATES:
        raise IntegrityError(f"registry has {len(ids)} candidates, the plan froze {EXPECTED_CANDIDATES}")
    if spec.get("winner", {}).get("candidate_id") not in ids:
        raise IntegrityError("challenger spec winner is not a registry candidate")
    return loaded, digests


def verify_production(introspect=None):
    """The ruleset and thresholds in force, from HEAD's risk_engine source (side-effect free)."""
    a = (introspect or t4.introspect_anchors)()
    if a["ruleset_version"] != RULESET:
        raise IntegrityError(f"production ruleset is {a['ruleset_version']!r}, not {RULESET}")
    got = {name: a[name.lower()] for name in PRODUCTION_ANCHORS}
    if got != PRODUCTION_ANCHORS:
        raise IntegrityError(f"production thresholds {got} differ from {PRODUCTION_ANCHORS}")
    if not a["risk_engine_worktree_matches_head"]:
        raise IntegrityError("apps/api/app/risk_engine.py differs from HEAD in the worktree")
    return {"active_ruleset_version": RULESET, "production_anchors": got,
            "production_thresholds_modified": False}


def locked_test_summary(freeze):
    """LOCKED_TEST size from the freeze's own summary; its records are never loaded."""
    s = freeze["split_summary"][t3.LOCKED_TEST]
    return {"state": SEALED_UNSCORED, "wording": LOCKED_TEST_WORDING,
            "cases_preserved": s["total_cases"], "clusters_preserved": s["total_clusters"]}


# --- gate -------------------------------------------------------------------------------------

def ratio(k, n):
    return k / n if n else None


def census(per_case):
    """Coverage-aware counts of one candidate, rebuilt from its frozen VAL per-case outcomes."""
    c = dict.fromkeys(CENSUS_KEYS, 0)
    for row in per_case:
        gt, decided, flag = row["ground_truth"], row["outcome"] != INCONCLUSIVE, row["outcome"] == FLAG
        if gt == REAL:
            c["total_real"] += 1
            c["decided_real"] += decided
            c["inconclusive_real"] += not decided
            c["observed_fp_count"] += flag
        elif gt == AI:
            c["total_ai"] += 1
            c["decided_ai"] += decided
            c["inconclusive_ai"] += not decided
            c["tp"] += flag
        else:
            raise IntegrityError(f"per-case ground truth {gt!r} is neither AI nor REAL")
    c["real_coverage"] = ratio(c["decided_real"], c["total_real"])
    c["empirical_fpr_on_decided"] = ratio(c["observed_fp_count"], c["decided_real"])
    c["ai_coverage"] = ratio(c["decided_ai"], c["total_ai"])
    c["decided_ai_tpr"] = ratio(c["tp"], c["decided_ai"])
    c["end_to_end_ai_recall"] = ratio(c["tp"], c["total_ai"])
    return c


def candidate_census(cid, entry):
    """The census, which must agree exactly with the metrics T5 froze for the candidate."""
    c = census(entry["per_case"])
    frozen = entry["metrics"]
    bad = [k for k in CENSUS_KEYS + RATIO_KEYS if frozen.get(k) != c[k]]
    if bad:
        raise IntegrityError(f"{cid}: per-case outcomes disagree with frozen metrics on {bad}")
    return c


def gate_trace(cid, challenger, c, baseline=PRODUCTION_BASELINE_REFERENCE_RECALL):
    recall, tpr = c["end_to_end_ai_recall"] or 0.0, c["decided_ai_tpr"] or 0.0
    g1_status = (G1_NOT_EVALUABLE if c["decided_real"] == 0
                 else "PASS" if c["observed_fp_count"] == 0 else "FAIL")
    g1 = g1_status == "PASS"
    g2 = recall > 0.0 and tpr > 0.0
    g3 = recall > baseline
    return {"candidate_id": cid, "challenger_id": challenger, "census": c,
            "G1_status": g1_status, "G1_safety_coverage_aware": g1, "G2_positive_detection": g2,
            "G3_baseline_superiority": g3, "eligible": g1 and g2 and g3}


def evaluate_gate(evaluation, registry, baseline=PRODUCTION_BASELINE_REFERENCE_RECALL):
    """G1-G3 over every registry candidate, in registry order, from the frozen VAL evidence."""
    val = evaluation["val"]
    traces = []
    for cand in registry["candidates"]:
        cid = cand["candidate_id"]
        entry = val[cid]
        traces.append(gate_trace(cid, entry["challenger_id"], candidate_census(cid, entry),
                                 baseline))
    eligible = [t["candidate_id"] for t in traces if t["eligible"]]
    return {"gate_name": GATE_NAME,
            "gate_status": PASSED if eligible else FAILED,
            "gate_reason": "VIABLE_CHALLENGER_ADMITTED" if eligible else NO_VIABLE,
            "total_candidates_evaluated": len(traces),
            "eligible_candidates_count": len(eligible),
            "eligible_candidate_ids": eligible,
            "production_baseline_reference_recall": baseline,
            "criteria_definitions": GATE_DEFINITIONS,
            "gate_traces": traces}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def criterion_details(trace, frozen_metrics, baseline):
    c = trace["census"]
    ci = frozen_metrics.get("fpr_exact_binomial_95_ci")
    ci_txt = f" (exact 95% CI from T5: [{pct(ci[0])}, {pct(ci[1])}])" if ci else ""
    status = {True: "PASS", False: "FAIL"}
    return {
        "G1_safety_coverage_aware": {
            "status": trace["G1_status"],
            "detail": f"{c['observed_fp_count']} observed FP on {c['decided_real']} decided REAL "
                      f"controls{ci_txt}; real_coverage {c['decided_real']}/{c['total_real']} "
                      f"({pct(c['real_coverage'])})"},
        "G2_positive_detection": {
            "status": status[trace["G2_positive_detection"]],
            "detail": f"{c['tp']} TP / {c['total_ai']} total AI (end-to-end recall "
                      f"{pct(c['end_to_end_ai_recall'])}, decided TPR {pct(c['decided_ai_tpr'])} "
                      f"on {c['decided_ai']} decided)"},
        "G3_baseline_superiority": {
            "status": status[trace["G3_baseline_superiority"]],
            "detail": f"end-to-end recall {pct(c['end_to_end_ai_recall'])} vs production "
                      f"baseline reference recall {pct(baseline)}"},
    }


def gate_reason(gate, winner):
    by_id = {t["candidate_id"]: t for t in gate["gate_traces"]}
    w = by_id[winner]["census"]
    positive = [t for t in gate["gate_traces"] if t["census"]["tp"] > 0]
    pos_txt = "; ".join(f"{t['candidate_id']}: {t['census']['tp']} TP / "
                        f"{t['census']['observed_fp_count']} FP" for t in positive)
    return (f"Mechanical winner {winner} achieved {w['tp']} TP / {w['total_ai']} total AI "
            f"(end-to-end recall {pct(w['end_to_end_ai_recall'])}) on VAL. Every candidate with "
            f"non-zero recall produced observed false positives on decided REAL controls "
            f"({pos_txt or 'none'}).")


# --- decision ---------------------------------------------------------------------------------

def build_decision(loaded, digests, gate, production):
    if gate["gate_status"] != FAILED or gate["eligible_candidates_count"]:
        raise Refusal(f"{gate['eligible_candidates_count']} candidate(s) admitted "
                      f"({gate['eligible_candidate_ids']}); the approved plan defines no T6 "
                      "decision for an admitted challenger. Stop for the Architect.")
    if gate["total_candidates_evaluated"] != EXPECTED_CANDIDATES:
        raise Refusal(f"{gate['total_candidates_evaluated']} candidates evaluated, "
                      f"expected {EXPECTED_CANDIDATES}")
    winner = loaded["r18_t5_challenger_spec"]["winner"]["candidate_id"]
    frozen = loaded["r18_t5_val_evaluation"]["val"][winner]["metrics"]
    trace = next(t for t in gate["gate_traces"] if t["candidate_id"] == winner)
    gate_block = dict(gate, evaluated_challenger=winner,
                      criteria_evaluations=criterion_details(
                          trace, frozen, gate["production_baseline_reference_recall"]),
                      reason=gate_reason(gate, winner))
    return {
        "$schema": SCHEMA_DECISION,
        "authority": AUTHORITY,
        "decision_timestamp": DECISION_TIMESTAMP,
        "phase": "R18",
        "task": "R18-T6",
        "production_status": production,
        "input_verifications": {f"{name}_sha256": digests[name] for name in INPUTS},
        "input_digest_kinds": {name: INPUTS[name][1] for name in INPUTS},
        "mechanical_winner": {"candidate_id": winner, "source": "r18_t5_challenger_spec.winner",
                              "eligible": trace["eligible"]},
        "promotion_eligibility_gate": gate_block,
        "locked_test_status": locked_test_summary(loaded["r18_t3_freeze"]),
        "promotion_decision": {"verdict": NO_PROMOTION, "action": RETAIN,
                               "ruleset_in_force": production["active_ruleset_version"]},
        "summary": (
            "R18 characterised and calibrated the local detectors on an expanded 306-clip corpus. "
            "SVD was externally blocked by NVIDIA quota exhaustion and was not part of any "
            "challenger. No candidate achieved non-zero VAL AI recall without observed false "
            "positives on decided REAL controls. The Promotion Eligibility Gate failed, LOCKED_TEST "
            f"stays {SEALED_UNSCORED}, and the verdict is NO PROMOTION. Production ruleset "
            f"{production['active_ruleset_version']} remains in force unchanged."),
    }


# --- report -----------------------------------------------------------------------------------

def trace_table(gate):
    yn = {True: "PASS", False: "FAIL"}
    rows = ["| Candidate | REAL decided/total (cov.) | FP | FPR on decided | AI decided/total "
            "(cov.) | TP | decided TPR | E2E recall | G1 | G2 | G3 | Eligible |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in gate["gate_traces"]:
        c = t["census"]
        rows.append(
            f"| `{t['candidate_id']}` | {c['decided_real']}/{c['total_real']} "
            f"({pct(c['real_coverage'])}) | {c['observed_fp_count']} | "
            f"{pct(c['empirical_fpr_on_decided'])} | {c['decided_ai']}/{c['total_ai']} "
            f"({pct(c['ai_coverage'])}) | {c['tp']} | {pct(c['decided_ai_tpr'])} | "
            f"{pct(c['end_to_end_ai_recall'])} | {t['G1_status']} | "
            f"{yn[t['G2_positive_detection']]} | {yn[t['G3_baseline_superiority']]} | "
            f"{'YES' if t['eligible'] else 'no'} |")
    return "\n".join(rows)


def render_report(d):
    g, lt, pd, ps = (d["promotion_eligibility_gate"], d["locked_test_status"],
                     d["promotion_decision"], d["production_status"])
    traces = g["gate_traces"]
    g1_only = [t["candidate_id"] for t in traces if t["G1_safety_coverage_aware"]]
    pos = [t for t in traces if t["census"]["tp"] > 0]
    both = [t["candidate_id"] for t in traces
            if not t["G1_safety_coverage_aware"] and not t["G2_positive_detection"]]
    hashes = "\n".join(f"| `{k[:-7]}` | {d['input_digest_kinds'][k[:-7]]} | `{v}` |"
                       for k, v in d["input_verifications"].items())
    anchors = ", ".join(f"`{k} = {v}`" for k, v in ps["production_anchors"].items())
    winner = d["mechanical_winner"]["candidate_id"]
    ce = g["criteria_evaluations"]
    pos_txt = "; ".join(f"`{t['candidate_id']}` {t['census']['tp']}/{t['census']['total_ai']} TP "
                        f"at {t['census']['observed_fp_count']}/{t['census']['decided_real']} FP "
                        f"({pct(t['census']['empirical_fpr_on_decided'])})" for t in pos)
    return f"""# R18-T6 — Promotion-Eligibility Evaluation & R18 Phase Closure

Generated by `scripts/eval/r18_t6_promote.py report` from `scripts/eval/specs/r18_t6_promotion_decision.json`.
Authority: {d['authority']}. Decision timestamp: `{d['decision_timestamp']}`.

## 1. Executive summary

- **R18 verdict: `{pd['verdict']}`** — action `{pd['action']}`.
- **Production remains `{pd['ruleset_in_force']}`**; thresholds unchanged ({anchors}).
- **Gate: `{g['gate_status']}` — `{g['gate_reason']}`.** {g['total_candidates_evaluated']} frozen candidates evaluated, {g['eligible_candidates_count']} eligible.
- **LOCKED_TEST: `{lt['state']}`** ({lt['cases_preserved']} cases, {lt['clusters_preserved']} source clusters). {lt['wording']}

R18-T6 ran no detector, scored nothing and fitted nothing. It applied the pre-registered gate to the frozen R18-T5 VAL evidence and recorded the outcome.

## 2. Verified inputs

| Artifact | Digest kind | SHA-256 |
|---|---|---|
{hashes}

Every digest matched its full approved value (plan §5; the challenger spec's raw-file digest by the Architect ruling of 2026-10-26, replacing the plan's unsupported `138bb67f…`); the cross-links (registry → freeze, evaluation → registry/policy, spec → evaluation) also verified.

## 3. Promotion Eligibility Gate

- **G1 — safety (coverage-aware):** {g['criteria_definitions']['G1_safety_coverage_aware']}.
- **G2 — positive detection:** {g['criteria_definitions']['G2_positive_detection']}.
- **G3 — baseline superiority:** {g['criteria_definitions']['G3_baseline_superiority']} (production reference recall {pct(g['production_baseline_reference_recall'])}).

No significance test, effect size, minimum coverage or new threshold was introduced. Each census below was rebuilt from the frozen per-case VAL outcomes and matched the frozen T5 metrics exactly.

{trace_table(g)}

**Mechanical winner `{winner}`:** G1 {ce['G1_safety_coverage_aware']['status']} — {ce['G1_safety_coverage_aware']['detail']}. G2 {ce['G2_positive_detection']['status']} — {ce['G2_positive_detection']['detail']}. G3 {ce['G3_baseline_superiority']['status']} — {ce['G3_baseline_superiority']['detail']}.

- G1 passes for {len(g1_only)} candidates ({', '.join(f'`{c}`' for c in g1_only)}); every one of them has 0 TP and fails G2 and G3.
- Positive recall exists only for {pos_txt}; both fail G1.
- {len(both)} candidates fail G1 and G2 together (FP > 0 and 0 TP).

{g['reason']}

## 4. Evidence chain

- **T1 — inventory:** read-only catalogue of the existing corpus; 55 verified ∧ inspectable baseline cases (30 AI, 25 REAL).
- **T2 — sourcing:** 306 verified cases (145 AI / 161 REAL) across 242 source clusters from primary provenance.
- **T3 — freeze:** `r18_eval_v1`, DEV 155 / VAL 60 / LOCKED_TEST 91; zero SHA/cluster/known-subject overlap and all cross-split dHash candidates adjudicated independent. LOCKED_TEST is cluster- and subject-isolated but not collection/publisher-independent.
- **T4 — characterisation (DEV):** B7 AUROC 0.841 (face-present 0.895, faceless at chance); LipForensics AUROC 0.959 on low coverage (9/72 AI scored); SVD not characterised — NVIDIA build quota `RESOURCE_EXHAUSTED` (4/155 scores).
- **T5 — challengers:** 15 candidates sealed on DEV before VAL was opened, then validated once on VAL and ranked mechanically. Every 0-FP candidate had 0 TP; the only positive-recall candidates had 7–12 REAL FP of 28.
- **T6 — this task:** gate `{g['gate_status']}`, LOCKED_TEST `{lt['state']}`, `{pd['verdict']}`.

## 5. Interpretation (what the evidence does and does not say)

- B7 is **not** shown to be useless: it discriminated on DEV, especially on face-present media. What failed is the transfer of a DEV operating point to VAL — on VAL the highest B7 REAL score (0.903) exceeded the highest B7 AI score (0.808).
- LipForensics is **not** shown to be useless: it had strong nominal DEV discrimination, but only 4 VAL AI clips were scorable, so VAL carries no promotion evidence either way.
- 0 observed FP on 28 decided REAL controls does **not** prove a true FPR ≤ 1 %; the exact 95 % upper bound is about 12.3 %.
- SVD did **not** fail discrimination; it was not measured, because an external provider quota blocked it.
- LOCKED_TEST **was** handled before the freeze (R18-T3 split construction and leakage audits). The invariant is that no post-freeze detector or model evaluation touched it.

## 6. Root causes and lessons

- **Discrimination limits:** on VAL the B7 REAL and AI scores overlap, and no evaluated B7 operating point or aggregation reached non-zero AI recall without REAL false positives.
- **Calibration non-generalisation:** Platt and isotonic maps fitted on DEV lifted AI recall on VAL only by also flagging 7 and 12 of 28 REAL controls.
- **Coverage limits:** B7 decides 14/29 VAL AI clips (face detector abstains on the rest); LipForensics 4/29. Combining them (C4) cannot decide what neither can see.
- **External provider limit:** the NVIDIA quota stopped SVD characterisation. This is an availability failure, not a model result, and is kept separate from the three above.

## 7. LOCKED_TEST preservation

`load_partition` is never called by T6 tooling; no LOCKED_TEST media was read, scored, calibrated against, used in selection or used in promotion evaluation. Because no challenger was admitted, scoring LOCKED_TEST would only spend a non-renewable blind set to confirm a known 0 % recall. It remains `{lt['state']}` for a future detector or challenger (e.g. once SVD characterisation is possible).

## 8. Phase rule compliance

- Rule 1 (production isolation): no change to `apps/*`, DB, Compose, ruleset or thresholds; `{ps['active_ruleset_version']}` stays, `production_thresholds_modified = {str(ps['production_thresholds_modified']).lower()}`.
- Rules 2–6 (sourcing, ground truth, target, coverage, leakage): satisfied by T1–T3; T6 changes no dataset.
- Rule 7 (characterise before calibrating): T4 before T5.
- Rule 8 (temporal aggregation): evaluated offline in T5 (C2).
- Rule 9 (locked evaluation discipline): thresholds, calibrations, aggregations and the selection policy were sealed before VAL; the G1–G3 gate is defined in the approved T6 plan, which was written after the VAL results were known, and contains no tuned value; LOCKED_TEST was not viewed.
- Rule 10 (minimum change): T6 adds one read-only tool, its tests, one decision record and this report.
"""


# --- subcommands ------------------------------------------------------------------------------

def paths_of(args):
    return {"r18_t3_freeze": args.freeze, "r18_t5_candidate_registry": args.registry,
            "r18_t5_selection_policy": args.policy, "r18_t5_val_evaluation": args.evaluation,
            "r18_t5_challenger_spec": args.spec}


def run(args, expected=None, introspect=None):
    loaded, digests = verify_inputs(paths_of(args), expected)
    production = verify_production(introspect)
    gate = evaluate_gate(loaded["r18_t5_val_evaluation"], loaded["r18_t5_candidate_registry"])
    return loaded, digests, gate, production


def cmd_verify_inputs(args):
    _, digests = verify_inputs(paths_of(args))
    production = verify_production()
    for name, d in digests.items():
        print(f"OK {name} {INPUTS[name][1]} {d}")
    print(f"OK production {production['active_ruleset_version']} {production['production_anchors']}")


def cmd_evaluate_gate(args):
    _, _, gate, _ = run(args)
    for t in gate["gate_traces"]:
        c = t["census"]
        print(f"{t['candidate_id']:<26} FP {c['observed_fp_count']}/{c['decided_real']} "
              f"TP {c['tp']}/{c['total_ai']} G1 {t['G1_status']} "
              f"G2 {t['G2_positive_detection']} G3 {t['G3_baseline_superiority']} "
              f"eligible {t['eligible']}")
    print(f"{gate['gate_status']} {gate['gate_reason']} "
          f"({gate['eligible_candidates_count']}/{gate['total_candidates_evaluated']} eligible)")


def cmd_decide(args):
    decision = build_decision(*run(args))
    t4.write_json(args.out, decision)
    print(f"wrote {args.out}: {decision['promotion_decision']['verdict']}")


def cmd_report(args):
    decision = load_json(args.decision, "r18_t6_promotion_decision")
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(render_report(decision))
    print(f"wrote {args.report_out}")


def cmd_all(args):
    cmd_verify_inputs(args)
    cmd_evaluate_gate(args)
    cmd_decide(args)
    args.decision = args.out
    cmd_report(args)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, func in (("verify-inputs", cmd_verify_inputs), ("evaluate-gate", cmd_evaluate_gate),
                       ("decide", cmd_decide), ("report", cmd_report), ("all", cmd_all)):
        s = sub.add_parser(name)
        s.add_argument("--freeze", default=str(FREEZE))
        s.add_argument("--registry", default=str(REGISTRY))
        s.add_argument("--policy", default=str(POLICY))
        s.add_argument("--evaluation", default=str(VAL_EVALUATION))
        s.add_argument("--spec", default=str(SPEC))
        s.add_argument("--out", default=str(DECISION))
        s.add_argument("--decision", default=str(DECISION))
        s.add_argument("--report-out", default=str(REPORT))
        s.set_defaults(func=func)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())

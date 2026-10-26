"""R18-T5: temporal aggregation and calibration challengers for B7 and LipForensics (DEV fit, VAL selection).

    # DEV phase (pure functions of the R18-T4 DEV scores file)
    PYTHONPATH=scripts python3 scripts/eval/r18_t5_calibrate.py aggregate-dev
    PYTHONPATH=scripts python3 scripts/eval/r18_t5_calibrate.py calibrate-dev
    PYTHONPATH=scripts python3 scripts/eval/r18_t5_calibrate.py freeze-policy
    PYTHONPATH=scripts python3 scripts/eval/r18_t5_calibrate.py freeze-candidates
    # ---- VAL boundary: everything below refuses to run unless both seals verify ----
    PYTHONPATH=scripts setsid nohup python3 scripts/eval/r18_t5_calibrate.py score-val \
        --work ~/deepguard-r18-t5-work > ~/deepguard-r18-t5-work/score.log 2>&1 &
    PYTHONPATH=scripts python3 scripts/eval/r18_t5_calibrate.py validate-val
    PYTHONPATH=scripts python3 scripts/eval/r18_t5_calibrate.py select-winner
    PYTHONPATH=scripts python3 scripts/eval/r18_t5_calibrate.py report

Applies `r18_t5_implementation_plan.md` (rev 5) and decides nothing beyond it.

**Partitions.** `load_partition` accepts DEV and VAL only and refuses anything else before the
freeze is opened; LOCKED_TEST case records are never loaded, scored or summarised. Partition
counts are read from the freeze's own summary, never written down here.

**The VAL boundary.** The candidate registry and the selection policy are sealed with a canonical
SHA-256 on DEV. `score-val` refuses to start unless both seals verify, and records the seals it
saw; `validate-val` and `select-winner` refuse a registry, policy or VAL scores file whose seals
disagree. Once any VAL evidence exists, `freeze-policy` and `freeze-candidates` refuse to write
anything that differs from what is sealed (no post-hoc mutation).

**No SVD.** Only `face_manipulation` (B7) and `lip_forensics` are aggregated, calibrated, scored
or combined. SVD_T_HIGH is read by R18-T4's anchor introspection and never used.

**Status is the only runtime input.** A candidate's decision is a function of the detectors'
execution statuses and evidence alone (`decide` never sees the case's annotations). A detector
that did not return SUCCESS contributes nothing: when no component of a candidate succeeded the
outcome is INCONCLUSIVE / NO_APPLICABLE_LOCAL_SIGNAL, never a negative clearance.
"""

import argparse
import hashlib
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import beta

from eval import r18_t3_freeze_split as t3
from eval import r18_t4_characterize as t4

REPO = t4.REPO
FREEZE = t4.FREEZE
BASELINES = t4.BASELINES
SPECS = REPO / "scripts/eval/specs"
DEV_SCORES = t4.SCORES
AGGREGATION = BASELINES / "r18_t5_aggregation_results.json"
CALIBRATION = BASELINES / "r18_t5_calibration_results.json"
VAL_SCORES = BASELINES / "r18_t5_val_scores.json"
VAL_EVALUATION = BASELINES / "r18_t5_val_evaluation.json"
POLICY = SPECS / "r18_t5_selection_policy.json"
REGISTRY = SPECS / "r18_t5_candidate_registry.json"
SPEC = SPECS / "r18_t5_challenger_spec.json"
REPORT = REPO / "docs/ai/r18_t5_calibration_report.md"
WORK = Path.home() / "deepguard-r18-t5-work"
CORPUS = t4.CORPUS
AUTHORITY = "r18_t5_implementation_plan.md (rev 5)"
PURPOSE = "R18-T5"
ALLOWED_SPLITS = (t3.DEV, t3.VAL)

SCHEMA_AGGREGATION = "r18-t5-aggregation-results-1"
SCHEMA_CALIBRATION = "r18-t5-calibration-results-1"
SCHEMA_POLICY = "r18-t5-selection-policy-1"
SCHEMA_REGISTRY = "r18-t5-candidate-registry-1"
SCHEMA_VAL_SCORES = "r18-t5-val-scores-1"
SCHEMA_VAL_EVALUATION = "r18-t5-val-evaluation-1"
SCHEMA_SPEC = "r18-t5-challenger-spec-1"

FACE, LIP = t4.FACE, t4.LIP
LOCAL_DETECTORS = (FACE, LIP)
SUCCESS, ABSTAINED, FAILED = t4.SUCCESS, t4.ABSTAINED, t4.FAILED
AI, REAL = t4.AI, t4.REAL

# Evidence each aggregation reads, and the persisted cap past which the list would be truncated.
EVIDENCE_KEY = {FACE: "frame_probabilities", LIP: "window_logits"}
EVIDENCE_COUNT = {FACE: "frames_scored", LIP: "windows_scored"}
EVIDENCE_CAP = {FACE: 64, LIP: 32}  # MAX_PERSISTED_FRAME_SCORES / MAX_PERSISTED_WINDOW_LOGITS

FLAG = "FLAG"
NO_SIGNAL = "NO_CALIBRATED_MANIPULATION_SIGNAL"
INCONCLUSIVE = "INCONCLUSIVE / NO_APPLICABLE_LOCAL_SIGNAL"
OUTCOMES = (FLAG, NO_SIGNAL, INCONCLUSIVE)

IDENTITY, PLATT, ISOTONIC = "IDENTITY", "PLATT", "ISOTONIC"
CALIBRATIONS = (IDENTITY, PLATT, ISOTONIC)
ECE_BINS = 10
CI_LEVEL = 0.95
TARGET_FPRS = t4.TARGET_FPRS
LOW_SUPPORT = "EXPLORATORY_LOW_SUPPORT"


class Refusal(t4.Refusal):
    """A stop condition: nothing is written."""


class PartitionViolationError(Exception):
    """T5 tooling asked for a split other than DEV or VAL."""


# --- partitions -------------------------------------------------------------------------------

def load_partition(split, freeze_path=FREEZE):
    """Records of DEV or VAL from an intact freeze. Anything else is refused before opening."""
    if split not in ALLOWED_SPLITS:
        raise PartitionViolationError(
            f"R18-T5 may load only DEV and VAL; {split!r} is reserved (LOCKED_TEST -> R18-T6)")
    records = t3.load_partition(freeze_path, split, purpose=PURPOSE)
    if any(r["split"] != split for r in records):
        raise PartitionViolationError(f"load_partition returned a record outside {split}")
    return records


def partition_metadata(freeze_path=FREEZE):
    """Per-split counts from the freeze's own aggregate summary (no LOCKED_TEST case record)."""
    freeze = json.loads(Path(freeze_path).read_text())
    problems = t3.verify_freeze(freeze)
    if problems:
        raise Refusal(f"freeze failed verification: {problems}")
    keys = ("total_cases", "ai_cases", "real_cases", "total_clusters", "face_present_count")
    return {s: {k: freeze["split_summary"][s][k] for k in keys} for s in t3.SPLITS}


def check_cases_match(cases, records, split):
    """A scores file must cover exactly one frozen split, with its ground truth unchanged."""
    if {c["sha256"] for c in cases} != {r["sha256"] for r in records}:
        raise Refusal(f"scores do not cover exactly the frozen {split} partition")
    frozen = {r["sha256"]: r for r in records}
    for c in cases:
        r = frozen[c["sha256"]]
        if any(c[k] != r[k] for k in ("ground_truth", "source_cluster_id")):
            raise Refusal(f"case {c['sha256'][:12]} disagrees with the frozen {split} record")
        for d in LOCAL_DETECTORS:
            e = c["detectors"][d]
            if (e["status"] == SUCCESS) != (e.get("score") is not None):
                raise Refusal(f"{c['sha256'][:12]}/{d}: a score without SUCCESS (or vice versa)")


def load_dev_cases(scores_path=DEV_SCORES, freeze_path=FREEZE):
    scores = json.loads(Path(scores_path).read_text())
    if scores.get("schema") != t4.SCHEMA_SCORES or scores.get("partition") != t3.DEV:
        raise Refusal("not the R18-T4 DEV scores file")
    cases = sorted(scores["cases"], key=lambda c: c["sha256"])
    check_cases_match(cases, load_partition(t3.DEV, freeze_path), t3.DEV)
    return cases, file_digest(scores_path)


def load_val_cases(scores_path=VAL_SCORES, freeze_path=FREEZE):
    scores = json.loads(Path(scores_path).read_text())
    if scores.get("schema") != SCHEMA_VAL_SCORES or scores.get("partition") != t3.VAL:
        raise Refusal("not an R18-T5 VAL scores file")
    cases = sorted(scores["cases"], key=lambda c: c["sha256"])
    check_cases_match(cases, load_partition(t3.VAL, freeze_path), t3.VAL)
    return scores, cases


# --- io and seals -----------------------------------------------------------------------------

dumps, write_json = t4.dumps, t4.write_json


def file_digest(path):
    return t4.sha256_file(path)


def canonical_sha256(payload):
    """SHA-256 of the payload without its `seal`, as JSON with sorted keys and (',', ':')."""
    body = {k: v for k, v in payload.items() if k != "seal"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def seal(payload):
    out = {k: v for k, v in payload.items() if k != "seal"}
    out["seal"] = {"algorithm": "sha256",
                   "canonicalization": "JSON of every top-level key except 'seal', sort_keys, "
                                       "separators (',', ':'), UTF-8",
                   "sha256": canonical_sha256(out)}
    return out


def verify_seal(payload, what):
    s = payload.get("seal") or {}
    if s.get("sha256") != canonical_sha256(payload):
        raise Refusal(f"{what} seal does not verify (content changed after sealing)")
    return s["sha256"]


def load_sealed(path, schema, what):
    if not Path(path).exists():
        raise Refusal(f"{what} is not sealed yet ({path} missing)")
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != schema:
        raise Refusal(f"{path} is not an {schema} file")
    return payload, verify_seal(payload, what)


def val_evidence_exists(work=WORK, val_scores=VAL_SCORES):
    """True once anything about VAL has been produced: the boundary has been crossed."""
    return Path(val_scores).exists() or any(Path(work).glob("*.jsonl"))


def write_frozen(path, payload, crossed):
    """Write a sealed spec; after the VAL boundary only a byte-identical rewrite is allowed."""
    if crossed and Path(path).exists() and Path(path).read_text() != dumps(payload):
        raise Refusal(f"{Path(path).name}: VAL evidence exists, refusing to change a sealed "
                      "spec (S5: no post-hoc mutation)")
    if crossed and not Path(path).exists():
        raise Refusal(f"{Path(path).name}: VAL evidence exists but nothing was sealed before it "
                      "(S4)")
    write_json(path, payload)


# --- aggregations -----------------------------------------------------------------------------

def sigmoid(z):
    return expit(np.asarray(z, float))


def top_k_mean(values, k):
    """Mean of the k highest values (all of them when fewer than k exist)."""
    v = np.sort(np.asarray(values, float))[::-1]
    return float(v[:min(k, len(v))].mean())


def top_fraction_mean(values, fraction):
    """Mean of the ceil(fraction * n) highest values, at least one."""
    n = len(values)
    return top_k_mean(values, max(1, math.ceil(fraction * n - 1e-12)))


def consecutive_high(values, m=2):
    """max_t min(p_t, ..., p_{t+m-1}) over temporally ordered values; min(values) when n < m."""
    v = np.asarray(values, float)
    if len(v) < m:
        return float(v.min())
    return float(max(v[t:t + m].min() for t in range(len(v) - m + 1)))


B7_AGGREGATIONS = {
    "mean": lambda p: float(np.mean(p)),
    "median": lambda p: float(np.median(p)),
    "max": lambda p: float(np.max(p)),
    "top_k_mean_k2": lambda p: top_k_mean(p, 2),
    "top_k_mean_k3": lambda p: top_k_mean(p, 3),
    "top_k_mean_top25pct": lambda p: top_fraction_mean(p, 0.25),
    "p90": lambda p: float(np.percentile(np.asarray(p, float), 90)),
    "consecutive_high_m2": lambda p: consecutive_high(p, 2),
}
LIP_AGGREGATIONS = {
    "sigmoid_mean_logit": lambda z: float(sigmoid(np.mean(np.asarray(z, float)))),
    "mean_sigmoid": lambda z: float(np.mean(sigmoid(z))),
    "max_sigmoid": lambda z: float(np.max(sigmoid(z))),
    "top_k_mean_sigmoid_k2": lambda z: top_k_mean(sigmoid(z), 2),
}
AGGREGATIONS = {FACE: B7_AGGREGATIONS, LIP: LIP_AGGREGATIONS}
PRODUCTION_AGGREGATION = {FACE: "mean", LIP: "sigmoid_mean_logit"}
AGGREGATION_DEFINITIONS = {
    "mean": "mean(p) over B7 frame probabilities (production clip score)",
    "median": "median(p)",
    "max": "max(p)",
    "top_k_mean_k2": "mean of the 2 highest p (all when fewer)",
    "top_k_mean_k3": "mean of the 3 highest p (all when fewer)",
    "top_k_mean_top25pct": "mean of the ceil(0.25 n) highest p, at least 1",
    "p90": "numpy percentile(p, 90), linear interpolation",
    "consecutive_high_m2": "max_t min(p_t, p_t+1) over frame order; min(p) when n < 2",
    "sigmoid_mean_logit": "sigmoid(mean(z)) over Lip window logits (production clip score)",
    "mean_sigmoid": "mean(sigmoid(z))",
    "max_sigmoid": "max(sigmoid(z))",
    "top_k_mean_sigmoid_k2": "mean of the 2 highest sigmoid(z) (all when fewer)",
}


def evidence_values(entry, detector):
    """The full per-frame / per-window evidence of one SUCCESS entry; refuses a truncated list."""
    ev = entry.get("evidence") or {}
    values = ev.get(EVIDENCE_KEY[detector])
    if not values:
        raise Refusal(f"{detector}: SUCCESS without {EVIDENCE_KEY[detector]}")
    n = ev.get(EVIDENCE_COUNT[detector])
    if n is not None and n != len(values):
        raise Refusal(f"{detector}: {EVIDENCE_COUNT[detector]}={n} but {len(values)} persisted "
                      "(truncated evidence cannot be re-aggregated)")
    return [float(v) for v in values]


def aggregated_score(entry, detector, aggregation):
    """The clip score of one detector entry under one aggregation; None unless SUCCESS."""
    if entry is None or entry.get("status") != SUCCESS:
        return None
    return AGGREGATIONS[detector][aggregation](evidence_values(entry, detector))


def aggregation_rows(cases, detector, aggregation):
    rows = []
    for c in cases:
        s = aggregated_score(c["detectors"].get(detector), detector, aggregation)
        if s is not None:
            rows.append({"sha256": c["sha256"], "y": int(c["ground_truth"] == AI), "score": s,
                         "cluster": c["source_cluster_id"]})
    return rows


def split_scores(rows):
    return ([r["score"] for r in rows if r["y"] == 1], [r["score"] for r in rows if r["y"] == 0])


def aggregate(cases):
    out = {}
    for d in LOCAL_DETECTORS:
        out[d] = {}
        for name in AGGREGATIONS[d]:
            rows = aggregation_rows(cases, d, name)
            ai, real = split_scores(rows)
            entry = {"definition": AGGREGATION_DEFINITIONS[name],
                     "production_aggregation": name == PRODUCTION_AGGREGATION[d],
                     "usable_ai": len(ai), "usable_real": len(real),
                     "distribution": t4.separation(ai, real),
                     "discrimination": t4.discrimination(rows, d),
                     "fixed_fpr_operating_points": [t4.fixed_fpr_point(ai, real, a)
                                                    for a in TARGET_FPRS]}
            if name == PRODUCTION_AGGREGATION[d]:
                diffs = [abs(aggregated_score(c["detectors"][d], d, name) - c["detectors"][d]["score"])
                         for c in cases if c["detectors"][d]["status"] == SUCCESS]
                entry["max_abs_diff_vs_reported_score"] = float(max(diffs))
            out[d][name] = entry
    return out


# --- calibration ------------------------------------------------------------------------------

def fit_platt(scores, labels, max_iter=200, tol=1e-12):
    """Platt (1999) scaling p = 1 / (1 + exp(A s + B)) by Newton on smoothed targets."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

    def nll(a, b):
        f = a * s + b
        return float(np.sum(np.logaddexp(0, f) - (1 - t) * f))

    a, b = 0.0, math.log((n_neg + 1) / (n_pos + 1))
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        f = a * s + b
        p = 1 / (1 + np.exp(f))
        g = np.array([np.sum((t - p) * s), np.sum(t - p)])
        if np.max(np.abs(g)) < tol:
            converged = True
            break
        w = p * (1 - p) + 1e-12
        h = np.array([[np.sum(w * s * s), np.sum(w * s)], [np.sum(w * s), np.sum(w)]])
        step = np.linalg.solve(h, g)
        cur, lam = nll(a, b), 1.0
        while lam > 1e-10 and nll(a - lam * step[0], b - lam * step[1]) > cur + 1e-15:
            lam /= 2
        a, b = a - lam * step[0], b - lam * step[1]
        if lam * np.max(np.abs(step)) < tol:
            converged = True
            break
    return {"A": float(a), "B": float(b), "form": "p = 1 / (1 + exp(A * s + B))",
            "targets": {"positive": (n_pos + 1) / (n_pos + 2), "negative": 1 / (n_neg + 2)},
            "target_rule": "Platt (1999) smoothed targets (N+ + 1)/(N+ + 2), 1/(N- + 2)",
            "iterations": it, "converged": converged, "negative_log_likelihood": nll(a, b),
            "fit_ai": n_pos, "fit_real": n_neg}


def predict_platt(params, s):
    return float(1 / (1 + math.exp(params["A"] * s + params["B"])))


def fit_isotonic(scores, labels):
    """Pool-adjacent-violators on tie-pooled scores; equal adjacent means merge (one plateau)."""
    pooled = {}
    for s, y in zip(scores, labels):
        tot, n = pooled.get(float(s), (0.0, 0))
        pooled[float(s)] = (tot + int(y), n + 1)
    blocks = []
    for s in sorted(pooled):
        tot, n = pooled[s]
        blocks.append([s, s, tot, n])
        while len(blocks) > 1 and blocks[-2][2] / blocks[-2][3] >= blocks[-1][2] / blocks[-1][3]:
            lo, _, t1, n1 = blocks[-2]
            _, hi, t2, n2 = blocks.pop()
            blocks[-1] = [lo, hi, t1 + t2, n1 + n2]
    return {"blocks": [{"lower": lo, "upper": hi, "value": tot / n, "count": n}
                       for lo, hi, tot, n in blocks],
            "prediction_rule": "right-continuous step: value of the last block whose lower <= s; "
                               "the first block's value below its lower bound",
            "fit_ai": int(sum(labels)), "fit_real": int(len(labels) - sum(labels))}


def predict_isotonic(params, s):
    value = params["blocks"][0]["value"]
    for b in params["blocks"]:
        if b["lower"] <= s:
            value = b["value"]
        else:
            break
    return float(value)


def calibrate(method, params, s):
    if method == IDENTITY:
        return float(s)
    if method == PLATT:
        return predict_platt(params, s)
    if method == ISOTONIC:
        return predict_isotonic(params, s)
    raise ValueError(method)


def equivalent_raw_threshold(method, params, threshold):
    """The raw-score cut that `calibrate(s) >= threshold` amounts to (None: nothing reaches it)."""
    if method == IDENTITY:
        return threshold
    if method == PLATT:
        a, b = params["A"], params["B"]
        if a >= 0:
            return None  # not increasing in s: no upward cut exists
        return (math.log(1 / threshold - 1) - b) / a
    hits = [blk["lower"] for blk in params["blocks"] if blk["value"] >= threshold]
    return min(hits) if hits else None


def brier(probs, labels):
    if not len(probs):
        return None
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    return float(np.mean((p - y) ** 2))


def reliability(probs, labels, bins=ECE_BINS):
    """Equal-width bins on [0, 1]; bin i holds edges[i] <= p < edges[i+1], p = 1 in the last."""
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    idx = np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1])
    out = []
    for i in range(bins):
        m = idx == i
        out.append({"bin": [i / bins, (i + 1) / bins], "count": int(m.sum()),
                    "mean_predicted": float(p[m].mean()) if m.any() else None,
                    "fraction_ai": float(y[m].mean()) if m.any() else None})
    return out


def ece(probs, labels, bins=ECE_BINS):
    if not len(probs):
        return None
    n = len(probs)
    return float(sum(b["count"] / n * abs(b["mean_predicted"] - b["fraction_ai"])
                     for b in reliability(probs, labels, bins) if b["count"]))


def calibration(cases):
    out = {}
    for d in LOCAL_DETECTORS:
        out[d] = {}
        for name in AGGREGATIONS[d]:
            rows = aggregation_rows(cases, d, name)
            s = [r["score"] for r in rows]
            y = [r["y"] for r in rows]
            ai, real = split_scores(rows)
            fits = {IDENTITY: {}, PLATT: fit_platt(s, y), ISOTONIC: fit_isotonic(s, y)}
            entry = {"usable_ai": len(ai), "usable_real": len(real),
                     "thresholds": {f"tau_{int(round(a * 100))}pct": t4.fixed_fpr_point(ai, real, a)
                                    for a in TARGET_FPRS},
                     "methods": {}}
            for m in CALIBRATIONS:
                probs = [calibrate(m, fits[m], v) for v in s]
                at = 0.5 if m != IDENTITY else None
                rec = {"parameters": fits[m], "in_sample_brier": brier(probs, y),
                       "in_sample_ece": ece(probs, y), "reliability": reliability(probs, y)}
                if at is not None:
                    flagged = [p >= at for p in probs]
                    rec["at_posterior_0_5"] = {
                        "equivalent_raw_threshold": equivalent_raw_threshold(m, fits[m], at),
                        "in_sample_tp": sum(f for f, v in zip(flagged, y) if v == 1),
                        "in_sample_fp": sum(f for f, v in zip(flagged, y) if v == 0)}
                entry["methods"][m] = rec
            out[d][name] = entry
    return out


# --- selection policy and candidate registry --------------------------------------------------

def selection_policy():
    return seal({
        "schema": SCHEMA_POLICY, "authority": AUTHORITY,
        "policy_name": "r18_t5_coverage_aware_selection_v1",
        "frozen_before_eval": True,
        "ranking_hierarchy": [
            {"step": 1, "criterion": "observed_val_fp_count", "direction": "ascending",
             "description": "Minimize false alarms on decided REAL controls. 0 FP takes "
                            "absolute precedence."},
            {"step": 2, "criterion": "inconclusive_real", "direction": "ascending",
             "description": "Minimize inconclusive REAL cases (maximize REAL decision "
                            "coverage)."},
            {"step": 3, "criterion": "end_to_end_ai_recall", "direction": "descending",
             "description": "Maximize end-to-end detection recall over the entire VAL AI "
                            "cohort (TP / total_ai)."},
            {"step": 4, "criterion": "decided_ai_tpr", "direction": "descending",
             "description": "Maximize sensitivity on decided AI clips (TP / decided_ai)."},
            {"step": 5, "criterion": "val_brier_score", "direction": "ascending",
             "then": {"criterion": "val_ece", "direction": "ascending"},
             "description": "Minimize out-of-sample Brier score (then lowest VAL ECE if "
                            "tied)."},
            {"step": 6, "criterion": "simplicity_tie_break", "direction": "lexical_order",
             "order": ["C1", "C2", "C3", "C4"],
             "calibration_order": list(CALIBRATIONS),
             "then": "registry position (the plan's candidate numbering)",
             "description": "Preregistered simplicity tie-break favoring single-detector and "
                            "simpler models."}],
        "evaluation_rule": "Hierarchical: at each step keep only the candidates with the best "
                           "value; the next step breaks the remaining tie.",
        "missing_value_rule": "A criterion that is undefined for a candidate (decided_ai_tpr "
                              "with decided_ai = 0; Brier/ECE of a combiner that emits no "
                              "probability) ranks after every defined value.",
        "fpr_wording_rule": "With N decided REAL controls, report observed FP, empirical FPR "
                            "and the exact Clopper-Pearson 95% CI; never claim a validated "
                            "<= 1% FPR.",
    })


def candidate(cid, challenger, detectors, aggregation, method, params, threshold, comparator,
              derivation, components=(), note=None, combiner=None):
    c = {"candidate_id": cid, "challenger_id": challenger, "detectors": list(detectors),
         "exact_aggregation": aggregation, "calibration_method": method,
         "calibration_parameters": params, "exact_threshold": threshold,
         "score_comparator": comparator, "threshold_derivation": derivation,
         "runtime_abstention_logic": (
             "status-only: a component counts only when its detector returned SUCCESS; when no "
             f"component did, the outcome is {INCONCLUSIVE}. Abstention is never a negative "
             "clearance."),
         "component_candidate_ids": list(components)}
    if note:
        c["status_note"] = note
    if combiner:
        c["combiner"] = combiner
    return c


def build_candidates(cal):
    def tau1(d, agg):
        p = cal[d][agg]["thresholds"]["tau_1pct"]
        return p["threshold"], (f"DEV tau_1%: {p['threshold_rule']} over "
                                f"{p['usable_real_denominator']} usable DEV REAL "
                                f"(allowed FP {p['allowed_false_positives']})")

    out = []

    def raw(cid, ch, d, agg, note=None):
        t, how = tau1(d, agg)
        out.append(candidate(cid, ch, [d], agg, IDENTITY, {}, t, "score >= threshold", how,
                             note=note))

    raw("C1_B7_MEAN_RAW_TAU1", "C1", FACE, "mean")
    for m in (PLATT, ISOTONIC):
        out.append(candidate(f"C1_B7_MEAN_{m}_05", "C1", [FACE], "mean", m,
                             cal[FACE]["mean"]["methods"][m]["parameters"], 0.5,
                             "calibrated_p >= threshold",
                             f"posterior boundary 0.5 of the {m} map fitted on DEV"))
    for cid, agg in (("C2_B7_TOP2_RAW_TAU1", "top_k_mean_k2"),
                     ("C2_B7_TOP3_RAW_TAU1", "top_k_mean_k3"),
                     ("C2_B7_TOP25PCT_RAW_TAU1", "top_k_mean_top25pct"),
                     ("C2_B7_MAX_RAW_TAU1", "max"), ("C2_B7_P90_RAW_TAU1", "p90"),
                     ("C2_B7_CONSEC2_RAW_TAU1", "consecutive_high_m2")):
        raw(cid, "C2", FACE, agg)
    for cid, agg in (("C3_LIP_SIGMEAN_RAW_TAU1", "sigmoid_mean_logit"),
                     ("C3_LIP_MEANSIG_RAW_TAU1", "mean_sigmoid"),
                     ("C3_LIP_MAXSIG_RAW_TAU1", "max_sigmoid"),
                     ("C3_LIP_TOP2_RAW_TAU1", "top_k_mean_sigmoid_k2")):
        raw(cid, "C3", LIP, agg, note=LOW_SUPPORT)
    by_id = {c["candidate_id"]: c for c in out}
    for cid, b7 in (("C4_B7_MEAN_LIP_OR", "C1_B7_MEAN_RAW_TAU1"),
                    ("C4_B7_TOP3_LIP_OR", "C2_B7_TOP3_RAW_TAU1")):
        comps = (b7, "C3_LIP_SIGMEAN_RAW_TAU1")
        out.append(candidate(
            cid, "C4", [FACE, LIP], {k: by_id[k]["exact_aggregation"] for k in comps}, IDENTITY,
            {}, {k: by_id[k]["exact_threshold"] for k in comps},
            "component-wise score >= threshold, OR", "the components' own DEV tau_1%",
            components=comps, note=LOW_SUPPORT + " (LipForensics component)",
            combiner={
                "both_success": "FLAG if any component >= its threshold, else " + NO_SIGNAL,
                "one_success": "FLAG if the succeeding component >= its threshold, else "
                               + NO_SIGNAL,
                "none_success": INCONCLUSIVE,
                "inputs": "detector execution status and evidence only; no dataset annotation"}))
    return out


def candidate_registry(cal, cal_digest, dev_digest, meta):
    cands = build_candidates(cal)
    return seal({
        "schema": SCHEMA_REGISTRY, "authority": AUTHORITY,
        "frozen_before_val": True,
        "inputs": {"dev_scores_sha256": dev_digest, "calibration_results_sha256": cal_digest},
        "freeze": t4.freeze_identity(), "partition_metadata": meta,
        "outcome_vocabulary": list(OUTCOMES),
        "excluded": "synthetic_video (SVD): no calibration, threshold or challenger (R18-T4 "
                    "governance ruling); SVD_T_HIGH untouched",
        "candidates": cands})


REQUIRED_FIELDS = ("candidate_id", "challenger_id", "detectors", "exact_aggregation",
                   "calibration_method", "calibration_parameters", "exact_threshold",
                   "score_comparator", "runtime_abstention_logic", "component_candidate_ids")


def validate_registry(registry):
    """Structural integrity of a registry; a list of problems (empty when sound)."""
    problems = []
    ids = [c.get("candidate_id") for c in registry["candidates"]]
    if len(set(ids)) != len(ids):
        problems.append("duplicate candidate_id")
    by_id = {c.get("candidate_id"): c for c in registry["candidates"]}
    for c in registry["candidates"]:
        cid = c.get("candidate_id")
        missing = [f for f in REQUIRED_FIELDS if f not in c]
        if missing:
            problems.append(f"{cid}: missing {missing}")
            continue
        if any(d not in LOCAL_DETECTORS for d in c["detectors"]):
            problems.append(f"{cid}: detector outside B7/LipForensics")
        if c["calibration_method"] not in CALIBRATIONS:
            problems.append(f"{cid}: unknown calibration {c['calibration_method']}")
        t = c["exact_threshold"]
        values = list(t.values()) if isinstance(t, dict) else [t]
        if not values or not all(isinstance(v, float) and math.isfinite(v) for v in values):
            problems.append(f"{cid}: threshold is not a finite number")
        if c["challenger_id"] == "C4":
            comps = c["component_candidate_ids"]
            if len(comps) != 2 or any(k not in by_id for k in comps):
                problems.append(f"{cid}: components not in the registry")
            elif t != {k: by_id[k]["exact_threshold"] for k in comps}:
                problems.append(f"{cid}: thresholds differ from its components'")
        elif c["component_candidate_ids"]:
            problems.append(f"{cid}: single-detector candidate with components")
        if c["challenger_id"] == "C3" and c.get("status_note") != LOW_SUPPORT:
            problems.append(f"{cid}: C3 not marked {LOW_SUPPORT}")
    return problems


# --- runtime decision (status only) -----------------------------------------------------------

def single_decision(c, detectors):
    """(outcome, calibrated probability) of one single-detector candidate on one case."""
    d = c["detectors"][0]
    s = aggregated_score(detectors.get(d), d, c["exact_aggregation"])
    if s is None:
        return INCONCLUSIVE, None
    p = calibrate(c["calibration_method"], c["calibration_parameters"], s)
    return (FLAG if p >= c["exact_threshold"] else NO_SIGNAL), p


def decide(c, detectors, registry_by_id):
    """Outcome of a candidate from the detectors' statuses and evidence alone (no annotation)."""
    if c["challenger_id"] != "C4":
        return single_decision(c, detectors)
    results = [single_decision(registry_by_id[k], detectors)[0]
               for k in c["component_candidate_ids"]]
    decided = [r for r in results if r != INCONCLUSIVE]
    if not decided:
        return INCONCLUSIVE, None
    return (FLAG if FLAG in decided else NO_SIGNAL), None


# --- coverage-aware accounting ----------------------------------------------------------------

def clopper_pearson(k, n, level=CI_LEVEL):
    if n == 0:
        return None
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def coverage_metrics(outcomes):
    """outcomes: [(y, outcome, probability or None)] -> the coverage-aware accounting."""
    real = [o for o in outcomes if o[0] == 0]
    ai = [o for o in outcomes if o[0] == 1]
    dr = [o for o in real if o[1] != INCONCLUSIVE]
    da = [o for o in ai if o[1] != INCONCLUSIVE]
    fp = sum(o[1] == FLAG for o in dr)
    tp = sum(o[1] == FLAG for o in da)
    scored = [o for o in outcomes if o[1] != INCONCLUSIVE and o[2] is not None]
    probs, labels = [o[2] for o in scored], [o[0] for o in scored]
    return {
        "total_real": len(real), "decided_real": len(dr),
        "inconclusive_real": len(real) - len(dr),
        "real_coverage": len(dr) / len(real) if real else None,
        "observed_fp_count": fp,
        "empirical_fpr_on_decided": fp / len(dr) if dr else None,
        "fpr_exact_binomial_95_ci": clopper_pearson(fp, len(dr)),
        "total_ai": len(ai), "decided_ai": len(da), "inconclusive_ai": len(ai) - len(da),
        "ai_coverage": len(da) / len(ai) if ai else None,
        "tp": tp, "decided_ai_tpr": tp / len(da) if da else None,
        "decided_ai_tpr_exact_binomial_95_ci": clopper_pearson(tp, len(da)),
        "end_to_end_ai_recall": tp / len(ai) if ai else None,
        "end_to_end_ai_recall_exact_binomial_95_ci": clopper_pearson(tp, len(ai)),
        "brier": brier(probs, labels), "ece": ece(probs, labels),
        "probability_population": len(scored)}


def evaluate(registry, cases):
    by_id = {c["candidate_id"]: c for c in registry["candidates"]}
    out = {}
    for c in registry["candidates"]:
        per_case = []
        for case in cases:
            outcome, p = decide(c, case["detectors"], by_id)
            per_case.append({"sha256": case["sha256"], "ground_truth": case["ground_truth"],
                             "outcome": outcome, "probability": p})
        m = coverage_metrics([(int(r["ground_truth"] == AI), r["outcome"], r["probability"])
                              for r in per_case])
        out[c["candidate_id"]] = {"challenger_id": c["challenger_id"], "metrics": m,
                                  "per_case": per_case}
    return out


# --- mechanical selection ---------------------------------------------------------------------

def _worst_last(v, ascending):
    if v is None:
        return (1, 0.0)
    return (0, v if ascending else -v)


def step_value(step, cid, m, registry_pos, cal_method, challenger):
    crit = step["criterion"]
    if crit == "observed_val_fp_count":
        return _worst_last(m["observed_fp_count"], True)
    if crit == "inconclusive_real":
        return _worst_last(m["inconclusive_real"], True)
    if crit == "end_to_end_ai_recall":
        return _worst_last(m["end_to_end_ai_recall"], False)
    if crit == "decided_ai_tpr":
        return _worst_last(m["decided_ai_tpr"], False)
    if crit == "val_brier_score":
        return (_worst_last(m["brier"], True), _worst_last(m["ece"], True))
    if crit == "simplicity_tie_break":
        return (step["order"].index(challenger), step["calibration_order"].index(cal_method),
                registry_pos)
    raise Refusal(f"policy criterion {crit!r} is not implemented")


def select(policy, registry, evaluation):
    """Apply the frozen hierarchy; returns (winner id, trace, full lexicographic ranking)."""
    pos = {c["candidate_id"]: i for i, c in enumerate(registry["candidates"])}
    meta = {c["candidate_id"]: c for c in registry["candidates"]}
    steps = sorted(policy["ranking_hierarchy"], key=lambda s: s["step"])

    def key(cid, step):
        c = meta[cid]
        return step_value(step, cid, evaluation[cid]["metrics"], pos[cid],
                          c["calibration_method"], c["challenger_id"])

    alive = sorted(evaluation, key=lambda k: pos[k])
    trace = []
    for step in steps:
        values = {cid: key(cid, step) for cid in alive}
        best = min(values.values())
        kept = [cid for cid in alive if values[cid] == best]
        trace.append({"step": step["step"], "criterion": step["criterion"],
                      "entering": len(alive), "kept": kept,
                      "eliminated": [cid for cid in alive if cid not in kept]})
        alive = kept
        if len(alive) == 1:
            break
    ranking = sorted(evaluation, key=lambda cid: tuple(key(cid, s) for s in steps))
    if ranking[0] != alive[0]:
        raise Refusal("hierarchical filter and lexicographic ranking disagree")
    return alive[0], trace, ranking


# --- subcommands ------------------------------------------------------------------------------

def cmd_aggregate_dev(args):
    cases, dev_digest = load_dev_cases(args.dev_scores, args.freeze)
    write_json(args.out, {
        "schema": SCHEMA_AGGREGATION, "authority": AUTHORITY, "partition": t3.DEV,
        "inputs": {"dev_scores_sha256": dev_digest,
                   "dev_scores_path": "scripts/eval/baselines/r18_t4_detector_scores.json"},
        "freeze": t4.freeze_identity(), "partition_metadata": partition_metadata(args.freeze),
        "method": {"comparator": "score >= threshold", "target_fprs": list(TARGET_FPRS),
                   "bootstrap": "R18-T4 class-stratified source-cluster bootstrap "
                                f"({t4.N_BOOTSTRAP} replicates, seed {t4.SEED})",
                   "population": "status == SUCCESS only, re-aggregated from persisted "
                                 "frame probabilities / window logits"},
        "detectors": aggregate(cases)})
    print(f"wrote {args.out}")


def cmd_calibrate_dev(args):
    cases, dev_digest = load_dev_cases(args.dev_scores, args.freeze)
    agg = json.loads(Path(args.aggregation).read_text()) if Path(args.aggregation).exists() \
        else None
    if not agg or agg["inputs"]["dev_scores_sha256"] != dev_digest:
        raise Refusal("run aggregate-dev on the current DEV scores first")
    write_json(args.out, {
        "schema": SCHEMA_CALIBRATION, "authority": AUTHORITY, "partition": t3.DEV,
        "inputs": {"dev_scores_sha256": dev_digest,
                   "aggregation_results_sha256": file_digest(args.aggregation)},
        "method": {"platt": "Platt (1999), Newton with backtracking, smoothed targets",
                   "isotonic": "PAVA on tie-pooled scores, step-function table",
                   "ece": f"{ECE_BINS} equal-width bins on [0, 1], count-weighted |mean p - "
                          "fraction AI|",
                   "brier": "mean (p - y)^2; IDENTITY uses the aggregated score as p",
                   "thresholds": "R18-T4 fixed_fpr_point: k = floor(target * N_real) allowed "
                                 "FP, threshold nextafter(sorted_desc(REAL)[k], inf)",
                   "fit_population": "DEV status == SUCCESS rows of each aggregation"},
        "detectors": calibration(cases)})
    print(f"wrote {args.out}")


def cmd_freeze_policy(args):
    write_frozen(args.out, selection_policy(), val_evidence_exists(args.work, args.val_scores))
    print(f"sealed {args.out} {canonical_sha256(json.loads(Path(args.out).read_text()))}")


def cmd_freeze_candidates(args):
    _, dev_digest = load_dev_cases(args.dev_scores, args.freeze)
    load_sealed(args.policy, SCHEMA_POLICY, "selection policy")
    cal = json.loads(Path(args.calibration).read_text())
    if cal["inputs"]["dev_scores_sha256"] != dev_digest:
        raise Refusal("calibration results are not from the current DEV scores")
    registry = candidate_registry(cal["detectors"], file_digest(args.calibration), dev_digest,
                                  partition_metadata(args.freeze))
    problems = validate_registry(registry)
    if problems:
        raise Refusal(f"registry incomplete: {problems}")
    write_frozen(args.out, registry, val_evidence_exists(args.work, args.val_scores))
    print(f"sealed {args.out} {registry['seal']['sha256']} ({len(registry['candidates'])} "
          "candidates) -- the VAL boundary may now be crossed")


def assemble_val(cases, work, anchors, seals):
    logs = {d: t4.latest_results(work, d) for d in LOCAL_DETECTORS}
    out = []
    for c in sorted(cases, key=lambda c: c["sha256"]):
        dets = {d: t4.detector_entry(d, logs[d].get(c["sha256"]), None, anchors)
                for d in LOCAL_DETECTORS}
        out.append({**t4.case_record(c), "detectors": dets})
    preflight = {}
    for log in sorted(Path(work).glob("*.preflight.jsonl")):
        for rec in t4.read_jsonl(log):
            preflight[log.name.split(".preflight")[0]] = {
                k: rec.get(k) for k in ("module_sha256", "torch_version", "torch_threads",
                                        "torch_error")}
    return {"schema": SCHEMA_VAL_SCORES, "authority": AUTHORITY, "partition": t3.VAL,
            "freeze": t4.freeze_identity(), "anchors": anchors,
            "sealed_before_scoring": seals,
            "execution": {
                "environment": f"docker compose run --rm --no-deps {t4.SERVICE} (ephemeral, "
                               f"corpus mounted read-only at {t4.CONTAINER_CORPUS}); R18-T4 "
                               "runner unchanged",
                "detectors": list(LOCAL_DETECTORS),
                "runs": t4.read_jsonl(Path(work) / "runs.jsonl"), "preflight": preflight},
            "status_vocabulary": list(t4.STATUSES), "cases": out}


def verify_clips(cases, corpus):
    bad = [c["canonical_path"] for c in cases
           if not (Path(corpus) / c["canonical_path"]).is_file()
           or t4.sha256_file(Path(corpus) / c["canonical_path"]) != c["sha256"]]
    if bad:
        raise Refusal(f"{len(bad)} VAL clip(s) missing or not their frozen bytes: {bad[:5]}")


def cmd_score_val(args):
    # The seals are checked before VAL is opened: nothing about VAL exists until they verify.
    _, policy_sha = load_sealed(args.policy, SCHEMA_POLICY, "selection policy")
    registry, registry_sha = load_sealed(args.registry, SCHEMA_REGISTRY, "candidate registry")
    if validate_registry(registry):
        raise Refusal("sealed registry is incomplete")
    seals = {"selection_policy_sha256": policy_sha, "candidate_registry_sha256": registry_sha}
    work = Path(args.work).resolve()
    if REPO in work.parents or work == REPO or Path(args.corpus).resolve() in work.parents:
        raise Refusal("--work must lie outside the repository and the corpus")
    work.mkdir(parents=True, exist_ok=True)
    anchors = t4.introspect_anchors()
    cases = load_partition(t3.VAL, args.freeze)
    with open(work / "runs.jsonl", "a") as f:
        f.write(json.dumps({"tag": "seal-check", "detector": None, "jobs": len(cases),
                            "started_at": t4.now(), **seals}, sort_keys=True) + "\n")
    verify_clips(cases, args.corpus)
    if not args.assemble_only:
        expected, lock = t4.host_module_digests(), threading.Lock()
        threads, errors = [], []
        for d in LOCAL_DETECTORS:
            jobs = t4.pending_jobs(sorted(cases, key=lambda c: c["sha256"]), d, work,
                                   {"entries": {}}, anchors)
            n = args.lip_shards if d == LIP else 1
            for i, part in enumerate(t4.shard(jobs, n)):
                if not part:
                    continue
                tag = d if n == 1 else f"{d}.shard{i}"

                def target(d=d, part=part, tag=tag):
                    try:
                        t4.run_container(d, part, work, args.corpus, tag, expected, lock)
                    except BaseException as exc:  # noqa: BLE001 - reported, then the run stops
                        errors.append(f"{tag}: {exc}")
                print(f"[{t4.now()}] {tag}: {len(part)} job(s)", flush=True)
                threads.append(threading.Thread(target=target, daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise Refusal("; ".join(errors))
    write_json(args.out, assemble_val(cases, work, anchors, seals))
    print(f"[{t4.now()}] wrote {args.out}", flush=True)


def load_boundary(args):
    """Sealed policy + registry and VAL scores that were produced under exactly those seals."""
    policy, policy_sha = load_sealed(args.policy, SCHEMA_POLICY, "selection policy")
    registry, registry_sha = load_sealed(args.registry, SCHEMA_REGISTRY, "candidate registry")
    scores, cases = load_val_cases(args.val_scores, args.freeze)
    if scores["sealed_before_scoring"] != {"selection_policy_sha256": policy_sha,
                                           "candidate_registry_sha256": registry_sha}:
        raise Refusal("VAL scores were not produced under the sealed policy and registry")
    current = t4.introspect_anchors()
    for k in ("ruleset_version", "face_t_high", "lip_t_high", "face_provider_version",
              "lip_provider_version"):
        if current[k] != scores["anchors"][k]:
            raise Refusal(f"production anchor {k} changed since VAL scoring")
    return policy, policy_sha, registry, registry_sha, scores, cases


def cmd_validate_val(args):
    policy, policy_sha, registry, registry_sha, scores, cases = load_boundary(args)
    dev_cases, dev_digest = load_dev_cases(args.dev_scores, args.freeze)
    if registry["inputs"]["dev_scores_sha256"] != dev_digest:
        raise Refusal("DEV scores changed since the registry was sealed")
    val = evaluate(registry, cases)
    dev = evaluate(registry, dev_cases)
    write_json(args.out, {
        "schema": SCHEMA_VAL_EVALUATION, "authority": AUTHORITY, "partition": t3.VAL,
        "inputs": {"candidate_registry_sha256": registry_sha,
                   "selection_policy_sha256": policy_sha,
                   "val_scores_sha256": file_digest(args.val_scores),
                   "dev_scores_sha256": dev_digest},
        "census": {d: t4.census(cases, d) for d in LOCAL_DETECTORS},
        "val": val,
        "dev_in_sample": {cid: {"challenger_id": v["challenger_id"], "metrics": v["metrics"]}
                          for cid, v in dev.items()}})
    print(f"wrote {args.out}")


def cmd_select_winner(args):
    policy, policy_sha, registry, registry_sha, scores, cases = load_boundary(args)
    ev = json.loads(Path(args.evaluation).read_text())
    if ev["inputs"]["candidate_registry_sha256"] != registry_sha or \
            ev["inputs"]["val_scores_sha256"] != file_digest(args.val_scores):
        raise Refusal("VAL evaluation is not of the sealed registry and current VAL scores")
    winner, trace, ranking = select(policy, registry, ev["val"])
    by_id = {c["candidate_id"]: c for c in registry["candidates"]}
    w = by_id[winner]
    write_json(args.out, {
        "schema": SCHEMA_SPEC, "authority": AUTHORITY,
        "intended_use": "Primary challenger for the R18-T6 locked evaluation. Not a production "
                        "ruleset: r9-v5.0.0 and every production threshold stay unchanged.",
        "inputs": {"candidate_registry_sha256": registry_sha,
                   "selection_policy_sha256": policy_sha,
                   "val_scores_sha256": ev["inputs"]["val_scores_sha256"],
                   "val_evaluation_sha256": file_digest(args.evaluation)},
        "winner": w,
        "winner_components": [by_id[k] for k in w["component_candidate_ids"]],
        "val_metrics": ev["val"][winner]["metrics"],
        "dev_in_sample_metrics": ev["dev_in_sample"][winner]["metrics"],
        "selection_trace": trace, "full_ranking": ranking,
        "fpr_statement": fpr_statement(ev["val"][winner]["metrics"])})
    print(f"winner {winner}; wrote {args.out}")


def fpr_statement(m):
    lo, hi = m["fpr_exact_binomial_95_ci"] or (None, None)
    if lo is None:
        return "no decided REAL control on VAL: FPR undefined"
    return (f"{m['observed_fp_count']} observed FP on {m['decided_real']} decided VAL REAL "
            f"controls (exact 95% CI: [{100 * lo:.1f}%, {100 * hi:.1f}%])")


# --- report -----------------------------------------------------------------------------------

fmt, pct, table = t4.fmt, t4.pct, t4.table
LABEL = {FACE: "EfficientNet-B7", LIP: "LipForensics"}


def ci_pct(iv):
    return "—" if not iv else f"[{100 * iv[0]:.1f}%, {100 * iv[1]:.1f}%]"


def render_report(agg, cal, policy, registry, ev, spec):
    s = []
    meta = registry["partition_metadata"]
    s.append("## Authoritative partition counts (read from `r18_t3_freeze.json`)\n")
    s.append(table(["Partition", "cases", "AI", "REAL", "clusters", "face present", "role"], [
        [p, meta[p]["total_cases"], meta[p]["ai_cases"], meta[p]["real_cases"],
         meta[p]["total_clusters"], meta[p]["face_present_count"], role] for p, role in (
            ("DEV", "aggregation, calibration, threshold discovery"),
            ("VAL", "frozen-candidate validation and mechanical selection"),
            ("LOCKED_TEST", "untouched (aggregate counts only; reserved for R18-T6)"))]))
    s.append("\n## Temporal aggregation on DEV (status == SUCCESS rows)\n")
    rows = []
    for d in LOCAL_DETECTORS:
        for name, x in agg["detectors"][d].items():
            b = x["discrimination"]["bootstrap"]
            ops = x["fixed_fpr_operating_points"]
            rows.append([LABEL[d], f"`{name}`" + (" (prod)" if x["production_aggregation"] else ""),
                         f"{x['usable_ai']}/{x['usable_real']}", fmt(x["discrimination"]["auroc"]),
                         t4.ci(b, "auroc"), fmt(x["distribution"]["cohens_d"], 2),
                         *[f"{o['true_positives']}/{o['usable_ai_denominator']} "
                           f"(FP {o['false_positives']})" for o in ops]])
    s.append(table(["Detector", "aggregation", "AI/REAL", "AUROC", "95% CI", "Cohen's d",
                    "TP @τ0%", "TP @τ1%", "TP @τ5%"], rows))
    mx = {d: agg["detectors"][d][PRODUCTION_AGGREGATION[d]]["max_abs_diff_vs_reported_score"]
          for d in LOCAL_DETECTORS}
    s.append(f"\nRe-aggregated production scores vs the persisted R18-T4 score: max |Δ| "
             f"B7 {mx[FACE]:.2e}, LipForensics {mx[LIP]:.2e} (float32 sigmoid inside the "
             "detector).\n")
    s.append("\n## Calibration on DEV (in-sample)\n")
    rows = []
    for d in LOCAL_DETECTORS:
        for name, x in cal["detectors"][d].items():
            th = x["thresholds"]
            r = [LABEL[d], f"`{name}`", repr(th["tau_0pct"]["threshold"]),
                 repr(th["tau_1pct"]["threshold"]), repr(th["tau_5pct"]["threshold"])]
            for m in CALIBRATIONS:
                r.append(f"{fmt(x['methods'][m]['in_sample_brier'])} / "
                         f"{fmt(x['methods'][m]['in_sample_ece'])}")
            rows.append(r)
    s.append(table(["Detector", "aggregation", "τ0%", "τ1%", "τ5%", "IDENTITY Brier/ECE",
                    "PLATT Brier/ECE", "ISOTONIC Brier/ECE"], rows))
    c1 = cal["detectors"][FACE]["mean"]["methods"]
    pl, iso = c1[PLATT], c1[ISOTONIC]
    s.append(f"\nB7 `mean` Platt: A = {pl['parameters']['A']!r}, B = {pl['parameters']['B']!r} "
             f"(converged {pl['parameters']['converged']}, {pl['parameters']['iterations']} "
             f"iterations); p ≥ 0.5 ⇔ raw ≥ {fmt(pl['at_posterior_0_5']['equivalent_raw_threshold'], 4)} "
             f"(in-sample TP {pl['at_posterior_0_5']['in_sample_tp']}, FP "
             f"{pl['at_posterior_0_5']['in_sample_fp']}).\n")
    s.append(f"B7 `mean` isotonic: {len(iso['parameters']['blocks'])} blocks; p ≥ 0.5 ⇔ raw ≥ "
             f"{fmt(iso['at_posterior_0_5']['equivalent_raw_threshold'], 4)} (in-sample TP "
             f"{iso['at_posterior_0_5']['in_sample_tp']}, FP "
             f"{iso['at_posterior_0_5']['in_sample_fp']}).\n")
    s.append("\nIsotonic step table (B7 `mean`):\n")
    s.append(table(["lower", "upper", "value", "count"],
                   [[fmt(b["lower"], 4), fmt(b["upper"], 4), fmt(b["value"], 3), b["count"]]
                    for b in iso["parameters"]["blocks"]]))
    s.append("\nReliability (B7 `mean`, DEV in-sample; count / mean p / fraction AI):\n")
    rows = []
    for i in range(ECE_BINS):
        rows.append([f"[{i / ECE_BINS:.1f}, {(i + 1) / ECE_BINS:.1f})"] + [
            (lambda b: f"{b['count']} / {fmt(b['mean_predicted'])} / {fmt(b['fraction_ai'])}"
             if b["count"] else "0")(c1[m]["reliability"][i]) for m in CALIBRATIONS])
    s.append(table(["bin", *CALIBRATIONS], rows))
    s.append("\n## Pre-registered candidate registry (sealed before VAL)\n")
    s.append(f"Canonical SHA-256 (`seal.sha256`): `{registry['seal']['sha256']}`  \n"
             f"Selection policy seal: `{policy['seal']['sha256']}`\n")
    rows = []
    for c in registry["candidates"]:
        t = c["exact_threshold"]
        tt = ", ".join(f"{repr(v)}" for v in t.values()) if isinstance(t, dict) else repr(t)
        agg_name = c["exact_aggregation"]
        agg_name = " + ".join(agg_name.values()) if isinstance(agg_name, dict) else agg_name
        rows.append([f"`{c['candidate_id']}`", c["challenger_id"],
                     " + ".join(LABEL[d] for d in c["detectors"]), agg_name,
                     c["calibration_method"], tt, f"`{c['score_comparator']}`",
                     c.get("status_note", "")])
    s.append(table(["candidate", "family", "detectors", "aggregation", "calibration",
                    "threshold", "comparator", "note"], rows))
    s.append("\n## Pre-registered selection policy\n")
    s.append(table(["step", "criterion", "direction"], [
        [x["step"], x["criterion"], x["direction"]] for x in policy["ranking_hierarchy"]]))
    s.append(f"\n{policy['evaluation_rule']} {policy['missing_value_rule']}\n")
    s.append("\n## VAL execution census\n")
    rows = []
    for d in LOCAL_DETECTORS:
        c = ev["census"][d]
        rows.append([LABEL[d], c["total_cases"], c["attempted"], c[SUCCESS], c[ABSTAINED],
                     c[FAILED], c[t4.TIMEOUT], c[t4.NOT_ATTEMPTED],
                     f"{c['usable_ai']}/{c['total_ai']}", f"{c['usable_real']}/{c['total_real']}"])
    s.append(table(["Detector", "total", "attempted", "SUCCESS", "ABSTAINED", "FAILED",
                    "TIMEOUT", "NOT_ATTEMPTED", "usable AI", "usable REAL"], rows))
    reasons = [[LABEL[d], r["status"], f"`{r['error_class']}`", r["count"]]
               for d in LOCAL_DETECTORS for r in ev["census"][d]["non_success_reasons"]]
    if reasons:
        s.append("")
        s.append(table(["Detector", "status", "error class", "count"], reasons))
    s.append("\n## Coverage-aware evaluation on VAL (all frozen candidates)\n")
    s.append(eval_table(ev["val"]))
    s.append("\nBrier/ECE: out-of-sample, over decided cases with a probability; `—` for the "
             "C4 combiners, which emit no probability.\n")
    s.append("\n## Same candidates on DEV (in-sample, for reference only)\n")
    s.append(eval_table(ev["dev_in_sample"]))
    s.append("\n## Mechanical selection trace\n")
    rows = [[t["step"], t["criterion"], t["entering"], ", ".join(f"`{k}`" for k in t["kept"])]
            for t in spec["selection_trace"]]
    s.append(table(["step", "criterion", "entering", "kept"], rows))
    s.append("\nFull lexicographic ranking: " + " > ".join(f"`{k}`" for k in spec["full_ranking"]))
    w = spec["winner"]
    m = spec["val_metrics"]
    s.append("\n## Frozen winner for R18-T6\n")
    s.append(table(["field", "value"], [
        ["candidate_id", f"`{w['candidate_id']}`"], ["challenger_id", w["challenger_id"]],
        ["detectors", ", ".join(w["detectors"])], ["aggregation", str(w["exact_aggregation"])],
        ["calibration", w["calibration_method"]], ["threshold", repr(w["exact_threshold"])],
        ["comparator", f"`{w['score_comparator']}`"],
        ["threshold derivation", w["threshold_derivation"]],
        ["status note", w.get("status_note", "—")],
        ["VAL FP statement", spec["fpr_statement"]],
        ["VAL end-to-end AI recall", f"{m['tp']}/{m['total_ai']} ({pct(m['end_to_end_ai_recall'])}) "
                                     f"{ci_pct(m['end_to_end_ai_recall_exact_binomial_95_ci'])}"],
        ["VAL decided-AI TPR", f"{m['tp']}/{m['decided_ai']} ({pct(m['decided_ai_tpr'])})"],
        ["spec file", "`scripts/eval/specs/r18_t5_challenger_spec.json`"]]))
    return "\n".join(s) + "\n"


def eval_table(block):
    rows = []
    for cid, v in block.items():
        m = v["metrics"]
        rows.append([f"`{cid}`", m["total_real"], m["decided_real"], m["inconclusive_real"],
                     pct(m["real_coverage"]), m["observed_fp_count"],
                     pct(m["empirical_fpr_on_decided"]), ci_pct(m["fpr_exact_binomial_95_ci"]),
                     m["total_ai"], m["decided_ai"], m["inconclusive_ai"], pct(m["ai_coverage"]),
                     m["tp"], pct(m["decided_ai_tpr"]), pct(m["end_to_end_ai_recall"]),
                     fmt(m["brier"]), fmt(m["ece"])])
    return table(["candidate", "total REAL", "decided REAL", "inconcl. REAL", "REAL cov.",
                  "FP", "FPR (decided)", "FPR 95% CI", "total AI", "decided AI", "inconcl. AI",
                  "AI cov.", "TP", "decided-AI TPR", "end-to-end recall", "Brier", "ECE"], rows)


def cmd_report(args):
    load_j = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    body = render_report(load_j(args.aggregation), load_j(args.calibration), load_j(args.policy),
                         load_j(args.registry), load_j(args.evaluation), load_j(args.spec))
    out = Path(args.out)
    text = out.read_text() if out.exists() else ""
    begin, end = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"
    if begin in text and end in text:
        text = text[:text.index(begin) + len(begin)] + "\n" + body + text[text.index(end):]
    else:
        text = f"# R18-T5 — Temporal Aggregation & Calibration Challengers\n\n{begin}\n{body}{end}\n"
    out.write_text(text)
    print(f"wrote {args.out}")


# --- cli --------------------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, func, *opts):
        s = sub.add_parser(name)
        s.add_argument("--freeze", default=str(FREEZE))
        for o in opts:
            s.add_argument(f"--{o}", default=str(DEFAULTS[o]))
        s.set_defaults(func=func)
        return s

    add("aggregate-dev", cmd_aggregate_dev, "dev-scores").add_argument("--out", default=str(AGGREGATION))
    add("calibrate-dev", cmd_calibrate_dev, "dev-scores", "aggregation").add_argument(
        "--out", default=str(CALIBRATION))
    add("freeze-policy", cmd_freeze_policy, "work", "val-scores").add_argument(
        "--out", default=str(POLICY))
    add("freeze-candidates", cmd_freeze_candidates, "dev-scores", "calibration", "policy",
        "work", "val-scores").add_argument("--out", default=str(REGISTRY))
    s = add("score-val", cmd_score_val, "policy", "registry", "corpus", "work")
    s.add_argument("--out", default=str(VAL_SCORES))
    s.add_argument("--lip-shards", type=int, default=2)
    s.add_argument("--assemble-only", action="store_true",
                   help="run no container; build the VAL scores file from the work logs")
    add("validate-val", cmd_validate_val, "policy", "registry", "val-scores",
        "dev-scores").add_argument("--out", default=str(VAL_EVALUATION))
    add("select-winner", cmd_select_winner, "policy", "registry", "val-scores",
        "evaluation").add_argument("--out", default=str(SPEC))
    add("report", cmd_report, "aggregation", "calibration", "policy", "registry", "evaluation",
        "spec").add_argument("--out", default=str(REPORT))
    return p


DEFAULTS = {"dev-scores": DEV_SCORES, "aggregation": AGGREGATION, "calibration": CALIBRATION,
            "policy": POLICY, "registry": REGISTRY, "val-scores": VAL_SCORES,
            "evaluation": VAL_EVALUATION, "spec": SPEC, "corpus": CORPUS, "work": WORK}


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())

"""Statistical post-processing of precomputed summarization scores.

A reviewed, standalone adaptation of the research notebook's seed-level
aggregation and paired bootstrap/permutation analysis. No model code is used.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

METRICS = (
    "rouge1", "rouge2", "rougeL", "rougeLsum", "bertscore_f1",
    "novel1", "novel2", "novel3", "novel4", "coverage",
    "density", "compression", "rep3", "distinct2", "self_bleu",
)
MODES = ("beam", "sampling")


def _finite_vector(values):
    """Require a nonempty vector of finite numeric scores."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError("Expected a nonempty, one-dimensional vector of finite scores.")
    return a


def summarize(values, alpha=0.05):
    """Return a mean, sample SD and Student-t confidence interval.

    Uncertainty is undefined for one run, and is represented by None.
    """
    a = _finite_vector(values)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else None
    half = float(t.ppf(1 - alpha / 2, n - 1) * sd / math.sqrt(n)) if n > 1 else None
    return {
        "n_seeds": n, "mean": mean, "sample_sd": sd,
        "ci_lower": mean - half if half is not None else None,
        "ci_upper": mean + half if half is not None else None,
    }


def paired_analysis(a_scores, b_scores, *, resamples=10000, random_seed=123):
    """Compare scores paired on the same experimental seed.

    Use a descriptive percentile bootstrap interval and an observed-statistic,
    two-sided sign-flip test. Exact enumeration is used for up to 16 pairs.
    For more pairs the Monte Carlo test uses the plus-one correction.
    """
    a, b = _finite_vector(a_scores), _finite_vector(b_scores)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Paired analysis requires at least two matched seed-level observations.")
    if resamples < 100:
        raise ValueError("At least 100 resamples are required.")
    d = a - b
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(random_seed)
    boot = np.empty(resamples, dtype=float)
    for i in range(resamples):
        boot[i] = float(d[rng.integers(0, n, size=n)].mean())
    low, high = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    tolerance = 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(d))))
    threshold = abs(obs) - tolerance
    if n <= 16:
        extreme = sum(
            abs(float(np.dot(signs, d) / n)) >= threshold
            for signs in itertools.product((-1, 1), repeat=n)
        )
        total = 2 ** n
        p_value = extreme / total
        method = "exact sign flip"
    else:
        extreme = 0
        for _ in range(resamples):
            signs = rng.choice((-1, 1), size=n)
            extreme += abs(float(np.dot(signs, d) / n)) >= threshold
        total = resamples
        p_value = (extreme + 1) / (total + 1)
        method = "Monte Carlo sign flip (plus-one correction)"
    return {
        "n_pairs": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_difference_a_minus_b": obs,
        "bootstrap_ci_lower": low,
        "bootstrap_ci_upper": high,
        "bootstrap_resamples": resamples,
        "random_seed": random_seed,
        "two_sided_permutation_p": float(p_value),
        "permutation_method": method,
        "permutation_draws": total,
    }


def load_summaries(root, mode):
    """Load numeric scores from the notebook's per-seed JSON export format."""
    root = Path(root)
    if mode not in MODES:
        raise ValueError("Unsupported decoding mode.")
    result = {}
    for file in sorted(root.glob(f"seed_*/test_summary__{mode}.json")):
        seed = file.parent.name.removeprefix("seed_")
        if not seed.isdecimal():
            raise ValueError(f"Invalid seed directory: {file.parent.name}")
        seed = int(seed)
        if seed in result:
            raise ValueError(f"Duplicate seed: {seed}")
        with file.open(encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected a JSON object for seed {seed}, mode {mode}.")
        scores = {}
        for metric in METRICS:
            if metric not in raw:
                continue
            value = raw[metric]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Non-finite or nonnumeric {metric} at seed {seed}, mode {mode}.")
            scores[metric] = float(value)
        if not scores:
            raise ValueError(f"No supported metrics at seed {seed}, mode {mode}.")
        result[seed] = scores
    return result


def aggregate(root):
    """Summarize each exported metric independently; show its actual seed count."""
    rows = []
    for mode in MODES:
        data = load_summaries(root, mode)
        for metric in METRICS:
            seeds = sorted(s for s, scores in data.items() if metric in scores)
            if seeds:
                row = summarize([data[s][metric] for s in seeds])
                rows.append({"decode_mode": mode, "metric": metric,
                             "seeds": ";".join(map(str, seeds)), **row})
    if not rows:
        raise ValueError("No seed summaries found.")
    return rows


def compare(root, metric, resamples=10000, random_seed=123, *,
            other_root=None, mode_a="beam", mode_b="sampling"):
    """Match by seed ID, rejecting missing runs and unavailable metrics."""
    if metric not in METRICS:
        raise ValueError(f"Unsupported metric: {metric}")
    a = load_summaries(root, mode_a)
    b = load_summaries(other_root if other_root is not None else root, mode_b)
    if not a or set(a) != set(b):
        raise ValueError("Both groups must contain the same nonempty set of seed IDs.")
    seeds = sorted(a)
    for s in seeds:
        if metric not in a[s] or metric not in b[s]:
            raise ValueError(f"Missing {metric} for matched seed {s}.")
    result = paired_analysis([a[s][metric] for s in seeds],
                             [b[s][metric] for s in seeds],
                             resamples=resamples, random_seed=random_seed)
    return {"metric": metric, "mode_a": mode_a, "mode_b": mode_b,
            "seed_ids": seeds, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    agg = commands.add_parser("aggregate", help="Summarize scores across seeds.")
    agg.add_argument("--results", required=True, type=Path)
    agg.add_argument("--output", required=True, type=Path)
    comp = commands.add_parser("compare", help="Run a paired seed-level analysis.")
    comp.add_argument("--results", required=True, type=Path)
    comp.add_argument("--other-results", type=Path,
                      help="Optional second experiment; requires matching seeds and experimental conditions.")
    comp.add_argument("--mode-a", choices=MODES, default="beam")
    comp.add_argument("--mode-b", choices=MODES, default="sampling")
    comp.add_argument("--metric", choices=METRICS, default="rouge1")
    comp.add_argument("--resamples", type=int, default=10000)
    comp.add_argument("--random-seed", type=int, default=123)
    comp.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "aggregate":
            rows = aggregate(args.results)
        else:
            result = compare(args.results, args.metric, args.resamples, args.random_seed,
                             other_root=args.other_results, mode_a=args.mode_a, mode_b=args.mode_b)
        # Exclusive creation prevents accidentally overwriting prior results.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as f:
            if args.command == "aggregate":
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            else:
                json.dump(result, f, indent=2, allow_nan=False)
                f.write("\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Analysis error: {exc}\n")
    print(f"Analysis written to {args.output}")


if __name__ == "__main__":
    main()

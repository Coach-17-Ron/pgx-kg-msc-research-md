"""Statistics for Objectives 2 and 3, version 6.

Reads committed run outputs only. Trains nothing.

Estimates the restart standard deviation directly from the five
repeated initialisations of each Objective 3 cell. Any effect
smaller than that SD is indistinguishable from the training
procedure. Ablation effects use final-epoch metrics as primary,
because differencing two separately selected maxima biases the
estimate upward.
"""

import argparse
import json
import statistics as st
from pathlib import Path

import pandas as pd

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

MANIFEST = Path("reports/v6/run_manifest.csv")
EVALUATION = Path("reports/v6/evaluation")

ABLATIONS = (
    "no_edges", "ClinPGx", "STRING", "Reactome", "SSI_DDI"
)


def holm(pvalues):
    indexed = sorted(
        (p, i) for i, p in enumerate(pvalues) if p is not None
    )
    adjusted = [None] * len(pvalues)
    running = 0.0
    n = len(indexed)
    for rank, (p, i) in enumerate(indexed):
        value = min(1.0, (n - rank) * p)
        running = max(running, value)
        adjusted[i] = running
    return adjusted


def interval(values):
    n = len(values)
    mean = st.mean(values)
    if n < 2:
        return mean, 0.0, float("nan"), float("nan")
    sd = st.stdev(values)
    if HAVE_SCIPY:
        critical = float(sps.t.ppf(0.975, n - 1))
    else:
        critical = {2: 12.71, 3: 4.303, 4: 3.182,
                    5: 2.776}.get(n, 2.776)
    half = critical * sd / (n ** 0.5)
    return mean, sd, mean - half, mean + half


def collect_runs():
    manifest = pd.read_csv(MANIFEST)
    rows = []
    for run in manifest.itertuples(index=False):
        path = Path(run.output) / "results.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        best = payload.get("best_validation_metrics") or {}
        final = payload.get(
            "final_epoch_validation_metrics"
        ) or {}
        rows.append({
            "objective": run.objective,
            "architecture": run.architecture,
            "condition": run.condition,
            "drug_encoding": run.drug_encoding,
            "ablation": run.ablation,
            "seed": run.seed,
            "restart": run.restart,
            "best_MRR": best.get("MRR"),
            "final_MRR": final.get("MRR"),
            "best_epoch": payload.get("best_epoch"),
            "edges_used": payload.get("config", {}).get(
                "edges_used"
            ),
        })
    return pd.DataFrame(rows)


def restart_noise(runs, out_dir):
    print("=" * 68)
    print("1. RESTART NOISE")
    print("=" * 68)

    cells = runs[runs["objective"] == "O3"]
    if cells.empty:
        print("No Objective 3 runs found.")
        return None

    records = []
    for column in ("best_MRR", "final_MRR"):
        grouped = cells.groupby(
            ["condition", "ablation", "seed"]
        )[column]
        spread = grouped.agg(["std", "count"]).dropna()
        spread = spread[spread["count"] > 1]
        pooled = float((spread["std"] ** 2).mean() ** 0.5)
        records.append({
            "metric": column,
            "cells": len(spread),
            "pooled_restart_sd": pooled,
        })
        print(
            f"  {column:<12} pooled restart SD "
            f"{pooled:.4f}   over {len(spread)} cells"
        )

    frame = pd.DataFrame(records)
    frame.to_csv(out_dir / "restart_noise.csv", index=False)

    noise = float(
        frame.loc[
            frame["metric"] == "final_MRR",
            "pooled_restart_sd",
        ].iloc[0]
    )
    print(
        f"\n  Using {noise:.4f} (final epoch) as the scale "
        "for the effects below."
    )
    return noise


def graph_effects(runs, noise, out_dir):
    print("\n" + "=" * 68)
    print("2. ABLATION EFFECTS, full minus ablated")
    print("=" * 68)

    cells = runs[runs["objective"] == "O3"]
    rows = []

    for column in ("final_MRR", "best_MRR"):
        collapsed = cells.groupby(
            ["condition", "ablation", "seed"]
        )[column].mean()

        for condition in sorted(cells["condition"].unique()):
            try:
                full = collapsed.loc[(condition, "none")]
            except KeyError:
                continue

            tag = "  (primary)" if column == "final_MRR" else ""
            print(f"\n  {condition}, {column}{tag}")
            header = (
                f"    {'removed':<12}{'mean':>9}{'SD':>8}"
                f"{'95% CI':>20}{'/noise':>8}  reading"
            )
            print(header)
            print("    " + "-" * (len(header) - 4))

            for ablation in ABLATIONS:
                try:
                    other = collapsed.loc[(condition, ablation)]
                except KeyError:
                    continue
                shared = full.index.intersection(other.index)
                if len(shared) < 2:
                    continue
                deltas = [
                    float(full[s] - other[s])
                    for s in sorted(shared)
                ]
                mean, sd, low, high = interval(deltas)
                ratio = (
                    abs(mean) / noise if noise else float("nan")
                )
                if noise and abs(mean) < noise:
                    reading = "within restart noise"
                elif noise and abs(mean) < 2 * noise:
                    reading = "1-2x restart SD"
                else:
                    reading = "exceeds 2x restart SD"
                if low <= 0 <= high:
                    reading += ", CI spans zero"

                print(
                    f"    {ablation:<12}{mean:>+9.4f}{sd:>8.4f}"
                    f"{low:>+10.4f} to{high:>+8.4f}"
                    f"{ratio:>8.2f}  {reading}"
                )
                rows.append({
                    "metric": column,
                    "condition": condition,
                    "removed": ablation,
                    "seeds": len(deltas),
                    "mean_delta": mean,
                    "sd": sd,
                    "ci_low": low,
                    "ci_high": high,
                    "restart_sd": noise,
                    "effect_over_noise": ratio,
                    "ci_spans_zero": bool(low <= 0 <= high),
                })

    pd.DataFrame(rows).round(6).to_csv(
        out_dir / "ablation_effects.csv", index=False
    )


def per_drug_tests(out_dir):
    path = EVALUATION / "per_drug_test_metrics.csv"
    if not path.is_file():
        print("\n  No per-drug rows; run evaluate_v6.py.")
        return

    print("\n" + "=" * 68)
    print("3. PER-DRUG PAIRED TESTS against the MLP")
    print("=" * 68)

    frame = pd.read_csv(path)
    frame["key"] = (
        frame["seed"].astype(str) + ":"
        + frame["drug_id"].astype(str)
    )

    baseline = frame[
        frame["architecture"] == "mlp"
    ].set_index("key")

    if baseline.empty:
        print("  No MLP rows.")
        return

    for stratum in (None, True, False):
        if stratum is None:
            label = "all drugs"
            base = baseline
            pool = frame
        else:
            label = (
                "with drug-drug context" if stratum
                else "without drug-drug context"
            )
            base = baseline[
                baseline["has_drug_drug_context"] == stratum
            ]
            pool = frame[
                frame["has_drug_drug_context"] == stratum
            ]

        comparisons = []
        for (arch, cond, enc), block in pool.groupby(
            ["architecture", "condition", "drug_encoding"]
        ):
            if arch == "mlp":
                continue
            series = block.set_index("key")["MRR"]
            shared = base.index.intersection(series.index)
            if len(shared) < 10:
                continue
            comparisons.append((
                arch, cond, enc,
                series.loc[shared].tolist(),
                base.loc[shared, "MRR"].tolist(),
            ))

        if not comparisons or not HAVE_SCIPY:
            continue

        adjusted = holm([
            float(sps.ttest_rel(a, b).pvalue)
            for _, _, _, a, b in comparisons
        ])

        print(f"\n  {label} (MLP reference)")
        print(
            f"    {'model':<6}{'condition':<11}{'encoding':<11}"
            f"{'n':>5}{'mean d':>10}{'t p':>9}{'Holm':>9}"
        )
        print("    " + "-" * 61)
        for (arch, cond, enc, a, b), adj in zip(
            comparisons, adjusted
        ):
            mean = st.mean([x - y for x, y in zip(a, b)])
            p = float(sps.ttest_rel(a, b).pvalue)
            star = " *" if adj < 0.05 else ""
            print(
                f"    {arch:<6}{cond:<11}{enc:<11}{len(a):>5}"
                f"{mean:>+10.4f}{p:>9.4f}{adj:>9.4f}{star}"
            )

    print("\n    Quote the Holm column, never the nominal p.")


def stratified(out_dir):
    path = EVALUATION / "stratified_by_context.csv"
    if not path.is_file():
        return
    print("\n" + "=" * 68)
    print("4. STRATIFIED MEANS")
    print("=" * 68)
    frame = pd.read_csv(path)
    pivot = frame.pivot_table(
        index=["architecture", "condition", "drug_encoding"],
        columns="has_drug_drug_context",
        values="MRR",
    ).round(4)
    print(pivot.to_string())


def variance_components(runs, noise, out_dir):
    print("\n" + "=" * 68)
    print("5. VARIANCE COMPONENTS")
    print("=" * 68)

    cells = runs[
        (runs["objective"] == "O3")
        & (runs["ablation"] == "none")
    ]
    records = []
    for condition in sorted(cells["condition"].unique()):
        block = cells[cells["condition"] == condition]
        seed_means = block.groupby("seed")["final_MRR"].mean()
        between = (
            float(seed_means.std())
            if len(seed_means) > 1 else float("nan")
        )
        within = float(
            (
                block.groupby("seed")["final_MRR"].std() ** 2
            ).mean() ** 0.5
        )

        bare = runs[
            (runs["objective"] == "O3")
            & (runs["condition"] == condition)
            & (runs["ablation"] == "no_edges")
        ].groupby("seed")["final_MRR"].mean()
        shared = seed_means.index.intersection(bare.index)
        effect = (
            st.mean([seed_means[s] - bare[s] for s in shared])
            if len(shared) else float("nan")
        )

        print(f"\n  {condition}:")
        print(f"    which drugs were held out   {between:.4f}")
        print(f"    initialisation              {within:.4f}")
        print(f"    graph (full minus no edges) {effect:+.4f}")
        records.append({
            "condition": condition,
            "split_difficulty_sd": between,
            "initialisation_sd": within,
            "graph_effect": effect,
        })

    pd.DataFrame(records).round(6).to_csv(
        out_dir / "variance_components.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/v6/analysis")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = collect_runs()
    if runs.empty:
        raise SystemExit("No completed runs found.")

    print(f"Loaded {len(runs)} completed runs.\n")
    runs.to_csv(out_dir / "all_runs.csv", index=False)

    noise = restart_noise(runs, out_dir)
    graph_effects(runs, noise, out_dir)
    per_drug_tests(out_dir)
    stratified(out_dir)
    variance_components(runs, noise, out_dir)

    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()

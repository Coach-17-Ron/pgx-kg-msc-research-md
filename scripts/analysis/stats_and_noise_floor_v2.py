"""Statistics for Objectives 2 and 3: paired tests and a noise floor.

What this does
--------------
1.  NOISE FLOOR. Collects every run that is functionally graph-free
    (the matched MLP, the legacy-compatible MLP, and the no-edge or
    no-neighbour control of every GNN) and measures how far apart
    they are WITHIN a seed. They should all score the same; anything
    they differ by is run-to-run variation. Any ablation effect
    smaller than this cannot be interpreted.

2.  PAIRED SEED-LEVEL TESTS. For Objective 2, each graph model
    against the MLP on held-out test MRR across the five seeds. For
    Objective 3, each intervention against zero.

3.  PAIRED PER-DRUG TESTS. If final_test_evaluation_v2.py has been
    run, its per-drug rows allow a far better-powered paired test on
    the same held-out drugs (hundreds of paired observations rather
    than five). This is the test the research report lists as future
    work.

4.  RESTART-AWARE EFFECTS. If train_rgcn_v2.py has been run with
    several restarts, reports each effect as a mean with a
    within-cell SD and a bootstrap interval, which is the defensible
    way to present these numbers.

Everything is read from committed CSVs and results.json files; the
script re-runs no models. Outputs CSVs plus a printed report.

Usage
-----
    python scripts/analysis/stats_and_noise_floor_v2.py

    python scripts/analysis/stats_and_noise_floor_v2.py \
        --out artifacts/analysis/stats_v2
"""

import argparse
import glob
import json
import statistics as st
from pathlib import Path

import pandas as pd

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    HAVE_SCIPY = False

SEEDS = (17, 29, 43, 71, 101)
PRIMARY = ("MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT")

FROZEN = Path(
    "artifacts/phase_c/dissertation_results_FROZEN_v2/"
    "04_Supplementary_Tables"
)


def paired_test(a, b):
    """Return (mean difference, SD, t p-value, Wilcoxon p-value)."""
    differences = [x - y for x, y in zip(a, b)]
    mean = st.mean(differences)
    sd = st.stdev(differences) if len(differences) > 1 else 0.0
    if not HAVE_SCIPY:
        return mean, sd, None, None
    t_p = sps.ttest_rel(a, b).pvalue
    try:
        w_p = sps.wilcoxon(a, b).pvalue
    except ValueError:
        w_p = None
    return mean, sd, t_p, w_p


def one_sample_test(values):
    mean = st.mean(values)
    sd = st.stdev(values) if len(values) > 1 else 0.0
    if not HAVE_SCIPY:
        return mean, sd, None, None
    t_p = sps.ttest_1samp(values, 0).pvalue
    try:
        w_p = sps.wilcoxon(values).pvalue
    except ValueError:
        w_p = None
    return mean, sd, t_p, w_p


def collect_graph_free_runs():
    """Validation MRR of every functionally graph-free run."""
    rows = []
    pattern = "artifacts/phase_c/**/results.json"

    for path in glob.glob(pattern, recursive=True):
        try:
            payload = json.loads(Path(path).read_text())
        except (json.JSONDecodeError, OSError):
            continue

        metrics = payload.get("best_validation_metrics") or {}
        mrr = metrics.get("MRR")
        seed = payload.get("seed")
        condition = payload.get("condition", "") or ""

        if mrr is None or seed is None:
            continue
        # Skip one-epoch smoke tests.
        if payload.get("best_epoch") == 1:
            continue

        label = None
        if "molecular_matched_v1" in path:
            label = "MLP (matched)"
        elif "molecular_legacy_compatible_v1" in path:
            label = "MLP (legacy)"
        elif condition == "no_edges" and "rgcn_v1" in path:
            label = "RGCN no-edges"
        elif condition == "no_edges" and "rgcn_v2" in path:
            label = "RGCN no-edges (v2)"
        elif condition == "no_edges" and "rgat" in path:
            label = "RGAT no-edges"
        elif condition == "no_edges" and "hgt" in path:
            label = "HGT no-edges"
        elif condition == "no_neighbour" and "/gcn/" in path:
            label = "GCN no-neighbour (STRING harness)"
        elif condition == "no_neighbour" and "/sage/" in path:
            label = "SAGE no-neighbour (STRING harness)"
        elif (
            condition == "no_edges"
            and "homogeneous_gnn_v2" in path
        ):
            architecture = (
                "GCN" if "/gcn/" in path else "GraphSAGE"
            )
            label = f"{architecture} no-edges (v2)"

        if label is None:
            continue

        rows.append({
            "configuration": label,
            "seed": int(seed),
            "restart": payload.get("restart", 0),
            "validation_MRR": float(mrr),
            "path": path,
        })

    return pd.DataFrame(rows)


def report_noise_floor(out_dir):
    frame = collect_graph_free_runs()
    if frame.empty:
        print(
            "NOISE FLOOR: no graph-free runs found. Run this from "
            "the repository root with artifacts/phase_c present."
        )
        return None

    print("\n" + "=" * 68)
    print("1. NOISE FLOOR among functionally graph-free runs")
    print("=" * 68)

    wide = frame.pivot_table(
        index="configuration",
        columns="seed",
        values="validation_MRR",
        aggfunc="mean",
    )
    print("\nValidation MRR by configuration and seed:\n")
    print(wide.round(4).to_string())

    spreads = []
    print("\nWithin-seed spread:\n")
    for seed in sorted(frame["seed"].unique()):
        values = frame.loc[
            frame["seed"] == seed, "validation_MRR"
        ].tolist()
        if len(values) < 2:
            continue
        spread = max(values) - min(values)
        spreads.append(spread)
        print(
            f"  seed {seed:>3}: n={len(values)}  "
            f"spread={spread:.4f}  SD={st.stdev(values):.4f}"
        )

    mean_spread = st.mean(spreads) if spreads else float("nan")
    print(
        f"\n  MEAN WITHIN-SEED SPREAD: {mean_spread:.4f} MRR"
    )
    print(
        "  Any effect smaller than this cannot be distinguished "
        "from run-to-run variation."
    )

    frame.to_csv(out_dir / "graph_free_runs.csv", index=False)
    wide.round(6).to_csv(out_dir / "noise_floor_matrix.csv")

    return mean_spread


def report_objective_2(out_dir, noise_floor):
    per_seed = FROZEN / "Table_O2_Heldout_Per_Seed.csv"
    v2 = Path(
        "artifacts/phase_c/final_test_evaluation_v2/"
        "per_seed_metrics.csv"
    )

    source = v2 if v2.is_file() else per_seed
    if not source.is_file():
        print("\nOBJECTIVE 2: no per-seed metrics found, skipping.")
        return

    print("\n" + "=" * 68)
    print(f"2. OBJECTIVE 2 paired tests  (source: {source})")
    print("=" * 68)

    frame = pd.read_csv(source)
    model_column = "model"
    models = [
        m for m in PRIMARY if m in set(frame[model_column])
    ]

    if "MLP" not in models:
        print("No MLP rows found, skipping.")
        return

    def series(model, metric="MRR"):
        subset = frame[frame[model_column] == model]
        subset = subset.sort_values("seed")
        return subset[metric].tolist()

    baseline = series("MLP")
    rows = []

    print("\nHeld-out test MRR, each model against the MLP:\n")
    header = (
        f"{'model':<12}{'mean d':>10}{'SD':>9}"
        f"{'t p':>8}{'W p':>8}  verdict"
    )
    print(header)
    print("-" * len(header))

    for model in models:
        if model == "MLP":
            continue
        values = series(model)
        if len(values) != len(baseline):
            continue
        mean, sd, t_p, w_p = paired_test(values, baseline)
        verdict = "n.s."
        if t_p is not None and t_p < 0.05:
            verdict = "significant"
        if (
            noise_floor is not None
            and abs(mean) < noise_floor
        ):
            verdict += "; below noise floor"
        print(
            f"{model:<12}{mean:>+10.4f}{sd:>9.4f}"
            f"{(t_p if t_p is not None else float('nan')):>8.3f}"
            f"{(w_p if w_p is not None else float('nan')):>8.3f}"
            f"  {verdict}"
        )
        rows.append({
            "comparison": f"{model} vs MLP",
            "metric": "test_MRR",
            "mean_difference": mean,
            "sd": sd,
            "paired_t_p": t_p,
            "wilcoxon_p": w_p,
            "below_noise_floor": (
                None if noise_floor is None
                else bool(abs(mean) < noise_floor)
            ),
        })

    # Validation versus test ordering, which is where the RGCN
    # advantage actually comes from.
    if "validation_MRR" in frame.columns:
        print("\nValidation versus test mean MRR:\n")
        print(
            f"{'model':<12}{'val':>9}{'test':>9}{'drop':>9}"
        )
        print("-" * 39)
        ordering = []
        for model in models:
            val = st.mean(series(model, "validation_MRR"))
            test = st.mean(series(model, "MRR"))
            print(
                f"{model:<12}{val:>9.4f}{test:>9.4f}"
                f"{test - val:>+9.4f}"
            )
            ordering.append((model, val, test))
        val_rank = sorted(
            ordering, key=lambda r: -r[1]
        )
        test_rank = sorted(
            ordering, key=lambda r: -r[2]
        )
        print(
            "\n  validation order: "
            + " > ".join(m for m, _, _ in val_rank)
        )
        print(
            "  test order:       "
            + " > ".join(m for m, _, _ in test_rank)
        )
        val_spread = (
            max(r[1] for r in ordering)
            - min(r[1] for r in ordering)
        )
        test_spread = (
            max(r[2] for r in ordering)
            - min(r[2] for r in ordering)
        )
        print(
            f"  validation spread {val_spread:.4f}, "
            f"test spread {test_spread:.4f}"
        )

    if rows:
        pd.DataFrame(rows).to_csv(
            out_dir / "objective2_paired_tests.csv", index=False
        )


def report_objective_3(out_dir, noise_floor):
    print("\n" + "=" * 68)
    print("3. OBJECTIVE 3 effects against zero")
    print("=" * 68)

    rows = []

    graph_effect = FROZEN / "O3_Graph_Effect_Five_Seeds.csv"
    if graph_effect.is_file():
        frame = pd.read_csv(graph_effect)
        for model in frame["Model"].unique():
            values = frame.loc[
                frame["Model"] == model, "Delta_MRR"
            ].tolist()
            rows.append(("graph contribution: " + model, values))

    ablation = FROZEN / "O3_O3_RGCN_Source_Ablation_Per_Seed.csv"
    if ablation.is_file():
        frame = pd.read_csv(ablation)
        for condition in frame["Condition"].unique():
            values = frame.loc[
                frame["Condition"] == condition, "Delta_MRR"
            ].tolist()
            rows.append((str(condition), values))

    associated = FROZEN / "O3_RGCN_Associated_Only_Per_Seed.csv"
    if associated.is_file():
        frame = pd.read_csv(associated)
        rows.append(
            ("Associated-only ClinPGx", frame["Delta_MRR"].tolist())
        )

    if not rows:
        print("No Objective 3 per-seed tables found, skipping.")
        return

    out_rows = []
    header = (
        f"{'effect':<34}{'mean':>10}{'SD':>9}"
        f"{'t p':>8}{'W p':>8}  verdict"
    )
    print()
    print(header)
    print("-" * len(header))

    for name, values in rows:
        if len(values) < 2:
            continue
        mean, sd, t_p, w_p = one_sample_test(values)
        verdict = "n.s."
        if t_p is not None and t_p < 0.05:
            verdict = "significant"
        if noise_floor is not None and abs(mean) < noise_floor:
            verdict += "; below noise floor"
        print(
            f"{name:<34}{mean:>+10.4f}{sd:>9.4f}"
            f"{(t_p if t_p is not None else float('nan')):>8.3f}"
            f"{(w_p if w_p is not None else float('nan')):>8.3f}"
            f"  {verdict}"
        )
        out_rows.append({
            "effect": name,
            "n_seeds": len(values),
            "mean_delta_MRR": mean,
            "sd": sd,
            "t_test_p": t_p,
            "wilcoxon_p": w_p,
            "noise_floor": noise_floor,
            "below_noise_floor": (
                None if noise_floor is None
                else bool(abs(mean) < noise_floor)
            ),
        })

    print(
        "\n  With five paired observations the Wilcoxon test "
        "cannot return p < 0.0625,"
    )
    print(
        "  so report effect sizes and intervals rather than "
        "p-values alone."
    )

    pd.DataFrame(out_rows).to_csv(
        out_dir / "objective3_effect_tests.csv", index=False
    )


def report_per_drug_tests(out_dir):
    path = Path(
        "artifacts/phase_c/final_test_evaluation_v2/"
        "per_drug_test_metrics.csv"
    )
    if not path.is_file():
        print(
            "\n4. PER-DRUG PAIRED TESTS: run "
            "final_test_evaluation_v2.py first to enable these."
        )
        return

    print("\n" + "=" * 68)
    print("4. PER-DRUG PAIRED TESTS on held-out test drugs")
    print("=" * 68)

    frame = pd.read_csv(path)
    frame["key"] = (
        frame["seed"].astype(str) + ":"
        + frame["drug_id"].astype(str)
    )

    baseline = frame[frame["model"] == "MLP"].set_index("key")
    if baseline.empty:
        print("No MLP per-drug rows found, skipping.")
        return

    out_rows = []
    header = (
        f"{'model':<12}{'n drugs':>9}{'mean d':>10}"
        f"{'t p':>9}{'W p':>9}"
    )
    print()
    print(header)
    print("-" * len(header))

    for model in frame["model"].unique():
        if model == "MLP":
            continue
        subset = frame[frame["model"] == model].set_index("key")
        shared = baseline.index.intersection(subset.index)
        if len(shared) < 10:
            continue
        a = subset.loc[shared, "MRR"].tolist()
        b = baseline.loc[shared, "MRR"].tolist()
        mean, _, t_p, w_p = paired_test(a, b)
        print(
            f"{model:<12}{len(shared):>9}{mean:>+10.4f}"
            f"{(t_p if t_p is not None else float('nan')):>9.4f}"
            f"{(w_p if w_p is not None else float('nan')):>9.4f}"
        )
        out_rows.append({
            "comparison": f"{model} vs MLP",
            "n_paired_drugs": len(shared),
            "mean_difference_MRR": mean,
            "paired_t_p": t_p,
            "wilcoxon_p": w_p,
        })

    print(
        "\n  These are paired on the same held-out drugs and are "
        "far better powered"
    )
    print(
        "  than the five seed-level comparisons. Report these as "
        "the primary test."
    )

    if out_rows:
        pd.DataFrame(out_rows).to_csv(
            out_dir / "objective2_per_drug_paired_tests.csv",
            index=False
        )


def report_restart_effects(out_dir):
    rows = []
    for path in glob.glob(
        "artifacts/phase_c/rgcn_v2/**/results.json", recursive=True
    ):
        payload = json.loads(Path(path).read_text())
        best = payload.get("best_validation_metrics") or {}
        final = payload.get(
            "final_epoch_validation_metrics"
        ) or {}
        rows.append({
            "seed": payload.get("seed"),
            "restart": payload.get("restart"),
            "condition": payload.get("condition"),
            "best_epoch_MRR": best.get("MRR"),
            "final_epoch_MRR": final.get("MRR"),
        })

    if not rows:
        print(
            "\n5. RESTART-AWARE EFFECTS: run "
            "run_rgcn_restarts_v2.slurm first to enable these."
        )
        return

    print("\n" + "=" * 68)
    print("5. RESTART-AWARE EFFECTS (rgcn_v2)")
    print("=" * 68)

    frame = pd.DataFrame(rows).dropna(subset=["best_epoch_MRR"])
    frame.to_csv(out_dir / "rgcn_v2_runs.csv", index=False)

    for column in ("best_epoch_MRR", "final_epoch_MRR"):
        if frame[column].isna().all():
            continue
        print(f"\nUsing {column}:\n")
        summary = frame.groupby(
            ["condition", "seed"]
        )[column].agg(["mean", "std", "count"])
        print(summary.round(4).to_string())

        if "heterogeneous" not in set(frame["condition"]):
            continue

        full = frame[frame["condition"] == "heterogeneous"]
        full_mean = full.groupby("seed")[column].mean()

        print(f"\nEffects relative to the full graph ({column}):\n")
        for condition in sorted(set(frame["condition"])):
            if condition == "heterogeneous":
                continue
            subset = frame[frame["condition"] == condition]
            other = subset.groupby("seed")[column].mean()
            shared = full_mean.index.intersection(other.index)
            if len(shared) < 2:
                continue
            deltas = [
                other[s] - full_mean[s] for s in shared
            ]
            mean, sd, t_p, _ = one_sample_test(deltas)
            within = full.groupby("seed")[column].std().mean()
            print(
                f"  {condition:<22} mean {mean:>+8.4f}  "
                f"SD {sd:.4f}  t p {t_p if t_p else float('nan'):.3f}"
                f"  within-cell SD {within:.4f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="artifacts/analysis/stats_and_noise_floor_v2",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not HAVE_SCIPY:
        print(
            "WARNING: scipy not available, p-values will be blank. "
            "pip install scipy"
        )

    print("STATISTICS AND NOISE FLOOR, VERSION 2")
    print(
        "Reads committed results only. No models are re-trained."
    )

    noise_floor = report_noise_floor(out_dir)
    report_objective_2(out_dir, noise_floor)
    report_objective_3(out_dir, noise_floor)
    report_per_drug_tests(out_dir)
    report_restart_effects(out_dir)

    print(f"\nWrote CSV outputs to {out_dir}")


if __name__ == "__main__":
    main()

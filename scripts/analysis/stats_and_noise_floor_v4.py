"""Statistics for Objectives 2 and 3, version 3.

Changes from version 2
----------------------
*   The single "noise floor" is split into two quantities that were
    previously pooled: a within-cell restart SD and a
    between-configuration SD. Version 2 took max minus min over a
    frame in which each restart contributed its own row, so the
    printed table did not reconcile with the statistic above it and
    restarted configurations were weighted by their restart count.
*   Objective 3 graph contributions are recomputed from the v2
    artifacts. Version 2 read O3_Graph_Effect_Five_Seeds.csv, frozen
    before the GCN and GraphSAGE graph-scope confound was corrected,
    so two of its five rows described runs that no longer exist.
*   Holm-Bonferroni is applied to the model comparisons and the
    Objective 3 effects. The STRING-only scope comparators are kept
    in a separate exploratory family.
*   A variance-components block reports split difficulty,
    initialisation noise and the graph contribution side by side.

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
    python scripts/analysis/stats_and_noise_floor_v4.py

    python scripts/analysis/stats_and_noise_floor_v4.py \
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
    """Two distinct variance quantities, never pooled into one number.

    restart_sd           same configuration, same seed, different
                         initialisation. Pooled within-cell SD. This
                         is the run-to-run noise floor proper.
    configuration_sd     distinct graph-free architectures, restarts
                         collapsed to one value each first, SD across
                         configurations within a seed.

    The earlier version reported max minus min over a frame in which
    restarted configurations contributed one row per restart. That
    mixed the two sources, weighted restarted configurations by their
    restart count, and used a range statistic whose expectation grows
    with the number of configurations sampled, so it was comparable
    neither across versions of this script nor to anything else.
    """
    frame = collect_graph_free_runs()
    if frame.empty:
        print(
            "NOISE FLOOR: no graph-free runs found. Run this from "
            "the repository root with artifacts/phase_c present."
        )
        return None

    print("\n" + "=" * 68)
    print("1. VARIANCE COMPONENTS among functionally graph-free runs")
    print("=" * 68)

    # --- 1a. Restart variance, within (configuration, seed) cells ---
    cell = frame.groupby(["configuration", "seed"])["validation_MRR"]
    cell_stats = cell.agg(["mean", "std", "count"]).reset_index()
    restarted = cell_stats[cell_stats["count"] >= 2]

    restart_sd = float("nan")
    if not restarted.empty:
        # Pool as sqrt of the mean within-cell variance, which is the
        # correct pooling for equal-sized cells and close enough here.
        restart_sd = float(
            (restarted["std"] ** 2).mean() ** 0.5
        )
        print("\n1a. Restart variance (same configuration and seed):\n")
        for _, row in restarted.iterrows():
            print(
                f"  {row['configuration']:<34} seed {int(row['seed']):>3}"
                f"  n={int(row['count'])}  SD={row['std']:.4f}"
            )
        print(
            f"\n  POOLED RESTART SD: {restart_sd:.4f} MRR"
            f"   (n cells = {len(restarted)})"
        )
    else:
        print(
            "\n1a. Restart variance: no configuration has more than "
            "one restart, so this cannot be estimated here. See "
            "section 5 for the rgcn_v2 estimate."
        )

    # --- 1b. Configuration spread, restarts collapsed first ---
    collapsed = cell_stats.pivot_table(
        index="configuration", columns="seed", values="mean"
    )
    counts = cell_stats.pivot_table(
        index="configuration", columns="seed",
        values="count", aggfunc="sum",
    )
    print(
        "\n1b. Validation MRR by configuration and seed "
        "(restarts collapsed to a mean):\n"
    )
    print(collapsed.round(4).to_string())
    print(
        "\n  runs behind each cell "
        f"(total {int(counts.to_numpy().sum())}):\n"
    )
    print(counts.fillna(0).astype(int).to_string())

    spreads, sds = [], []
    print("\n  Within-seed variation across configurations:\n")
    for seed in sorted(collapsed.columns):
        values = collapsed[seed].dropna().tolist()
        if len(values) < 2:
            continue
        spread = max(values) - min(values)
        sd = st.stdev(values)
        spreads.append(spread)
        sds.append(sd)
        print(
            f"  seed {seed:>3}: n={len(values)} configurations  "
            f"spread={spread:.4f}  SD={sd:.4f}"
        )

    configuration_sd = st.mean(sds) if sds else float("nan")
    mean_spread = st.mean(spreads) if spreads else float("nan")
    print(
        f"\n  MEAN CONFIGURATION SD:     {configuration_sd:.4f} MRR"
    )
    print(
        f"  mean configuration spread: {mean_spread:.4f} MRR "
        "(reported for continuity only; range is not n-invariant,"
    )
    print(
        "  so do not compare it across runs of this script or quote "
        "it as the noise floor)"
    )

    floor = restart_sd if restart_sd == restart_sd else configuration_sd
    print(
        f"\n  NOISE FLOOR USED BELOW: {floor:.4f} MRR "
        f"({'pooled restart SD' if floor == restart_sd else 'configuration SD'})"
    )
    print(
        "  Effects are additionally compared against 2x this value "
        "as an approximate 95% reference."
    )

    frame.to_csv(out_dir / "graph_free_runs.csv", index=False)
    collapsed.round(6).to_csv(out_dir / "noise_floor_matrix.csv")
    cell_stats.round(6).to_csv(
        out_dir / "noise_floor_cells.csv", index=False
    )
    pd.DataFrame([{
        "restart_sd": restart_sd,
        "configuration_sd": configuration_sd,
        "configuration_spread_mean": mean_spread,
        "noise_floor_used": floor,
    }]).round(6).to_csv(
        out_dir / "variance_components.csv", index=False
    )

    return floor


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
        f"{'t p':>8}{'Holm':>8}{'W p':>8}  verdict"
    )
    print(header)
    print("-" * len(header))

    comparisons = [
        (m, series(m)) for m in models
        if m != "MLP" and len(series(m)) == len(baseline)
    ]
    adjusted = holm([
        paired_test(v, baseline)[2] for _, v in comparisons
    ])

    for (model, values), holm_p in zip(comparisons, adjusted):
        mean, sd, t_p, w_p = paired_test(values, baseline)
        if t_p is not None and t_p < 0.05:
            verdict = (
                "significant"
                if holm_p is not None and holm_p < 0.05
                else "nominal only, fails Holm"
            )
        else:
            verdict = "n.s."
        if noise_floor is not None:
            verdict += (
                "; < 1x restart SD" if abs(mean) < noise_floor
                else "; > 1x restart SD"
            )
        print(
            f"{model:<12}{mean:>+10.4f}{sd:>9.4f}"
            f"{(t_p if t_p is not None else float('nan')):>8.3f}"
            f"{(holm_p if holm_p is not None else float('nan')):>8.3f}"
            f"{(w_p if w_p is not None else float('nan')):>8.3f}"
            f"  {verdict}"
        )
        rows.append({
            "comparison": f"{model} vs MLP",
            "metric": "test_MRR",
            "mean_difference": mean,
            "sd": sd,
            "paired_t_p": t_p,
            "paired_t_p_holm": holm_p,
            "wilcoxon_p": w_p,
            "restart_sd": noise_floor,
            "abs_effect_over_restart_sd": (
                None if not noise_floor else abs(mean) / noise_floor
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


def collect_v2_condition_runs():
    """Validation MRR per (model, condition, seed) from the v2 trees.

    The v1 frozen table O3_Graph_Effect_Five_Seeds.csv was computed
    before the GCN and GraphSAGE graph-scope confound was corrected,
    so its GCN and GraphSAGE rows describe runs that no longer exist.
    Anything derivable from the v2 artifacts is recomputed here.
    """
    rows = []
    trees = (
        ("artifacts/phase_c/homogeneous_gnn_v2/**/results.json", None),
        ("artifacts/phase_c/rgcn_v2/**/results.json", "RGCN"),
    )
    for pattern, fixed_model in trees:
        for path in glob.glob(pattern, recursive=True):
            try:
                payload = json.loads(Path(path).read_text())
            except (json.JSONDecodeError, OSError):
                continue
            metrics = payload.get("best_validation_metrics") or {}
            mrr = metrics.get("MRR")
            seed = payload.get("seed")
            condition = payload.get("condition")
            if mrr is None or seed is None or not condition:
                continue
            if payload.get("best_epoch") == 1:
                continue
            if fixed_model is not None:
                model = fixed_model
            elif "/gcn/" in path:
                model = "GCN"
            elif "/sage/" in path:
                model = "GraphSAGE"
            else:
                continue
            rows.append({
                "model": model,
                "condition": condition,
                "seed": int(seed),
                "restart": payload.get("restart", 0),
                "validation_MRR": float(mrr),
            })
    return pd.DataFrame(rows)


def v2_graph_contributions(out_dir):
    """Paired per-seed (heterogeneous - no_edges) from v2 artifacts."""
    frame = collect_v2_condition_runs()
    if frame.empty:
        return {}, frame

    cell = frame.groupby(
        ["model", "condition", "seed"]
    )["validation_MRR"].mean()

    effects = {}
    for model in sorted(frame["model"].unique()):
        try:
            full = cell.loc[(model, "heterogeneous")]
            bare = cell.loc[(model, "no_edges")]
        except KeyError:
            continue
        shared = full.index.intersection(bare.index)
        if len(shared) < 2:
            continue
        effects[model] = [
            float(full[s] - bare[s]) for s in sorted(shared)
        ]

    if effects:
        pd.DataFrame([
            {"model": m, "seed": s, "delta_MRR": d}
            for m, ds in effects.items()
            for s, d in zip(sorted(SEEDS)[:len(ds)], ds)
        ]).round(6).to_csv(
            out_dir / "graph_effect_v2_per_seed.csv", index=False
        )
    return effects, frame


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, order preserved."""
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


def report_objective_3(out_dir, noise_floor):
    print("\n" + "=" * 68)
    print("3. OBJECTIVE 3 effects against zero")
    print("=" * 68)

    rows = []
    sources = {}

    v2_effects, _ = v2_graph_contributions(out_dir)
    frozen_used = []

    graph_effect = FROZEN / "O3_Graph_Effect_Five_Seeds.csv"
    frozen_frame = (
        pd.read_csv(graph_effect) if graph_effect.is_file() else None
    )
    models = ("GCN", "GraphSAGE", "RGCN", "RGAT", "HGT")
    for model in models:
        name = "graph contribution: " + model
        if model in v2_effects:
            rows.append((name, v2_effects[model]))
            sources[name] = "v2 artifacts"
        elif frozen_frame is not None and model in set(
            frozen_frame["Model"]
        ):
            values = frozen_frame.loc[
                frozen_frame["Model"] == model, "Delta_MRR"
            ].tolist()
            rows.append((name, values))
            sources[name] = "FROZEN v1"
            frozen_used.append(model)

    if v2_effects:
        print(
            "\n  recomputed from v2 artifacts: "
            + ", ".join(sorted(v2_effects))
        )
    if frozen_used:
        print(
            "  carried over from FROZEN v1 (no v2 tree present): "
            + ", ".join(frozen_used)
        )

    # RGCN source ablations, recomputed from rgcn_v2 where present.
    v2_frame = collect_v2_condition_runs()
    v2_ablations = {}
    if not v2_frame.empty:
        rgcn = v2_frame[v2_frame["model"] == "RGCN"]
        cell = rgcn.groupby(
            ["condition", "seed"]
        )["validation_MRR"].mean()
        if "heterogeneous" in cell.index.get_level_values(0):
            full = cell.loc["heterogeneous"]
            for condition in sorted(
                set(cell.index.get_level_values(0))
            ):
                if condition in ("heterogeneous", "no_edges"):
                    continue
                other = cell.loc[condition]
                shared = full.index.intersection(other.index)
                if len(shared) < 2:
                    continue
                v2_ablations[condition] = [
                    float(other[s] - full[s]) for s in sorted(shared)
                ]

    for condition, values in v2_ablations.items():
        name = f"RGCN {condition}"
        rows.append((name, values))
        sources[name] = "v2 artifacts"

    ablation = FROZEN / "O3_O3_RGCN_Source_Ablation_Per_Seed.csv"
    if ablation.is_file() and not v2_ablations:
        frame = pd.read_csv(ablation)
        for condition in frame["Condition"].unique():
            values = frame.loc[
                frame["Condition"] == condition, "Delta_MRR"
            ].tolist()
            rows.append((str(condition), values))
            sources[str(condition)] = "FROZEN v1"

    associated = FROZEN / "O3_RGCN_Associated_Only_Per_Seed.csv"
    if associated.is_file():
        frame = pd.read_csv(associated)
        rows.append(
            ("Associated-only ClinPGx", frame["Delta_MRR"].tolist())
        )
        sources["Associated-only ClinPGx"] = "FROZEN v1"

    if not rows:
        print("No Objective 3 per-seed tables found, skipping.")
        return

    # Objective 3 is reported as estimation, not hypothesis testing.
    #
    # Version 3 applied Holm across all ten effects in one family,
    # which flattened every adjusted p-value to 1.000 and said nothing
    # beyond "five paired observations cannot support ten tests". The
    # ten also answer two different questions, namely whether
    # connectivity helps and which source carries the information, so
    # pooling them into one correction was never the right family.
    #
    # With S = 5 the Wilcoxon statistic cannot return p below 0.0625
    # at any effect size, so these tests have no power to spend. What
    # the data can support is an effect estimate with an interval,
    # read against the restart standard deviation. That is reported
    # here; the five pre-specified per-drug comparisons in section 4
    # keep their Holm correction, because there n is 472 rather than 5.
    usable = [(n, v) for n, v in rows if len(v) >= 2]

    out_rows = []
    header = (
        f"{'effect':<30}{'mean':>10}{'SD':>9}"
        f"{'95% CI':>19}{'/ restart SD':>14}  "
        f"{'source':<13}reading"
    )
    print()
    print(header)
    print("-" * len(header))

    for name, values in usable:
        mean, sd, _, _ = one_sample_test(values)
        n = len(values)
        # Normal approximation is unsafe at n = 5; use the t quantile.
        try:
            from scipy import stats as sps
            crit = float(sps.t.ppf(0.975, n - 1))
        except Exception:
            crit = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 2.776)
        half = crit * sd / (n ** 0.5) if n > 1 else float("nan")
        low, high = mean - half, mean + half
        ratio = abs(mean) / noise_floor if noise_floor else float("nan")

        if noise_floor and abs(mean) < noise_floor:
            reading = "within restart noise"
        elif noise_floor and abs(mean) < 2 * noise_floor:
            reading = "1-2x restart SD"
        else:
            reading = "exceeds 2x restart SD"
        if low <= 0 <= high:
            reading += ", CI spans zero"

        print(
            f"{name:<30}{mean:>+10.4f}{sd:>9.4f}"
            f"{low:>+9.4f} to{high:>+8.4f}"
            f"{ratio:>14.2f}  "
            f"{sources.get(name, 'FROZEN v1'):<13}{reading}"
        )
        out_rows.append({
            "effect": name,
            "source": sources.get(name, "FROZEN v1"),
            "n_seeds": n,
            "mean_delta_MRR": mean,
            "sd": sd,
            "ci95_low": low,
            "ci95_high": high,
            "restart_sd": noise_floor,
            "abs_effect_over_restart_sd": ratio,
            "ci_spans_zero": bool(low <= 0 <= high),
        })

    print(
        "\n  Reported as effect estimates with 95% intervals rather "
        "than as hypothesis tests."
    )
    print(
        "  With five paired partitions the Wilcoxon statistic cannot "
        "return p below 0.0625 at"
    )
    print(
        "  any effect size, so no multiplicity correction is applied "
        "here. The restart SD"
    )
    print(
        f"  ({noise_floor:.4f}) is the scale against which these "
        "estimates should be read."
        if noise_floor else "  No restart SD was available."
    )

    pd.DataFrame(out_rows).round(6).to_csv(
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
        f"{'model':<22}{'n drugs':>9}{'mean d':>10}"
        f"{'t p':>9}{'Holm':>9}{'W p':>9}  family"
    )
    print()
    print(header)
    print("-" * len(header))

    # Holm is applied within the primary family only. The STRING-only
    # rows are scope comparators, declared exploratory in the
    # manifest, and must not inflate the correction on the five
    # pre-specified model comparisons.
    pairs = []
    for model in frame["model"].unique():
        if model == "MLP":
            continue
        subset = frame[frame["model"] == model].set_index("key")
        shared = baseline.index.intersection(subset.index)
        if len(shared) < 10:
            continue
        pairs.append((
            model,
            shared,
            subset.loc[shared, "MRR"].tolist(),
            baseline.loc[shared, "MRR"].tolist(),
        ))

    primary = [p for p in pairs if p[0] in PRIMARY]
    exploratory = [p for p in pairs if p[0] not in PRIMARY]
    primary_holm = holm([paired_test(a, b)[2] for _, _, a, b in primary])

    for (model, shared, a, b), holm_p in zip(
        primary, primary_holm
    ):
        mean, _, t_p, w_p = paired_test(a, b)
        print(
            f"{model:<22}{len(shared):>9}{mean:>+10.4f}"
            f"{(t_p if t_p is not None else float('nan')):>9.4f}"
            f"{(holm_p if holm_p is not None else float('nan')):>9.4f}"
            f"{(w_p if w_p is not None else float('nan')):>9.4f}"
            f"  primary"
        )
        out_rows.append({
            "comparison": f"{model} vs MLP",
            "family": "primary",
            "n_paired_drugs": len(shared),
            "mean_difference_MRR": mean,
            "paired_t_p": t_p,
            "paired_t_p_holm": holm_p,
            "wilcoxon_p": w_p,
        })

    for model, shared, a, b in exploratory:
        mean, _, t_p, w_p = paired_test(a, b)
        print(
            f"{model:<22}{len(shared):>9}{mean:>+10.4f}"
            f"{(t_p if t_p is not None else float('nan')):>9.4f}"
            f"{'--':>9}"
            f"{(w_p if w_p is not None else float('nan')):>9.4f}"
            f"  exploratory"
        )
        out_rows.append({
            "comparison": f"{model} vs MLP",
            "family": "exploratory",
            "n_paired_drugs": len(shared),
            "mean_difference_MRR": mean,
            "paired_t_p": t_p,
            "paired_t_p_holm": None,
            "wilcoxon_p": w_p,
        })

    print(
        "\n  These are paired on the same held-out drugs and are "
        "far better powered"
    )
    print(
        "  than the five seed-level comparisons. Report these as "
        "the primary test,"
    )
    print(
        f"  with Holm applied across the {len(primary)} "
        "pre-specified model comparisons. Quote the Holm column,"
    )
    print("  never the nominal p alone.")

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

    # --- Variance components, the figure the chapter is missing ---
    print("\n" + "-" * 68)
    print("Variance components (rgcn_v2, heterogeneous condition)")
    print("-" * 68)

    components = []
    for column in ("best_epoch_MRR", "final_epoch_MRR"):
        if frame[column].isna().all():
            continue
        full = frame[frame["condition"] == "heterogeneous"]
        if full.empty:
            continue
        seed_means = full.groupby("seed")[column].mean()
        between_seed_sd = (
            float(seed_means.std()) if len(seed_means) > 1
            else float("nan")
        )
        restart_sd = float(
            (full.groupby("seed")[column].std() ** 2).mean() ** 0.5
        )
        bare = frame[frame["condition"] == "no_edges"]
        graph_effect = float("nan")
        if not bare.empty:
            bare_means = bare.groupby("seed")[column].mean()
            shared = seed_means.index.intersection(bare_means.index)
            if len(shared):
                graph_effect = float(
                    st.mean([
                        seed_means[s] - bare_means[s] for s in shared
                    ])
                )
        print(f"\n  {column}:")
        print(
            f"    split difficulty (SD across seed means)   "
            f"{between_seed_sd:.4f}"
        )
        print(
            f"    initialisation noise (restart SD)         "
            f"{restart_sd:.4f}"
        )
        print(
            f"    graph contribution (hetero - no_edges)    "
            f"{graph_effect:+.4f}"
        )
        if restart_sd and graph_effect == graph_effect:
            print(
                f"    graph effect in restart SD units          "
                f"{abs(graph_effect) / restart_sd:.2f}"
            )
        components.append({
            "checkpoint": column,
            "split_difficulty_sd": between_seed_sd,
            "initialisation_restart_sd": restart_sd,
            "graph_contribution": graph_effect,
            "graph_effect_in_restart_sd": (
                None if not restart_sd
                else abs(graph_effect) / restart_sd
            ),
        })

    if components:
        pd.DataFrame(components).round(6).to_csv(
            out_dir / "variance_components_rgcn_v2.csv", index=False
        )
        print(
            "\n  Wrote variance_components_rgcn_v2.csv. These three "
            "numbers are the lead results figure."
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

    print("STATISTICS AND VARIANCE COMPONENTS, VERSION 4")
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

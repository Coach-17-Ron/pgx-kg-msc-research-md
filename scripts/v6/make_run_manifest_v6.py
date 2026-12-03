"""Enumerate every v6 training run as a manifest.

The v5 arrays computed their configuration from the array index
with shell arithmetic, so the mapping from task number to
experiment lived only in the Slurm file. Here every run is a
row and the array script reads row SLURM_ARRAY_TASK_ID.

Objective 2: six architectures x five seeds, under both graph
conditions and both drug encodings. The MLP ignores the graph,
so it appears once per seed rather than four times.

Objective 3: RGCN x five seeds x five restarts x six conditions,
under both graph conditions, using the graph drug encoding.
Under strict with the molecular encoding every source ablation
is provably inert, so GPU time there would buy nothing.
"""

import argparse
from pathlib import Path

import pandas as pd

SEEDS = (17, 29, 43, 71, 101)
CONDITIONS = ("strict", "connected")
ENCODINGS = ("molecular", "graph")
GNN = ("gcn", "sage", "rgcn", "rgat", "hgt")
ABLATIONS = (
    "none", "no_edges",
    "ClinPGx", "STRING", "Reactome", "SSI_DDI",
)
RESTARTS = (0, 1, 2, 3, 4)


def objective2():
    rows = []
    for seed in SEEDS:
        rows.append({
            "objective": "O2",
            "architecture": "mlp",
            "condition": "strict",
            "drug_encoding": "molecular",
            "ablation": "none",
            "seed": seed,
            "restart": 0,
        })

    for condition in CONDITIONS:
        for encoding in ENCODINGS:
            for architecture in GNN:
                for seed in SEEDS:
                    rows.append({
                        "objective": "O2",
                        "architecture": architecture,
                        "condition": condition,
                        "drug_encoding": encoding,
                        "ablation": "none",
                        "seed": seed,
                        "restart": 0,
                    })
    return rows


def objective3():
    rows = []
    for condition in CONDITIONS:
        for ablation in ABLATIONS:
            for seed in SEEDS:
                for restart in RESTARTS:
                    rows.append({
                        "objective": "O3",
                        "architecture": "rgcn",
                        "condition": condition,
                        "drug_encoding": "graph",
                        "ablation": ablation,
                        "seed": seed,
                        "restart": restart,
                    })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="reports/v6/run_manifest.csv"
    )
    args = parser.parse_args()

    rows = objective2() + objective3()

    frame = pd.DataFrame(rows)
    keys = [
        "architecture", "condition", "drug_encoding",
        "ablation", "seed", "restart",
    ]
    duplicated = int(frame.duplicated(keys).sum())
    frame = frame.drop_duplicates(keys).reset_index(drop=True)
    frame.insert(0, "index", range(1, len(frame) + 1))

    frame["output"] = (
        "artifacts/v6_runs/" + frame["condition"]
        + "/" + frame["architecture"]
        + "/" + frame["drug_encoding"]
        + "/" + frame["ablation"]
        + "/seed_" + frame["seed"].astype(str)
        + "/restart_" + frame["restart"].astype(str)
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    print("=" * 64)
    print("V6 RUN MANIFEST")
    print("=" * 64)
    print(f"total runs: {len(frame)}")
    if duplicated:
        print(
            f"  (merged {duplicated} rows shared between "
            "objectives)"
        )
    print()
    print(
        frame.groupby(
            ["objective", "condition", "drug_encoding"]
        ).size().to_string()
    )
    print()
    print("by architecture:")
    print(frame.groupby("architecture").size().to_string())
    print(f"\nWrote {out}")
    print(
        f"\nSubmit with:  sbatch --array=1-{len(frame)}%8 "
        "scripts/v6/run_array_v6.slurm"
    )


if __name__ == "__main__":
    main()

"""Objective 4 shortlist, ranked by climb over the gene prior.

Why not consensus rank
----------------------
The v5 shortlist took the pairs every model agreed on. 22 of its
30 pairs involve a gene in the training top 20, median
popularity rank 9, and the gene-popularity prior alone reaches
78% of the best model's held-out MRR. Agreement among six models
that share one input representation, one training set and one
candidate universe mostly means they learned the same prior.

What this ranks by
------------------
For each drug and candidate gene, two ranks over the same
eligible set: where the model puts the gene, and where training
frequency alone would put it.

A pair qualifies only if the models' median rank is in the top
K, since a hypothesis at rank 400 is not worth a literature
search however far it climbed. Qualifying pairs are ordered by

    climb = log(popularity_rank) - log(median_model_rank)

A gene the prior already ranks first earns nothing. A gene the
prior buries at 900 and the model lifts to 4 scores highly.

Reciprocal-rank lift is recorded but is not the ordering: it is
dominated by the model rank, so a gene the prior puts 6th and
the model puts 1st outranks one the prior puts 900th and the
model puts 5th, reintroducing the bias.

Honest framing
--------------
v6 found no architecture beating the molecular baseline on
held-out drugs. A shortlist drawn from these models orders
hypotheses for review; it is not evidence the ordering is
correct. High-climb pairs will tend to involve less-studied
genes with thinner literature, which is the cost of controlling
for the prior.

Validation drugs only, so Objective 4 leaves the test partition
untouched.
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, "scripts/phase_c")
sys.path.insert(0, "scripts/v6")

from train_v6 import Ranker, build_graph_inputs  # noqa: E402

SEEDS = (17, 29, 43, 71, 101)
ARCHITECTURES = ("mlp", "gcn", "sage", "rgcn", "rgat", "hgt")

SUPERVISION = Path("data/splits/v5_supervision_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")
LABELS = Path("data/processed/clinpgx_v1/drug_gene_labels.csv")
SYMBOLS = Path(
    "data/processed/gene_mapping/"
    "clinpgx_gene_identifier_candidates.csv"
)


def read_csv(path, **kwargs):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False, **kwargs
    )


def curated_pairs():
    """Every ClinPGx drug-gene pair, whatever its association."""
    frame = read_csv(LABELS)
    drug = (
        frame["drug_id"]
        if frame["drug_id"].iloc[0].startswith("Chemical:")
        else "Chemical:" + frame["drug_id"]
    )
    gene = (
        frame["gene_id"]
        if frame["gene_id"].iloc[0].startswith("Gene:")
        else "Gene:" + frame["gene_id"]
    )
    return set(zip(drug, gene))


def popularity_rank(seed, candidates):
    """Rank each candidate gene by training frequency.

    Midranks, not an arbitrary order within ties. Several
    hundred candidate genes have zero training drugs. Breaking
    that tie by node key ordered them alphabetically, so a
    climb from "rank 916" to rank 2 was measured against an
    accession number rather than against any prior. With
    midranks every equally-supported gene shares one rank, the
    climbs tie, and corroboration breaks the tie instead.
    """
    train = read_csv(
        SUPERVISION / f"seed_{seed}" / "train_positive.csv"
    )
    counts = Counter(train["gene_node"])
    support = pd.Series(
        {g: float(counts[g]) for g in candidates},
        dtype=float,
    )
    ranks = support.rank(ascending=False, method="average")
    return ranks.to_dict(), dict(counts)


def load_run(condition, architecture, encoding, seed, restart=0):
    path = Path(
        f"artifacts/v6_runs/{condition}/{architecture}"
        f"/{encoding}/none/seed_{seed}/restart_{restart}"
        "/best_checkpoint.pt"
    )
    if not path.is_file():
        return None
    return torch.load(
        path, map_location="cpu", weights_only=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition", default="strict",
        choices=["strict", "connected"],
    )
    parser.add_argument(
        "--drug-encoding", default="molecular",
        choices=["molecular", "graph"],
    )
    parser.add_argument(
        "--partition", default="validation",
        choices=["validation", "test"],
    )
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument(
        "--max-model-rank", type=int, default=10,
        help="A pair qualifies only if the models' median rank "
             "is this good or better.",
    )
    parser.add_argument(
        "--per-gene", type=int, default=2,
        help="Most shortlisted pairs sharing one gene.",
    )
    parser.add_argument(
        "--per-drug", type=int, default=2,
        help="Most shortlisted pairs sharing one drug.",
    )
    parser.add_argument(
        "--min-gene-support", type=int, default=0,
        help="Require the gene to have at least this many "
             "training drugs, so the prior it climbs over is "
             "a real baseline rather than near-absent.",
    )
    parser.add_argument(
        "--cache-dir", default="reports/v6/objective4_cache",
        help="Where seed-level nominations are cached.",
    )
    parser.add_argument(
        "--reuse-nominations", action="store_true",
        help="Skip scoring and re-rank the cached nominations.",
    )
    parser.add_argument(
        "--require-corroboration", action="store_true",
        help="Shortlist only pairs nominated under every seed "
             "in which the drug was held out (needs >=2).",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out", default="reports/v6/objective4"
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = (
        f"{args.condition}_{args.drug_encoding}"
        f"_{args.partition}"
    )
    cache_nominations = cache_dir / f"nominations_{tag}.csv"
    cache_eligibility = cache_dir / f"eligibility_{tag}.csv"

    curated = curated_pairs()
    symbols = read_csv(SYMBOLS)
    symbol_of = dict(
        zip(symbols["node_key"], symbols["Symbol"])
    )

    root = Path(f"artifacts/pyg/v6_{args.condition}")
    vocabulary = [
        tuple(r) for r in
        json.loads(
            (root / "manifest.json").read_text()
        )["relation_vocabulary"]
    ]

    print("=" * 68)
    print("OBJECTIVE 4 SHORTLIST (v6, climb over gene prior)")
    print("=" * 68)
    print(f"condition   {args.condition}")
    print(f"encoding    {args.drug_encoding}")
    print(f"partition   {args.partition}")
    print(f"max model rank  {args.max_model_rank}")
    print(f"curated pairs excluded  {len(curated)}\n")

    rows = []
    # A drug can only be nominated under a seed in which it
    # landed in the chosen partition. Most drugs are eligible
    # under one seed only, so a raw recurrence count measures
    # opportunity, not agreement. Record the denominator.
    eligible_seeds = defaultdict(set)

    seeds_to_run = () if args.reuse_nominations else SEEDS

    for seed in seeds_to_run:
        seed_dir = root / f"seed_{seed}"
        graph = torch.load(
            seed_dir / "heterodata.pt",
            map_location="cpu",
            weights_only=False,
        )
        supervision = torch.load(
            seed_dir / "supervision.pt",
            map_location="cpu",
            weights_only=False,
        )
        index = pd.read_csv(
            seed_dir / "node_index.csv",
            dtype={
                "node_key": str,
                "node_type": str,
                "local_id": int,
            },
        )
        key_of = {
            (r.node_type, int(r.local_id)): r.node_key
            for r in index.itertuples(index=False)
        }
        id_of = {v: k for k, v in key_of.items()}

        split = read_csv(SPLITS / f"seed_{seed}.csv")
        name_of = dict(zip(split["node_key"], split["name"]))
        wanted = set(
            split.loc[
                split["split"].eq(args.partition), "node_key"
            ]
        )
        drugs = sorted(
            id_of[k][1] for k in wanted if k in id_of
        )
        if not drugs:
            raise SystemExit(
                f"seed {seed}: no {args.partition} drugs found"
            )

        for local_id in drugs:
            eligible_seeds[
                key_of[("Chemical", local_id)]
            ].add(seed)

        candidates = supervision["candidate_gene_local_ids"]
        candidate_keys = [
            key_of[("Gene", int(g))] for g in candidates
        ]
        prior, counts = popularity_rank(seed, candidate_keys)

        molecular = torch.cat(
            [
                graph["Chemical"].morgan_fp,
                graph["Chemical"].descriptors_raw,
            ],
            dim=1,
        )
        available = graph[
            "Chemical"
        ].molecular_feature_available.clone()
        train_drugs = torch.unique(
            supervision["train_positive"][0], sorted=True
        )
        descriptors = molecular[:, 2048:]
        reference = descriptors[train_drugs]
        mean = reference.mean(dim=0)
        std = reference.std(dim=0, unbiased=False)
        std = torch.where(std > 1e-8, std, torch.ones_like(std))
        molecular[:, 2048:] = (
            (descriptors - mean) / std
        ).clamp(-10, 10)
        molecular = molecular.to(device)
        available = available.to(device)

        graph_inputs = build_graph_inputs(
            graph, vocabulary, None, device
        )

        drug_tensor = torch.tensor(drugs, dtype=torch.long)
        per_model = {}

        for architecture in ARCHITECTURES:
            checkpoint = load_run(
                args.condition, architecture,
                args.drug_encoding, seed,
            )
            if checkpoint is None and architecture == "mlp":
                checkpoint = load_run(
                    "strict", "mlp", "molecular", seed
                )
            if checkpoint is None:
                print(
                    f"  seed {seed}: no {architecture} "
                    "checkpoint, skipped"
                )
                continue

            inputs = graph_inputs
            if architecture == "mlp":
                inputs = dict(graph_inputs)
                inputs["edge_index"] = graph_inputs[
                    "edge_index"
                ][:, :0]
                inputs["edge_type"] = graph_inputs[
                    "edge_type"
                ][:0]
                inputs["homogeneous_edge_index"] = inputs[
                    "edge_index"
                ]
                inputs["edge_index_dict"] = {
                    r: v[:, :0] for r, v in
                    graph_inputs["edge_index_dict"].items()
                }

            model = Ranker(
                architecture,
                graph_inputs["counts"],
                graph.metadata(),
                len(vocabulary),
                len(candidates),
                0 if architecture == "mlp" else 2,
                checkpoint.get(
                    "drug_encoding", args.drug_encoding
                ),
            ).to(device)
            model.load_state_dict(
                checkpoint["model_state_dict"], strict=True
            )
            model.eval()

            with torch.no_grad():
                scores = model(
                    drug_tensor.to(device), molecular,
                    available, inputs,
                    candidates.to(device),
                ).cpu()

            order = scores.argsort(dim=1, descending=True)
            ranks = torch.empty_like(order)
            positions = torch.arange(
                1, order.shape[1] + 1
            ).expand_as(order)
            ranks.scatter_(1, order, positions)
            per_model[architecture] = ranks

        if not per_model:
            continue

        available_models = sorted(per_model)
        for i, drug_local in enumerate(drugs):
            drug_key = key_of[("Chemical", drug_local)]
            for j, gene_key in enumerate(candidate_keys):
                if (drug_key, gene_key) in curated:
                    continue

                model_ranks = {
                    m: int(per_model[m][i, j])
                    for m in available_models
                }
                mean_rr = sum(
                    1.0 / r for r in model_ranks.values()
                ) / len(model_ranks)
                prior_rank = prior[gene_key]
                lift = mean_rr - 1.0 / prior_rank
                median_rank = int(
                    pd.Series(
                        list(model_ranks.values())
                    ).median()
                )

                if median_rank > args.max_model_rank:
                    continue
                climb = math.log(prior_rank) - math.log(
                    median_rank
                )
                if climb <= 0:
                    continue

                rows.append({
                    "seed": seed,
                    "drug_node": drug_key,
                    "gene_node": gene_key,
                    "drug_name": name_of.get(drug_key, ""),
                    "gene_symbol": symbol_of.get(
                        gene_key, gene_key
                    ),
                    "climb": round(climb, 6),
                    "lift": round(lift, 6),
                    "mean_reciprocal_rank": round(mean_rr, 6),
                    "popularity_rank": prior_rank,
                    "training_drugs_for_gene": counts.get(
                        gene_key, 0
                    ),
                    "best_model_rank": min(
                        model_ranks.values()
                    ),
                    "median_model_rank": median_rank,
                    **{
                        f"rank_{m}": model_ranks[m]
                        for m in available_models
                    },
                })

        print(
            f"  seed {seed:>3}  {len(drugs)} drugs  "
            f"{len(available_models)} models  "
            f"{len(rows)} candidates so far",
            flush=True,
        )

    if args.reuse_nominations:
        if not cache_nominations.is_file():
            raise SystemExit(f"no cache at {cache_nominations}")
        frame_in = pd.read_csv(cache_nominations)
        eligible_seeds = defaultdict(set)
        for record in pd.read_csv(
            cache_eligibility
        ).itertuples(index=False):
            eligible_seeds[record.drug_node].add(
                int(record.seed)
            )
        print(
            f"reused {len(frame_in)} nominations "
            f"({len(eligible_seeds)} drugs) from cache"
        )
    else:
        if not rows:
            raise SystemExit(
                "No candidates. Are the runs present?"
            )
        frame_in = pd.DataFrame(rows)
        frame_in.to_csv(cache_nominations, index=False)
        pd.DataFrame([
            {"drug_node": key, "seed": seed}
            for key, seeds in eligible_seeds.items()
            for seed in sorted(seeds)
        ]).to_csv(cache_eligibility, index=False)
        print(f"cached nominations to {cache_nominations}")

    frame = frame_in.sort_values(
        ["climb", "median_model_rank"],
        ascending=[False, True],
    ).reset_index(drop=True)
    frame.to_csv(
        out_dir / "all_candidates_by_climb.csv", index=False
    )

    # The same pair can be nominated under several seeds,
    # because each seed partitions the drugs independently.
    # Collapse to one row per pair, keeping its best climb and
    # recording how many seeds nominated it. Recurrence across
    # independent splits is evidence, so it breaks ties; it
    # must not buy a second slot.
    grouped = frame.groupby(["drug_node", "gene_node"])["seed"]
    agg = grouped.agg(
        seeds_nominating="nunique",
        seed_list=lambda s: ",".join(
            str(x) for x in sorted(s.unique())
        ),
    )
    collapsed = (
        frame.drop_duplicates(
            subset=["drug_node", "gene_node"], keep="first"
        )
        .merge(agg, on=["drug_node", "gene_node"], how="left")
        .sort_values(
            ["climb", "seeds_nominating", "median_model_rank"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    collapsed["seeds_eligible"] = collapsed[
        "drug_node"
    ].map(lambda k: len(eligible_seeds[k]))
    collapsed["agreement"] = (
        collapsed["seeds_nominating"]
        / collapsed["seeds_eligible"]
    ).round(4)
    # Support is a property of the gene within a seed, so
    # filtering nominations before corroboration is computed
    # strips rows from the numerator while the denominator --
    # seeds in which the drug was held out -- stays fixed. A
    # pair whose gene is well supported under two seeds and
    # thinly supported under a third then reads as model
    # disagreement when nothing disagreed. Corroborate first,
    # then filter on the pair's best observed support.
    support = (
        frame.groupby(["drug_node", "gene_node"])[
            "training_drugs_for_gene"
        ]
        .max()
        .rename("gene_support_max")
    )
    collapsed = collapsed.merge(
        support, on=["drug_node", "gene_node"], how="left"
    )
    if args.min_gene_support > 0:
        before = len(collapsed)
        collapsed = collapsed[
            collapsed["gene_support_max"]
            >= args.min_gene_support
        ].reset_index(drop=True)
        print(
            f"min gene support {args.min_gene_support}: "
            f"{before} -> {len(collapsed)} pairs"
        )
        if collapsed.empty:
            raise SystemExit("support filter removed all pairs")

    collapsed.to_csv(
        out_dir / "all_pairs_by_climb.csv", index=False
    )
    print(
        f"distinct pairs      {len(collapsed)} "
        f"(from {len(frame)} seed-level nominations)"
    )

    corroborated = collapsed[
        (collapsed["seeds_eligible"] >= 2)
        & (collapsed["agreement"] >= 1.0)
    ].reset_index(drop=True)
    corroborated.to_csv(
        out_dir / "multi_seed_corroborated.csv", index=False
    )
    multi = int((collapsed["seeds_eligible"] >= 2).sum())
    print(f"drug eligible in >1 seed  {multi}")
    print(f"corroborated every time   {len(corroborated)}")

    if args.require_corroboration:
        if len(corroborated) < args.top:
            raise SystemExit(
                f"only {len(corroborated)} corroborated pairs; "
                f"--top {args.top} cannot be filled"
            )
        pool = corroborated
        print("pool: corroborated pairs only")
    else:
        pool = collapsed
        print("pool: all pairs")

    per_gene = Counter()
    per_drug = Counter()
    chosen = []
    for row in pool.itertuples(index=False):
        if per_gene[row.gene_symbol] >= args.per_gene:
            continue
        if per_drug[row.drug_name] >= args.per_drug:
            continue
        per_gene[row.gene_symbol] += 1
        per_drug[row.drug_name] += 1
        chosen.append(row._asdict())
        if len(chosen) == args.top:
            break

    shortlist = pd.DataFrame(chosen)
    shortlist.insert(0, "candidate", range(1, len(shortlist) + 1))
    shortlist.to_csv(out_dir / "shortlist.csv", index=False)

    print(f"\ncandidates scored   {len(frame)}")
    print(f"shortlisted         {len(shortlist)}")
    print(
        "\nmedian popularity rank of shortlisted genes: "
        f"{shortlist['popularity_rank'].median():.0f}"
    )
    print(
        "share in the training top 20: "
        f"{(shortlist['popularity_rank'] <= 20).mean():.0%}"
    )
    print(
        "distinct drugs      "
        f"{shortlist['drug_name'].nunique()}"
    )
    print("\n" + shortlist[[
        "candidate", "drug_name", "gene_symbol",
        "popularity_rank", "training_drugs_for_gene",
        "median_model_rank", "climb",
        "seeds_nominating", "seeds_eligible",
    ]].head(args.top).to_string(index=False))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()

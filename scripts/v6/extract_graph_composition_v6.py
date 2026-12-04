"""Node and edge composition, master graph against message passing.

Objective 1's figures need counts that no CSV currently holds.
Three outputs:

  o1_node_counts.csv     nodes by entity type
  o1_edge_counts.csv     edges by relation family and source
  o1_scope_comparison.csv  the same edge groups in the master
                           evidence graph and in each condition's
                           message-passing graph

The third is the one that matters. The master graph holds the
ClinPGx chemical-gene edges that the project is built on; v5's
masking removed them from the graph the models actually see, and
nothing in v5 reported that. Counting both scopes side by side
is what makes the disconnection a measurement rather than an
assertion.

Counts are read from the artefacts, never from the manifest, so
the figures and the manifest can be checked against each other.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

MASTER = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")
SEEDS = (17, 29, 43, 71, 101)
BIOLOGY = {"Gene", "Variant", "Haplotype", "Pathway", "Disease"}


def edge_group(type_a, type_b):
    """Group an edge by what it connects, not by its source."""
    pair = {type_a, type_b}
    if pair == {"Chemical"}:
        return "drug-drug"
    if "Chemical" in pair and pair & BIOLOGY:
        return "chemical-biology"
    if pair == {"Gene"}:
        return "gene-gene"
    if pair == {"Gene", "Pathway"}:
        return "gene-pathway"
    if pair <= BIOLOGY:
        return "other biological"
    return "other"


def master_counts(out_dir):
    nodes = pd.read_csv(
        MASTER / "nodes.csv", dtype=str, keep_default_na=False,
        usecols=["node_key", "node_type"],
    )
    by_type = (
        nodes.node_type.value_counts()
        .rename_axis("node_type").rename("nodes").reset_index()
        .sort_values("nodes", ascending=False)
    )
    by_type.to_csv(out_dir / "o1_node_counts.csv", index=False)

    edges = pd.read_csv(
        MASTER / "edges.csv", dtype=str, keep_default_na=False,
        usecols=["node_a", "node_b", "relation_family",
                 "source_database"],
    )
    by_source = (
        edges.groupby(["relation_family", "source_database"])
        .size().rename("edges").reset_index()
        .sort_values("edges", ascending=False)
    )
    by_source.to_csv(out_dir / "o1_edge_counts.csv", index=False)

    # Two counts per group, because they are not the same
    # quantity. The master graph stores source evidence records
    # and keeps both orientations for some families; the PyG
    # graph stores directed message edges. Plotting one against
    # the other on a single axis is the conflation that the
    # source-labelled edge figure exists to avoid, so both are
    # emitted and the figure must label which it shows.
    type_of = dict(zip(nodes.node_key, nodes.node_type))
    groups = Counter()
    unordered = {}
    for a, b in zip(edges.node_a, edges.node_b):
        group = edge_group(
            type_of.get(a, "unknown"), type_of.get(b, "unknown")
        )
        groups[group] += 1
        unordered.setdefault(group, set()).add(
            frozenset((a, b))
        )
    globals()["MASTER_UNORDERED"] = {
        group: len(pairs) for group, pairs in unordered.items()
    }

    manifest = json.loads(
        (MASTER / "graph_manifest.json").read_text()
    )
    print(f"master graph          {len(nodes)} nodes, "
          f"{len(edges)} edges")
    print(f"  manifest says       "
          f"{manifest['total_nodes']} nodes, "
          f"{manifest['source_specific_edges']} edges")
    if len(nodes) != manifest["total_nodes"]:
        print("  WARNING node count disagrees with the manifest")
    if len(edges) != manifest["source_specific_edges"]:
        print("  WARNING edge count disagrees with the manifest")
    print(f"  node types          "
          f"{dict(zip(by_type.node_type, by_type.nodes))}")
    return groups, len(nodes), len(edges)


def message_counts():
    """Edges in each condition's message-passing graph.

    Read from the PyG tensors the trainer actually loads, so the
    count is of edges the models saw rather than of edges the
    build intended to keep.
    """
    import torch

    rows = []
    for condition in ("strict", "connected"):
        for seed in SEEDS:
            path = (
                Path(f"artifacts/pyg/v6_{condition}")
                / f"seed_{seed}" / "heterodata.pt"
            )
            if not path.is_file():
                print(f"  MISSING {path}")
                continue
            data = torch.load(
                path, map_location="cpu", weights_only=False
            )
            unordered = {}
            for edge_type in data.edge_types:
                type_a, _, type_b = edge_type
                index = data[edge_type].edge_index
                count = int(index.shape[1])
                group = edge_group(type_a, type_b)
                rows.append({
                    "scope": condition,
                    "seed": seed,
                    "edge_group": group,
                    "edge_type": "__".join(edge_type),
                    "edges": count,
                })
                bucket = unordered.setdefault(group, set())
                for left, right in zip(
                    index[0].tolist(), index[1].tolist()
                ):
                    bucket.add(frozenset((
                        (type_a, left), (type_b, right)
                    )))
            for group, pairs in unordered.items():
                rows.append({
                    "scope": condition,
                    "seed": seed,
                    "edge_group": group,
                    "edge_type": "__UNORDERED__",
                    "edges": len(pairs),
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/v6/analysis")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("GRAPH COMPOSITION")
    print("=" * 62)

    groups, _, _ = master_counts(out_dir)
    message = message_counts()

    master_unordered = globals().get("MASTER_UNORDERED", {})
    rows = [
        {"scope": "master evidence graph",
         "edge_group": group,
         "edges": float(count),
         "pairs_unordered": float(
             master_unordered.get(group, count)
         ),
         "seeds": 0}
        for group, count in groups.items()
    ]
    if not message.empty:
        directed = message[
            message.edge_type.ne("__UNORDERED__")
        ]
        pairs = message[
            message.edge_type.eq("__UNORDERED__")
        ]
        # A group can hold several edge types, so the total
        # for a seed is their sum; only then is it averaged
        # across seeds. Taking the mean over edge types gave
        # fewer directed edges than unordered pairs, which is
        # impossible and is how this was caught.
        pooled = (
            directed.groupby(["scope", "seed", "edge_group"])
            .edges.sum().reset_index()
            .groupby(["scope", "edge_group"])
            .agg(edges=("edges", "mean"),
                 seeds=("seed", "nunique"))
            .reset_index()
            .merge(
                pairs.groupby(["scope", "edge_group"])
                .edges.mean().rename("pairs_unordered")
                .reset_index(),
                on=["scope", "edge_group"], how="left",
            )
        )
        rows.extend(pooled.to_dict("records"))
        message.to_csv(
            out_dir / "o1_message_edges_by_seed.csv", index=False
        )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(
        out_dir / "o1_scope_comparison.csv", index=False
    )

    for measure, label in (
        ("edges", "directed edges / source records"),
        ("pairs_unordered", "distinct unordered node pairs"),
    ):
        print(f"\n{label}")
        print(
            comparison.pivot_table(
                index="edge_group", columns="scope",
                values=measure, fill_value=0,
            ).round(0).to_string()
        )

    chemical_biology = comparison[
        comparison.edge_group.eq("chemical-biology")
    ].set_index("scope").edges
    master = float(chemical_biology.get(
        "master evidence graph", 0
    ))
    strict = float(chemical_biology.get("strict", 0))
    print(f"\nchemical-biology edges")
    print(f"  master              {master:,.0f}")
    print(f"  strict message pass {strict:,.0f}")
    if strict == 0 and master > 0:
        print("  the Chemical component is severed under strict: "
              "no drug can reach any biological node")
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()

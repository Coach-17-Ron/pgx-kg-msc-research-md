#!/usr/bin/env python3
"""
Build MSc Pharmacogenomics Research Figures (v6)

Project:
    Integrated ClinPGx-STRING-Reactome-SSI-DDI
    knowledge graph for drug-gene association ranking.

Pipeline:
    scripts/v6/precompute_figure_inputs_v6.py
    scripts/v6/make_figures_v6.py

Purpose:
    1. Run the precompute stage, then the renderer.
    2. Identify generated and updated figures.
    3. Verify provenance, captions and output completeness.
    4. Refuse to pass a run whose figures cite superseded or
       invalid inputs.

Why two stages:
    Rendering must not compute inference. The precompute stage
    writes every statistic to reports/v6/analysis/ as CSV; the
    renderer reads those. That keeps torch and scipy out of the
    figure path and makes each figure traceable to a committed
    intermediate.

Usage:
    python scripts/v6/build_pgx_figures_v6.py

    python scripts/v6/build_pgx_figures_v6.py --dry-run

    python scripts/v6/build_pgx_figures_v6.py --verify-only

    python scripts/v6/build_pgx_figures_v6.py \
        --variants thesis --skip-precompute
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


# ==========================================================
# 0. THE EXPECTED v6 FIGURE SET
# ==========================================================

# Built and verified. Each must exist in every requested
# variant, in all three formats, with a caption.

BUILT_FIGURES = [
    "o1_node_composition",
    "o1_source_vs_message_edges",
    "o1_conditions_schematic",
    "o2_ranking_metrics_panels",
    "o2_architecture_mrr",
    "o2_paired_forest",
    "o2_metric_family",
    "o3_ablation_vs_noise",
    "o3_variance_components",
    "x_label_sparsity",
    "o4_popularity_control",
    "o4_support_sensitivity",
    "o4_evidence_profile",
    "o4_retrieval_comparison",
]

# Agreed for the final set but not yet implemented. Reported
# as outstanding rather than as failures, so this script
# doubles as a progress check.

PLANNED_FIGURES = [
    "o3_ssi_ddi_placebo",
]

# The core set for the dissertation chapters. Everything else
# built is appendix material.

CORE_FIGURES = {
    "o1_node_composition",
    "o1_source_vs_message_edges",
    "o1_conditions_schematic",
    "o2_architecture_mrr",
    "o2_paired_forest",
    "o2_ranking_metrics_panels",
    "o3_ablation_vs_noise",
    "o3_ssi_ddi_placebo",
    "o4_popularity_control",
    "o4_evidence_profile",
    "o4_retrieval_comparison",
    "x_label_sparsity",
}

EXPECTED_TABLES = [
    "o1_source_manifest",
    "o2_configurations",
    "o2_paired_tests",
    "o3_restart_noise",
    "o4_ledger",
    "o4_support_sensitivity",
]

FORMATS = ("pdf", "svg", "png")

# Precompute outputs, with the inputs they derive from. Used
# for the staleness check.

PRECOMPUTE_OUTPUTS = {
    "reports/v6/analysis/paired_vs_baseline.csv": [
        "reports/v6/evaluation/per_drug_test_metrics.csv",
    ],
    "reports/v6/analysis/gene_support_distribution.csv": [
        "data/splits/v5_supervision_v1",
    ],
    "reports/v6/analysis/gene_prior_ranks.csv": [
        "data/splits/v5_supervision_v1",
    ],
}

# Paths no figure may cite. reports/v6/README.md records why
# each is superseded or invalid.

FORBIDDEN_SOURCES = {
    "retrieval_v1_INVALID":
        "the retrieval whose dead [MeSH Terms] clause recorded "
        "aceclofenac-PTGS2 as having no literature",
    "objective1_status.tsv":
        "a status file from an aborted run; it records step 03 "
        "FAILED against a step that now succeeds",
}

# Sources that are real but are a lower bound, so a figure may
# cite them only for an explicit earlier-versus-corrected
# comparison.

COMPARISON_ONLY_SOURCES = {
    "retrieval_v5pairs/": "o4_retrieval_comparison",
}


# ==========================================================
# 1. DISCOVER EXISTING FIGURES
# ==========================================================

def discover_figures(project: Path):
    """
    Find existing PNG, PDF and SVG figures under the project's
    reports directory.

    Returns:
        Dictionary mapping relative file paths to modification
        timestamps and file sizes.
    """

    roots = [
        project / "reports",
    ]

    output = {}

    for root in roots:

        if not root.exists():
            continue

        for path in root.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in {
                ".png",
                ".pdf",
                ".svg",
            }:
                continue

            try:
                stat = path.stat()

            except OSError:
                continue

            relative_path = (
                path.relative_to(project).as_posix()
            )

            output[relative_path] = (
                stat.st_mtime_ns,
                stat.st_size,
            )

    return output


# ==========================================================
# 2. STALENESS
# ==========================================================

def newest_mtime(path: Path):
    """Most recent mtime at or under a path, or None."""

    if not path.exists():
        return None

    if path.is_file():
        return path.stat().st_mtime_ns

    times = [
        child.stat().st_mtime_ns
        for child in path.rglob("*")
        if child.is_file()
    ]

    return max(times) if times else None


def precompute_is_stale(project: Path):
    """
    Report which precompute outputs are missing or older than
    an input they derive from.

    A figure built from a stale intermediate is the quiet
    failure this whole pipeline exists to avoid, so this is
    checked rather than assumed.
    """

    stale = []

    for output, inputs in PRECOMPUTE_OUTPUTS.items():

        target = project / output

        if not target.is_file():
            stale.append((output, "missing"))
            continue

        produced = target.stat().st_mtime_ns

        for source in inputs:

            source_time = newest_mtime(project / source)

            if source_time is None:
                continue

            if source_time > produced:
                stale.append((output, f"older than {source}"))
                break

    return stale


# ==========================================================
# 3. VERIFICATION
# ==========================================================

def verify_outputs(project: Path, variants):
    """
    Check that every built figure exists in every requested
    variant and format, that captions cover them, and that no
    figure cites a forbidden source.

    Returns a list of problem strings; empty means pass.
    """

    problems = []
    figures_root = project / "reports" / "v6" / "figures"

    for variant in variants:

        for name in BUILT_FIGURES:

            for suffix in FORMATS:

                path = (
                    figures_root / variant / f"{name}.{suffix}"
                )

                if not path.is_file():
                    problems.append(
                        f"missing {variant}/{name}.{suffix}"
                    )

                elif path.stat().st_size == 0:
                    problems.append(
                        f"empty {variant}/{name}.{suffix}"
                    )

    tables_dir = figures_root / "tables"

    for name in EXPECTED_TABLES:

        for suffix in ("csv", "tex"):

            path = tables_dir / f"{name}.{suffix}"

            if not path.is_file():
                problems.append(f"missing tables/{name}.{suffix}")

    captions = figures_root / "captions.md"

    if not captions.is_file():
        problems.append("missing captions.md")

    else:
        text = captions.read_text()

        for name in BUILT_FIGURES + EXPECTED_TABLES:

            if f"**{name}.**" not in text:
                problems.append(f"no caption for {name}")

    provenance = figures_root / "provenance.csv"

    if not provenance.is_file():
        problems.append("missing provenance.csv")

    else:
        rows = provenance.read_text().splitlines()

        for marker, reason in FORBIDDEN_SOURCES.items():

            citing = [
                line for line in rows if marker in line
            ]

            for line in citing:
                problems.append(
                    f"cites a forbidden source ({reason}): "
                    f"{line}"
                )

        for marker, allowed in COMPARISON_ONLY_SOURCES.items():

            for line in rows:

                if marker not in line:
                    continue

                if allowed in line:
                    continue

                # retrieval_v5pairs_v2 contains the substring
                # retrieval_v5pairs; only flag the bare path.
                if f"{marker.rstrip('/')}_v2" in line:
                    continue

                problems.append(
                    f"cites a comparison-only source outside "
                    f"{allowed}: {line}"
                )

    return problems


# ==========================================================
# 4. MAIN FIGURE-BUILDING WORKFLOW
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Build, inventory and verify the v6 MSc "
            "pharmacogenomics figure set."
        )
    )

    parser.add_argument(
        "--project",
        type=Path,
        default=Path.home() / "PGX_KG_V6",
        help="Project root directory on ilifu",
    )

    parser.add_argument(
        "--variants",
        nargs="*",
        default=["slides", "thesis"],
        choices=["slides", "thesis"],
        help="Output variants to build and verify",
    )

    parser.add_argument(
        "--skip-precompute",
        action="store_true",
        help=(
            "Render from the existing intermediates. Refused "
            "if any intermediate is missing or stale."
        ),
    )

    parser.add_argument(
        "--force-precompute",
        action="store_true",
        help="Re-run precompute even when nothing is stale",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the commands without executing them",
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help=(
            "Inventory and verify existing outputs without "
            "executing either stage"
        ),
    )

    args = parser.parse_args()

    # ------------------------------------------------------
    # Project paths
    # ------------------------------------------------------

    project = args.project.expanduser().resolve()

    if not project.is_dir():
        parser.error(
            f"Project directory not found: {project}"
        )

    precompute = (
        project / "scripts" / "v6"
        / "precompute_figure_inputs_v6.py"
    )

    renderer = (
        project / "scripts" / "v6" / "make_figures_v6.py"
    )

    figures_root = project / "reports" / "v6" / "figures"

    print("=" * 70)
    print("MSC PHARMACOGENOMICS FIGURE BUILDER (v6)")
    print("=" * 70)

    print(f"\nProject:    {project}")

    print(f"Precompute: {precompute}")

    print(f"Renderer:   {renderer}")

    print(f"Variants:   {', '.join(args.variants)}")

    print(
        f"\nCaptions:   {figures_root / 'captions.md'} "
        f"({'present' if (figures_root / 'captions.md').exists() else 'missing'})"
    )

    print(
        f"Provenance: {figures_root / 'provenance.csv'} "
        f"({'present' if (figures_root / 'provenance.csv').exists() else 'missing'})"
    )

    # ------------------------------------------------------
    # Check the stages exist
    # ------------------------------------------------------

    if not args.verify_only:

        for stage in (precompute, renderer):

            if not stage.is_file():
                parser.error(f"Stage not found: {stage}")

    # ------------------------------------------------------
    # Staleness
    # ------------------------------------------------------

    stale = precompute_is_stale(project)

    print("\n" + "=" * 70)
    print("INTERMEDIATES")
    print("=" * 70)

    if stale:

        print(f"\n{len(stale)} stale or missing:")

        for output, reason in stale:
            print(f"  {reason:<28} {output}")

    else:
        print("\nAll precompute outputs present and current.")

    if args.skip_precompute and stale and not args.verify_only:

        print(
            "\nERROR: --skip-precompute with stale "
            "intermediates.",
            file=sys.stderr,
        )

        print(
            "Figures built on a stale intermediate are the "
            "quiet failure this pipeline exists to prevent. "
            "Re-run without --skip-precompute.",
            file=sys.stderr,
        )

        return 2

    # ------------------------------------------------------
    # Record figures before execution
    # ------------------------------------------------------

    before = discover_figures(project)

    print(
        f"\nExisting figure files before execution: "
        f"{len(before)}"
    )

    # ------------------------------------------------------
    # Execute the stages
    # ------------------------------------------------------

    if not args.verify_only:

        environment = os.environ.copy()

        # Noninteractive Matplotlib backend, appropriate for
        # ilifu batch and login nodes.

        environment["MPLBACKEND"] = "Agg"

        environment["PYTHONPATH"] = (
            str(project)
            + os.pathsep
            + environment.get("PYTHONPATH", "")
        )

        commands = []

        run_precompute = (
            args.force_precompute
            or (bool(stale) and not args.skip_precompute)
        )

        if run_precompute:
            commands.append([sys.executable, str(precompute)])

        commands.append(
            [sys.executable, str(renderer),
             "--variants", *args.variants]
        )

        print("\nCommands:")

        for command in commands:
            print("  " + " ".join(command))

        if not run_precompute:
            print(
                "\n  (precompute skipped: nothing stale)"
            )

        if args.dry_run:

            print("\nDRY RUN: No figures generated.")

            return 0

        for command in commands:

            print(f"\nRunning {Path(command[1]).name} ...\n")

            result = subprocess.run(
                command,
                cwd=project,
                env=environment,
                check=False,
            )

            if result.returncode != 0:

                print(
                    f"\nERROR: {Path(command[1]).name} failed.",
                    file=sys.stderr,
                )

                print(
                    f"Exit code: {result.returncode}",
                    file=sys.stderr,
                )

                print(
                    "Inspect the stage error output. No "
                    "fallback numerical results have been "
                    "generated and no figure has been "
                    "substituted.",
                    file=sys.stderr,
                )

                return result.returncode

        print("\nBoth stages completed.")

    # ------------------------------------------------------
    # Inventory figures after execution
    # ------------------------------------------------------

    after = discover_figures(project)

    changed = sorted(
        path
        for path, metadata in after.items()
        if before.get(path) != metadata
    )

    print("\n" + "=" * 70)
    print("FIGURE INVENTORY")
    print("=" * 70)

    print(f"\nTotal figure files: {len(after)}")

    if args.verify_only:

        for path in sorted(after):
            print(f"EXISTS: {path}")

    elif not args.dry_run:

        print(f"Created or updated: {len(changed)}")

        for path in changed:
            print(f"UPDATED: {path}")

    # ------------------------------------------------------
    # Verification
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("VERIFICATION")
    print("=" * 70)

    problems = verify_outputs(project, args.variants)

    if problems:

        print(f"\n{len(problems)} problem(s):\n")

        for problem in problems:
            print(f"  FAIL  {problem}")

    else:
        print(
            f"\nPASS: {len(BUILT_FIGURES)} figures x "
            f"{len(args.variants)} variant(s) x "
            f"{len(FORMATS)} formats, "
            f"{len(EXPECTED_TABLES)} tables, captions complete, "
            "no forbidden sources cited."
        )

    # ------------------------------------------------------
    # Outstanding work
    # ------------------------------------------------------

    missing_core = sorted(
        CORE_FIGURES - set(BUILT_FIGURES)
    )

    print("\n" + "=" * 70)
    print("OUTSTANDING")
    print("=" * 70)

    print(
        f"\nCore dissertation figures: "
        f"{len(CORE_FIGURES) - len(missing_core)} of "
        f"{len(CORE_FIGURES)} built"
    )

    for name in missing_core:
        print(f"  TODO  {name}")

    if missing_core:
        print(
            "\no3_ssi_ddi_placebo needs the molecular-encoding "
            "SSI-DDI ablation arm. Only that encoding isolates "
            "the structural claim: under the graph encoding, "
            "drug-drug edges reshape the drug's own embedding, "
            "so removing them changes the ranking without any "
            "drug reaching a gene."
        )

    appendix = sorted(set(BUILT_FIGURES) - CORE_FIGURES)

    if appendix:
        print(f"\nBuilt, appendix material: "
              f"{', '.join(appendix)}")

    # ------------------------------------------------------
    # Scope note
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("SCOPE OF THESE CHECKS")
    print("=" * 70)

    print(
        "\nThis script verifies that outputs exist, that "
        "captions cover them, that intermediates are current, "
        "and that no figure cites a source recorded as "
        "superseded or invalid in reports/v6/README.md."
    )

    print(
        "\nIt does not re-derive experimental metrics, re-test "
        "statistical significance, or check that a figure's "
        "chart type suits its claim. Those remain matters for "
        "reading the rendered output."
    )

    return 1 if problems else 0


# ==========================================================
# 5. ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    sys.exit(main())

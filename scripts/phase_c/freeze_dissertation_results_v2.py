from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import shutil
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("artifacts/phase_c")
SRC = ROOT / "dissertation_publication_final_v1"
OUT = ROOT / "dissertation_results_FROZEN_v2"

assert SRC.is_dir(), f"Missing previous package: {SRC}"
assert not OUT.exists(), f"Already exists: {OUT}"

MAIN = OUT / "01_Main_Figures"
APP = OUT / "02_Appendix_Figures"
MTAB = OUT / "03_Main_Tables"
STAB = OUT / "04_Supplementary_Tables"

for p in (MAIN, APP, MTAB, STAB):
    p.mkdir(parents=True)

SEEDS = [17, 29, 43, 71, 101]

COLORS = {
    "ClinPGx": "#1F7A70",
    "STRING": "#397EA3",
    "Reactome": "#8B6BA8",
    "SSI-DDI": "#A8432B",
}

def read(path):
    assert path.is_file(), f"Missing file: {path}"
    return pd.read_csv(path)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def save_figure(fig, stem):
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            MAIN / f"{stem}.{ext}",
            dpi=400 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=.25
        )
    plt.close(fig)
    print("FIGURE:", stem)

# ------------------------------------------------------
# 1. Copy previously approved figures without altering
# ------------------------------------------------------

for source, target in [
    (SRC / "main_figures", MAIN),
    (SRC / "appendix_figures", APP),
]:
    assert source.is_dir()
    for p in sorted(source.iterdir()):
        if p.suffix.lower() in (".png", ".pdf", ".svg"):
            shutil.copy2(p, target / p.name)

assert len(list(MAIN.glob("*.png"))) == 10
assert len(list(APP.glob("*.png"))) == 2

# ------------------------------------------------------
# 2. Relation-source audit across five views
# ------------------------------------------------------

relations = read(
    SRC / "tables/O1_O1_Complete_Relation_Inventory.csv"
)

required = {
    "Seed", "Source entity", "Relation",
    "Target entity", "Directed edges"
}
assert required <= set(relations.columns)
assert len(relations) == 110
assert set(relations.Seed) == set(SEEDS)

def source_label(relation):
    relation = str(relation)

    # Direction changes do not change source attribution.
    while relation.startswith("reverse_"):
        relation = relation[len("reverse_"):]

    if relation.startswith("ClinPGx_"):
        return "ClinPGx"
    if relation == "STRING_functional":
        return "STRING"
    if relation == "Reactome_membership":
        return "Reactome"
    if relation == "SSI_DDI":
        return "SSI-DDI"

    return "Unclassified"

relations["Source label"] = (
    relations["Relation"].map(source_label)
)

unknown = relations[
    relations["Source label"] == "Unclassified"
]

if not unknown.empty:
    print("UNCLASSIFIED RELATIONS:")
    print(unknown["Relation"].unique())
    raise ValueError(
        "Unclassified relation names require manual verification"
    )

assert (relations["Directed edges"] >= 0).all()

# Verify relation totals against the original graph audit.
graph_stats = read(
    SRC / "tables/O1_O1_Graph_Statistics_Verified.csv"
)

observed = (
    relations.groupby("Seed")["Directed edges"]
    .sum().reindex(SEEDS)
)

expected = (
    graph_stats.set_index("Seed")
    .reindex(SEEDS)["Directed edges"]
)

assert np.array_equal(
    observed.to_numpy(), expected.to_numpy()
), "Source totals do not reconcile with graph statistics"

# Record individual relation counts.
relations.to_csv(
    STAB / "O1_Relation_Source_Inventory.csv",
    index=False
)

summary = (
    relations.groupby(["Seed", "Source label"])
    ["Directed edges"].sum().reset_index()
)

summary["Percentage"] = (
    summary["Directed edges"]
    / summary.groupby("Seed")["Directed edges"]
      .transform("sum") * 100
)

summary.to_csv(
    MTAB / "Table_4_1_Source_Composition.csv",
    index=False
)

# A source composition panel with all five partitions.
wide = summary.pivot(
    index="Seed",
    columns="Source label",
    values="Directed edges"
).reindex(SEEDS)

order = ["ClinPGx", "STRING", "Reactome", "SSI-DDI"]
assert set(wide.columns) == set(order)
wide = wide[order]
assert wide.notna().all().all()

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

fig, axes = plt.subplots(
    1, 2, figsize=(14, 5.5),
    layout="constrained"
)

x = np.arange(len(SEEDS))
bottom = np.zeros(len(SEEDS))

for name in order:
    values = wide[name].to_numpy(dtype=float)
    axes[0].bar(
        x, values, bottom=bottom,
        color=COLORS[name],
        width=.66,
        label=name
    )
    bottom += values

axes[0].set_xticks(x, [str(s) for s in SEEDS])
axes[0].set_xlabel("Drug-disjoint split seed")
axes[0].set_ylabel("Directed edges")
axes[0].set_title("Source-labelled graph composition")
axes[0].set_ylim(0, bottom.max() * 1.12)
axes[0].grid(axis="y", alpha=.2)
axes[0].set_axisbelow(True)

# Stacked proportions, making relative contributions clear.
bottom_pct = np.zeros(len(SEEDS))
pct = wide.div(wide.sum(axis=1), axis=0) * 100

for name in order:
    values = pct[name].to_numpy(dtype=float)
    bars = axes[1].bar(
        x, values, bottom=bottom_pct,
        color=COLORS[name],
        width=.66
    )
    for i, value in enumerate(values):
        if value >= 8:
            axes[1].text(
                i,
                bottom_pct[i] + value/2,
                f"{value:.1f}%",
                ha="center", va="center",
                fontsize=9,
                color="white" if name in
                    ("ClinPGx", "STRING") else "#202A30",
                fontweight="bold"
            )
    bottom_pct += values

axes[1].set_xticks(x, [str(s) for s in SEEDS])
axes[1].set_ylim(0, 100)
axes[1].set_xlabel("Drug-disjoint split seed")
axes[1].set_ylabel("Percentage of directed edges")
axes[1].set_title("Relative source-labelled composition")
axes[1].grid(axis="y", alpha=.2)
axes[1].set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="outside lower center",
    ncol=4,
    frameon=False
)

save_figure(fig, "Supplement_Figure_Source_Composition")

# ------------------------------------------------------
# 3. Literature-checked Objective 4 evidence table
# ------------------------------------------------------

overlap = read(
    ROOT / "objective4_publication_overlap_v1.csv"
)

assert len(overlap) == 3

literature = {
    ("Ketanserin", "ABCB1"): {
        "pmid": 24084745,
        "title": (
            "P-glycoprotein ABCB1: a major player "
            "in drug handling by mammals"
        ),
        "phenotype": "Drug disposition and tissue exposure",
        "evidence": "Indirect transporter biology",
        "interpretation": (
            "Establishes ABCB1 drug-transport functions; "
            "does not establish a ketanserin-specific "
            "genotype association"
        ),
        "drug_specific": "No",
    },
    ("Quinapril", "ACE"): {
        "pmid": 15526248,
        "title": (
            "Vascular effects of quinapril completely "
            "depend on ACE insertion/deletion polymorphism"
        ),
        "phenotype": (
            "ACE genotype and vascular response "
            "to quinapril"
        ),
        "evidence": "Direct pharmacogenetic investigation",
        "interpretation": (
            "Clinical study reporting genotype-dependent "
            "vascular responses; not a demonstrated "
            "clinical prescribing recommendation"
        ),
        "drug_specific": "Yes, investigated",
    },
    ("Iloperidone", "EPM2A"): {
        "pmid": 27092952,
        "title": (
            "PDE7B, NMBR and EPM2A Variants and "
            "Schizophrenia: A Case-Control and "
            "Pharmacogenetics Study"
        ),
        "phenotype": (
            "Schizophrenia susceptibility and "
            "antipsychotic treatment response"
        ),
        "evidence": (
            "Indirect antipsychotic pharmacogenetic context"
        ),
        "interpretation": (
            "Preliminary gene-level associations; "
            "does not demonstrate an "
            "iloperidone-specific effect"
        ),
        "drug_specific": "No",
    },
}

rows = []

for _, r in overlap.iterrows():
    key = (str(r["drug"]), str(r["gene"]))
    assert key in literature

    ref = literature[key]
    assert int(r["literature_pmid"]) == ref["pmid"]

    incident = int(r["incident_clinpgx_edges"])
    matching = int(r["edges_containing_pmid"])
    flagged = str(
        r["publication_overlap_detected"]
    ).lower() == "true"

    assert 0 <= matching <= incident
    assert flagged == (matching > 0)

    rows.append({
        "Drug": key[0],
        "Gene": key[1],
        "Phenotype context": ref["phenotype"],
        "Evidence classification": ref["evidence"],
        "Drug-specific evidence": ref["drug_specific"],
        "Published interpretation": ref["interpretation"],
        "PMID": ref["pmid"],
        "Publication title": ref["title"],
        "Incident ClinPGx edges": incident,
        "Edges containing PMID": matching,
        "Selected PMID overlaps graph": flagged,
        "Independence caveat": (
            "Publication already occurs in audited graph"
            if flagged else
            "No matching PMID in audited incident edges; "
            "independence not established by this test alone"
        ),
        "PubMed URL": (
            f"https://pubmed.ncbi.nlm.nih.gov/{ref['pmid']}/"
        ),
    })

evidence = pd.DataFrame(rows)

evidence.to_csv(
    MTAB / "Table_4_5_Biological_Evidence_Assessment.csv",
    index=False
)

# ------------------------------------------------------
# 4. Main tables, with consistent numbering
# ------------------------------------------------------

table_map = {
    "Table_4_2_Heldout_Model_Performance.csv":
        SRC / "tables/Table_O2_Numeric_Performance_Mean_SD.csv",

    "Table_4_3_Graph_Contribution.csv":
        ROOT / "objective3_final_evidence_v1/tables/"
        "Graph_Effect_Mean_SD.csv",

    "Table_4_4_RGCN_Source_Ablations.csv":
        ROOT / "publication_panels_v3/tables/"
        "O3_Source_Ablations_Verified.csv",
}

for filename, source in table_map.items():
    assert source.is_file(), source
    shutil.copy2(source, MTAB / filename)

# Keep every previously consolidated supporting table.
original_tables = SRC / "tables"
assert original_tables.is_dir()

for source in sorted(original_tables.glob("*.csv")):
    shutil.copy2(source, STAB / source.name)

# ------------------------------------------------------
# 5. Provenance notes and final figure inventory
# ------------------------------------------------------

notes = """# FROZEN DISSERTATION RESULTS - SCIENTIFIC NOTES

Research objectives

1. Knowledge graph construction and characterisation
2. Drug-gene association prediction
3. Model interpretability and controlled ablations
4. Phenotype contextualisation and biological evidence

Primary model comparisons
Five drug-disjoint seeds: 17, 29, 43, 71, 101.
Error bars represent standard deviations across seeds.

Exploratory analyses
Molecular masking and selected drug-gene case
studies are seed-17 post-training perturbations.

Graph-source composition
Source labels are derived from explicit typed relation
identifiers in the saved graph inventory.
Counts include directed reverse relations.
These are graph message-passing edge counts, not
necessarily unique biological assertions.
Source labels are not a complete independent audit
of the original database records.

Biological evidence
PMID 24084745: general ABCB1 transporter biology,
not ketanserin-specific evidence.

PMID 15526248: quinapril-ACE genotype-dependent
vascular response, direct published investigation.

PMID 27092952: preliminary EPM2A schizophrenia/
antipsychotic pharmacogenetic context; not an
iloperidone-specific effect.

The absence of PMID overlap in audited graph
edges does not prove evidence independence.

Figure use
All original main figures retained.
Source-composition panel provided as a supplementary
figure to avoid expanding the main Results chapter.
The relation heatmap should be placed in landscape.

Clinical interpretation
Predicted rankings are not clinical recommendations.
Post-training masking is not a causal explanation.
"""

(OUT / "SCIENTIFIC_NOTES.md").write_text(notes)

caption_source = SRC / "CAPTION_GUIDE.md"
if caption_source.exists():
    shutil.copy2(
        caption_source, OUT / "CAPTION_GUIDE.md"
    )

# Verify complete file inventory before writing checksums.
files = sorted(
    p for p in OUT.rglob("*")
    if p.is_file() and p.name != "SHA256SUMS.txt"
)

with (OUT / "SHA256SUMS.txt").open("w") as f:
    for path in files:
        relative = path.relative_to(OUT)
        f.write(f"{sha256(path)}  {relative}\n")

zip_path = (
    Path.home() /
    "MSc_Dissertation_Results_FROZEN_v2.zip"
)

if zip_path.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {zip_path}"
    )

with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            archive.write(
                path,
                arcname=OUT.name + "/" +
                str(path.relative_to(OUT))
            )

print("\n" + "="*60)
print("FINAL SCIENTIFIC CONSOLIDATION COMPLETE")
print("="*60)

print("Main figures:", len(list(MAIN.glob("*.png"))))
print("Appendix figures:", len(list(APP.glob("*.png"))))
print("Main tables:", len(list(MTAB.glob("*.csv"))))
print("Supplementary tables:", len(list(STAB.glob("*.csv"))))

print("\nRELATION SOURCE TOTALS")
print(wide.to_string())

print("\nBIOLOGICAL EVIDENCE")
print(evidence[
    ["Drug", "Gene", "PMID",
     "Evidence classification",
     "Selected PMID overlaps graph"]
].to_string(index=False))

print("\nOUTPUT:", OUT)
print("ZIP:", zip_path)
print("STATUS: FROZEN")

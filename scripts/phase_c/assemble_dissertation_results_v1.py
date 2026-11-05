from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import csv
import json

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "dissertation_results_consolidated_v1"
MAIN = OUT / "main_figures"
APP = OUT / "appendix_figures"
TABLES = OUT / "supporting_tables"

for folder in (MAIN, APP, TABLES):
    folder.mkdir(parents=True, exist_ok=True)

# Source folder, original filename, dissertation number.
main_figures = [
    (
        "objective1_4_evidence_v1/figures",
        "O1_Graph_Composition_Panels",
        "Figure_4_01_KG_Composition",
    ),
    (
        "objective1_4_evidence_v1/figures",
        "O1_Relation_Composition_Five_Views",
        "Figure_4_02_Relation_Composition",
    ),
    (
        "publication_figures_corrected_v4",
        "Figure_3_Validation_vs_Test_MRR_fixed_labels",
        "Figure_4_03_Validation_Test_MRR",
    ),
    (
        "publication_panels_v3/figures",
        "O2_Five_Metrics_and_Seed_Variation",
        "Figure_4_04_Model_Performance",
    ),
    (
        "objective3_final_evidence_v1/figures",
        "O3_Graph_vs_No_Graph_Five_Seeds",
        "Figure_4_05_Graph_Contribution",
    ),
    (
        "publication_panels_v3/figures",
        "O3_RGCN_Source_Ablations",
        "Figure_4_06_Source_Ablations",
    ),
    (
        "objective3_final_evidence_v1/figures",
        "O3_RGCN_Associated_Only_Five_Seeds",
        "Figure_4_07_Evidence_Filtering",
    ),
    (
        "objective3_final_evidence_v1/figures",
        "O3_RGCN_Molecular_Reliance_Seed17",
        "Figure_4_08_Molecular_Reliance",
    ),
    (
        "objective1_4_evidence_v1/figures",
        "O4_Gene_Centred_Evidence_Context",
        "Figure_4_09_Gene_Context",
    ),
    (
        "publication_panels_v3/figures",
        "O4_Publication_Overlap_Audit",
        "Figure_4_10_Publication_Overlap",
    ),
]

appendix_figures = [
    (
        "publication_panels_v3/figures",
        "O3_Molecular_Case_Studies_Seed17",
        "Appendix_Molecular_Case_Studies",
    ),
]

inventory = []
missing = []

def collect(items, destination, category):
    for folder, original, renamed in items:
        src_base = ROOT / folder / original

        for extension in ("png", "pdf", "svg"):
            source = src_base.with_suffix("." + extension)

            if not source.is_file():
                missing.append(str(source))
                continue

            target = destination / f"{renamed}.{extension}"
            shutil.copy2(source, target)

            inventory.append({
                "Category": category,
                "Output file": target.name,
                "Source file": str(source),
                "Scope": (
                    "Single-seed analysis"
                    if "Molecular" in renamed
                    else "See source figure and table"
                ),
            })

collect(main_figures, MAIN, "Main figure")
collect(appendix_figures, APP, "Appendix figure")

# Include all supporting CSV/LaTeX tables from the
# existing objective-specific analysis folders.
table_sources = {
    "O1": ROOT / "objective1_4_evidence_v1/tables",
    "O2": ROOT / "panel_figures_v1/tables",
    "O3": ROOT / "objective3_final_evidence_v1/tables",
    "O4": ROOT / "dissertation_outputs_final_v1/tables",
}

for prefix, folder in table_sources.items():
    if not folder.is_dir():
        missing.append(str(folder))
        continue

    for source in sorted(folder.iterdir()):
        if source.is_file() and source.suffix.lower() in {".csv", ".tex"}:
            target = TABLES / f"{prefix}_{source.name}"
            shutil.copy2(source, target)

            inventory.append({
                "Category": "Supporting table",
                "Output file": target.name,
                "Source file": str(source),
                "Scope": "Refer to original source records",
            })

manifest = OUT / "file_manifest.csv"

with manifest.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Category", "Output file",
            "Source file", "Scope"
        ],
    )
    writer.writeheader()
    writer.writerows(inventory)

(OUT / "audit_notes.json").write_text(
    json.dumps({
        "Five seeds": [17, 29, 43, 71, 101],
        "Primary evaluation": "Drug-disjoint",
        "Single-seed analyses": [
            "RGCN molecular reliance",
            "Selected drug-gene case studies",
        ],
        "Cautions": [
            "Five-seed standard deviations are not confidence intervals",
            "Publication overlap is not independent validation",
            "Post-training molecular perturbations are not causal explanations",
            "Graph relation source attribution requires provenance verification",
        ],
        "Missing source files": missing,
    }, indent=2)
)

if missing:
    print("\nFILES REQUIRING ATTENTION:")
    for path in missing:
        print("MISSING:", path)

zip_path = Path.home() / "MSc_Dissertation_Results_Consolidated_v1.zip"

with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            archive.write(
                path,
                arcname=OUT.name + "/" + str(path.relative_to(OUT))
            )

print("\n=== CONSOLIDATION COMPLETE ===")
print("Main PNG figures:", len(list(MAIN.glob("*.png"))))
print("Appendix PNG figures:", len(list(APP.glob("*.png"))))
print("Supporting tables:", len(list(TABLES.iterdir())))
print("Missing files:", len(missing))
print("ZIP:", zip_path)

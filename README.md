# Integrated Pharmacogenomic Knowledge Graphs and Graph Neural Networks

## MSc Computational Health Informatics Research

This repository documents the development and evaluation of an
integrated pharmacogenomic knowledge graph and machine learning
framework for drug–gene association prediction.

It covers the complete research workflow from source-data
collection to model development, evaluation, ablation experiments
and biological interpretation.

## Research Objectives

### Objective 1: Knowledge Graph Construction

Construct and characterise a pharmacogenomic knowledge graph
integrating ClinPGx, STRING, Reactome and SSI-DDI information.

Includes:
- Source processing and harmonisation
- Drug and gene entity mapping
- Relationship integration and provenance
- Knowledge graph statistics and integrity audits
- Graph preparation for machine learning

### Objective 2: Model Development and Evaluation

Develop and evaluate molecular and graph-based models for
drug–gene association prediction.

Model families investigated:
- Molecular multilayer perceptron (MLP)
- Graph convolutional network (GCN)
- GraphSAGE
- Relational graph convolutional network (RGCN)
- Relational graph attention network (RGAT)
- Heterogeneous graph transformer (HGT)

Evaluation includes MRR, Hits@K and related ranking metrics
under drug-disjoint evaluation splits.

### Objective 3: Graph Contribution and Ablation Studies

Investigate the contribution of molecular information and
knowledge graph relationships to prediction performance.

Includes:
- Molecular-only comparisons
- Graph-based model evaluation
- Source removal experiments
- Randomised graph controls
- Molecular reliance analyses
- Leakage and graph integrity audits

In the five-seed SSI-DDI source ablation, the mean change in
RGCN validation MRR after source removal was approximately
-0.000367, with sample standard deviation 0.004957.

This does not establish a consistent benefit or detriment
from SSI-DDI under the evaluated conditions.

### Objective 4: Drug–Gene Candidate Prioritisation

Investigate model-prioritised drug–gene associations through
literature retrieval, evidence assessment and provenance analysis.

The diversity-constrained shortlist contains 30 associations.

The current evidence matrix contains:
- 11 preliminary evidence classifications
- 19 associations pending classification
- No verified novel pharmacogenetic associations

Literature support must be distinguished from confirmation
of a genotype-dependent clinical association.

## Repository Contents

- `scripts/`: Research and experimental code
- `data/splits/`: Available evaluation split files
- `data/manifests/`: Source and environment manifests
- `artifacts/phase_c/`: Experimental tables, figures and evidence
- `reports/`: Research and audit reports

## Reproducibility

The project was developed using Python, PyTorch, PyTorch
Geometric and Slurm-managed HPC resources.

Training configurations, environment requirements, source-data
permissions and reproduction commands are being consolidated.

Large model checkpoints and some source-derived graph exports
are not included in the initial public release.

## Scientific Limitations

- Drug-disjoint evaluation does not imply scaffold-disjoint evaluation.
- No direct target Chemical–Gene message-passing edges were found
  in the audited graph objects.
- Indirect information leakage cannot be ruled out completely.
- Candidate gene universe selection and annotation coverage
  may affect generalisation.
- The Objective 4 literature assessment remains incomplete.
- Predicted associations are not established clinical recommendations.

## Research Status

Research documentation updated November 2026.

This repository contains research outputs for academic review,
not validated clinical decision-support software.

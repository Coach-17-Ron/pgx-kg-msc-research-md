# FROZEN DISSERTATION RESULTS - SCIENTIFIC NOTES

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

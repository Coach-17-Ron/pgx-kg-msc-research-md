# Figure and table captions

**o1_conditions_schematic.** Schematic of the two split-graph conditions; node positions carry no data. Under strict, the condition that reproduces the earlier implementation, every edge between a chemical and a biological entity is removed, so the Chemical component is disconnected and no drug can reach a gene through message passing. Under connected, training drugs retain their edges to biology while held-out drugs keep only drug-drug edges, which preserves the cold-drug evaluation without severing the graph. Edge counts are read from the built graphs.

**o1_node_composition.** Entity types in the master evidence graph, 12,427 nodes in total. Not every node participates in the ranking task: of the gene nodes, only the candidate set of 1,717 is ever ranked, and only 1,328 chemicals carry a curated drug-gene label. The graph is larger than the supervised problem defined on it.

**o1_source_manifest.** Raw source inventory with checksums, recorded before the build. The ClinPGx snapshot is 4 August 2026.

**o1_source_vs_message_edges.** Edges by what they connect, counted as distinct unordered node pairs so the scopes are comparable. Every biological group is retained in full under both conditions. The masking touches only the drug's connection to biology, which the strict condition removes entirely, and the drug-drug edges of held-out drugs. A model trained under the strict condition therefore has no path from any drug to any gene, however many edges the master graph contains.

**o2_architecture_mrr.** Held-out per-drug test MRR by architecture, graph condition and drug encoding. Error bars are SD across five seeds. The dashed line is the gene-popularity prior, a reference baseline rather than a model.

**o2_configurations.** Held-out test metrics for every configuration. SD is across five seeds.

**o2_metric_family.** Per-drug against per-pair MRR for every configuration. Filled markers are the strict condition, open markers connected; circles are the molecular encoding, squares graph. The dotted line is parity. Reporting one family without naming it changes the apparent result by a factor of three.

**o2_paired_forest.** Mean per-drug difference in held-out MRR from the molecular MLP, with 95% intervals. Each of the 381 drugs held out under at least one split contributes one observation, averaged over the splits it appears in, so a drug held out twice is not counted twice. Holm correction is applied across all twenty comparisons as a single family, since the question is whether any architecture beats the baseline. No comparison is significant; the smallest adjusted p is 0.135. Every interval includes zero or sits within the restart-noise scale.

**o2_paired_tests.** Paired per-drug comparison against the molecular baseline, Holm-corrected within each condition and encoding family.

**o2_ranking_metrics_panels.** Four ranking metrics by architecture and graph condition, molecular drug encoding, with SD across five seeds. The graph encoding is reported separately rather than crowded into these panels. The ordering of architectures is broadly stable across metrics, and no architecture leads on all four.

**o3_ablation_vs_noise.** Effect of removing each edge source, with 95% intervals, against the shaded pooled restart-SD band. No ablation effect exceeds the variation produced by re-running the same configuration with a different initialisation, so none of these differences supports a claim about that source's contribution.

**o3_restart_noise.** Pooled restart standard deviation by metric, estimated across configuration cells.

**o3_variance_components.** Standard deviation in validation MRR attributable to split difficulty and to initialisation, beside the graph effect, by condition. Initialisation noise is comparable to or larger than the graph effect.

**o4_evidence_profile.** Shortlisted pairs by relationship class and literature evidence tier. target_or_family pairs are the drug's own target or a close paralogue: these are positive controls confirming the pipeline recovers known pharmacology, not candidate associations. Pairs with no records were searched with every term present in PubMed's index.

**o4_ledger.** The thirty shortlisted pairs with model evidence, retrieval evidence and relationship class. Relationship class as assigned in build_ledger_v6.py, which was not blind to the retrieval counts.

**o4_popularity_control.** Gene popularity rank for the pairs each shortlist selected, both scored on the same midrank prior so the two are comparable. A low rank means the gene is frequently labelled in training and would be ranked highly by frequency alone. The v5 rule selected predominantly from the training top 20; the v6 rule does not.

**o4_retrieval_comparison.** Records matched per pair under the corrected query, 1456 in total, against the earlier query. v5 retrieved 341 records over these same pairs under retmax=15 with relevance sorting, so its per-pair counts measured the retrieval cap rather than the available evidence and cannot be reproduced. Pairs at zero were searched with every term present in PubMed's index.

**o4_support_sensitivity.** Shortlist composition by gene-support threshold.

**x_label_sparsity.** Candidate genes by number of labelled training drugs, averaged over five seeds, out of 1717. 73% carry at most one. With so little supervision spread across the candidate set there is little signal beyond which genes appear at all, which is why the gene-popularity prior reaches a large fraction of the best model's held-out MRR and why no architecture improves on a molecular baseline.

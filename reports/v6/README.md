# Objective 4 outputs, v6

Which directory is authoritative, and why the others are kept.

## Authoritative

- `objective4_corr_s3/` -- the shortlist used for Objective 4.
  Selection rule: pairs nominated by all six models under every
  independent drug-disjoint split in which the drug was held
  out, gene training support >= 3, ranked by climb over the
  gene-popularity prior, at most two pairs per drug and two per
  gene. 30 pairs from 153 corroborated.
- `objective4_corr_s3/retrieval_v2/` -- the PubMed retrieval
  behind the ledger. 562 records over 30 pairs.
- `objective4_corr_s3/ledger/` -- the screening ledger, the
  blind classification sheet, and the 131 abstracts to read.
- `objective4_cache/` -- seed-level model nominations, so any
  re-ranking reproduces without rescoring on a GPU.

## Superseded, kept for the audit trail

- `objective4/` -- the first v6 shortlist, ranked by climb over
  all pairs with no corroboration requirement. Its top entries
  are gramicidin D and daptomycin: large molecules with few
  fingerprint neighbours, whose predictions landed on genes with
  one training drug. Not used.
- `objective4_corr_s0/`, `_s2/`, `_s5/` -- the same selection at
  other gene-support thresholds, retained as the sensitivity
  analysis. Conclusions differ by three pairs across the range.
  Support 5 begins reintroducing the popularity bias the rule
  exists to control (median prior rank 30, 27% of genes in the
  training top 20, against 40 and 20% at support 3).

## Invalid, kept so the correction is documented

- `objective4_corr_s3/retrieval_v1_INVALID/` -- the first
  retrieval against this shortlist. Its gene clause added
  `"<symbol>"[MeSH Terms]`, which matches nothing: gene symbols
  are not MeSH headings, and PubMed reported even
  `"KIT"[MeSH Terms]` as a quoted phrase not found. The clause
  contributed no records in any run, and genes the literature
  names by protein rather than symbol returned zero. It
  recorded aceclofenac-PTGS2 as having no literature when it
  has at least 37 records. Do not cite any count from this
  directory. `retrieval_v2` replaces it, resolves gene synonyms
  from NCBI Gene by identifier, separates symbol-tier from
  protein-designation-tier counts, and stores PubMed's
  WarningList per pair so a zero can be distinguished from a
  malformed query.

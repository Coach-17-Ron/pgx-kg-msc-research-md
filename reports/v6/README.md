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

## The v5-pair comparison

`objective4/retrieval_v5pairs_v2/` is the authoritative
retrieval over the thirty pairs v5 shortlisted, and the basis
for the retrieval comparison in the dissertation. Pair list:
`objective4/shortlist_v5pairs.csv`.

`objective4/retrieval_v5pairs/` is the earlier run of the same
pairs. Its counts are real but a lower bound: the gene clause
held only the bare symbol plus a six-entry hand-curated alias
dictionary, and the `[MeSH Terms]` clause beside it matched
nothing. Kept for the audit trail; cite `_v2`.

Totals over the same thirty pairs:

| retrieval | records | note |
| --- | --- | --- |
| v5 | 341 | `retmax=15`, `sort=relevance`, not reproducible |
| v6 earlier | 1336 | cap lifted, aliases; MeSH clause inert |
| v6 corrected | 1456 | NCBI synonyms, two tiers, cap 600 |

Twenty of the thirty pairs are identical between the two v6
runs, so the synonym harvest adds records only where the bare
symbol was insufficient rather than inflating counts generally.
The ten that moved: midazolam-CYP2C19 +37, enalapril-AGTR1 +28,
omeprazole-CYP2C9 +26, chlorothiazide-ADD1 +15 (0 -> 15, the
thiazide congeners), celiprolol-ADRB1 +4, tamoxifen-KCNH2 +4,
esmolol-ADRB2 +3, and three pairs by one each.

The cap binds nowhere: midazolam-CYP2C19 matched 412 and was
re-fetched at cap 600 after the first pass clipped it at 400.

Four pairs return no records with every search term present in
PubMed's index and `No items found` recorded: vemurafenib-CYP3A5,
acetazolamide-HLA-DQB1, escitalopram-SRP19, torasemide-G6PD.
These are reported as unstudied. A fifth, chlorothiazide-ADD1,
was previously in that group and is not: alpha-adducin and
thiazide response is established literature, indexed under
hydrochlorothiazide.

# Team sport and collective anticipation: can local views explain a team’s next pass?

[Read the paper](paper/gnn-domain-sport.pdf) · [Manuscript source](docs/manuscript/) · [Reproduce the work](docs/release.md) · [Evidence](evidence/) · [Source release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-sport/tree/v2026.12.23)

Daniel Ari Friedman · Active Inference Institute · [daniel@activeinference.institute](mailto:daniel@activeinference.institute)

**Preprint** · [DOI 10.5281/zenodo.25580185](https://doi.org/10.5281/zenodo.25580185) · [Concept DOI 10.5281/zenodo.25580184](https://doi.org/10.5281/zenodo.25580184) · [Zenodo record 25580185](https://zenodo.org/records/25580185) · [alphaXiv AI Track discussion](https://www.alphaxiv.org/abs/2612.team-sport-collective-anticipation) · [Source release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-sport/releases/tag/v2026.12.23) · [Offline HTML](paper/gnn-domain-sport.html) · [Source on main](https://github.com/ActiveInferenceInstitute/gnn-domain-sport/tree/main)

**Status: published research preprint; DOI [10.5281/zenodo.25580185](https://doi.org/10.5281/zenodo.25580185) · Source release [v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-sport/tree/v2026.12.23).** Publication-ready manuscript for Team sport and collective anticipation in the Active Inference Institute GNN domain series, with the verified pilot code, pinned evidence, tests, historical receipt, six-chapter manuscript and tracked PDF, HTML and offline receipt.

## Question

Can local views explain a team’s next pass?

## Findings

- **Gate passes:** 6 matches / 60 events; match split disjoint with alignment
  checked at pass events (monotonic clocks, tamper rejections); shared
  visibility masks and hidden-entity exclusion audited; held-out evaluations
  complete; trajectory predictor best log loss; action simulator evaluated.
- **Held-out next-receiver prediction (20 events):**
  - `nearest_player` (T=12.0): log loss **1.3932**, accuracy 0.050, Brier
    0.7535, ECE 0.206.
  - `geometry_only` (T=0.5): log loss **1.4353**, accuracy 0.250, Brier 0.7667,
    ECE 0.089.
  - `trajectory_based` (T=0.5): log loss **1.2150**, accuracy **0.450**, Brier
    **0.6756**, ECE **0.028**.
- **Action simulator (held-out events, simulator only):** `model_pass`
  retention 0.814 / progress −1.80 / expected −3.030; `carry` 0.747 / 2.50 /
  **−0.155**; `delay` 0.858 / −1.00 / −1.994. The top-probability pass is not
  progress-aware in this fixture and carry has the best simulated expected
  value; this is a simulator trade-off only.
- Full tables: evidence/report.md (`evidence/report.md`), analysis.json (`evidence/analysis.json`).

## Reproduce

```sh
PYTHON=python3.15 sh run.sh check
PYTHON=python3.14 sh run.sh check
PYTHON=python3.15 sh run.sh evidence
PYTHON=python3.15 sh run.sh paper   # requires TEMPLATE_ROOT pinned Template checkout
```

`sh run.sh check` runs the pilot tests plus publication checks. `sh run.sh evidence` verifies the committed evidence manifest and source hashes, and `sh run.sh verify` regenerates the evidence in a temporary directory and requires byte-identical files on any platform (pitch coordinates are pinned to nine decimals before hashing). The tracked artifacts are `paper/gnn-domain-sport.pdf`, `paper/gnn-domain-sport.html` and `paper/receipt.json`.

## Scope and boundary

Release a synchronized field replay showing what each simulated player could see. Use sample data for the prototype. Tracking coordinates do not reveal gaze or establish a player’s mental state.

See `docs/review.md` and `docs/claims.md` for limitations and claim provenance. Data and software provenance follow citation and FAIR-data practice.

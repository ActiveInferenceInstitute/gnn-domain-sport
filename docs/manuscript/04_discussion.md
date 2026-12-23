# Discussion

## What the evidence supports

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

The comparison is bounded by the recorded gate and release boundary: Release a synchronized field replay showing what each simulated player could see. Use sample data for the prototype. Tracking coordinates do not reveal gaze or establish a player’s mental state.

## Relation to prior work and program context

The anchors recorded for this study @anchor29x1; @anchor29x2 provide the domain framing; methodological and provenance practice follows [@morris2019simulation; @nosek2018preregistration; @gnnsoftware; @ontologyvfive; @fepsoftware]. The pilot does not claim empirical or field validation beyond its synthetic or constructed fixtures.

## Threats to validity and limitations

Synthetic 6-match, 60-event pass snapshot fixture with a separately stored
visibility mask; **no Metrica sample tracking/event files, real player
trajectories, gaze or mental states were downloaded**. Predictors share masked
observations and trajectory features improve held-out log loss; alternative
actions are evaluated only in a deterministic simulator. Real intent and
action-effect claims remain out of scope. See docs/review.md (`docs/review.md`).

## Implications and next tests

The study's scale path is: Move from three-player passing patterns to full football possessions and changing formations. Model teammates and opponents with different observations of the same play. Next tests should preserve the committed gate, separate synthetic fixtures from empirical data, and evaluate acquisition, inference or policy alternatives under matched budgets.

## Conclusion

Team sport and collective anticipation is a verified, reproducible local study. Its headline results, gate checks and limitations are recorded in the committed evidence and summarized in the results; empirical and deployment claims remain outside this pilot unless independently validated.

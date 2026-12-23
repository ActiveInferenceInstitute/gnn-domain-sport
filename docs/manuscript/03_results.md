# Results

Primary evidence is shown in [@fig:results], secondary comparison in [@fig:sensitivity] and gate verification in [@fig:checks].

Local exploratory synthetic pass-event pilot for GNN Research Study 29. No remote write or public release occurred.

## Gate checks

- Events **60**; matches **6** (development [0, 1, 2, 3], held out [4, 5]); matches disjoint: **True**; alignment checked at pass events: **True**; clocks monotonic: **True**.
- Shared visibility masks: **True**; hidden entities excluded from predictor inputs: **True**; held-out evaluations complete: **True**; trajectory predictor best log loss: **True**; action simulator evaluated: **True** (tamper checks: {'rejects_nonvisible_receiver': True, 'rejects_nonpositive_clock': True}).

## Held-out next-receiver prediction (20 events from 2 held-out matches)

| Predictor | Fitted temperature | Log loss | Accuracy | Multiclass Brier | Top-1 confidence | Top-1 ECE |
|---|---:|---:|---:|---:|---:|---:|
| nearest_player | 12.0 | 1.3932 | 0.050 | 0.7535 | 0.256 | 0.206 |
| geometry_only | 0.5 | 1.4353 | 0.250 | 0.7667 | 0.339 | 0.089 |
| trajectory_based | 0.5 | 1.2150 | 0.450 | 0.6756 | 0.459 | 0.028 |

## Alternative-action simulator (held-out events; simulator only)

| Action | Mean retention probability | Mean progress units | Mean expected value |
|---|---:|---:|---:|
| model_pass | 0.814 | -1.80 | -3.030 |
| carry | 0.747 | 2.50 | -0.155 |
| delay | 0.858 | -1.00 | -1.994 |

## Interpretation boundary

Synthetic 6-match, 60-event pass snapshot fixture with a separately stored visibility mask; no Metrica sample tracking/event files, real player trajectories, gaze or mental states were downloaded. Predictors share the same masked observations and trajectory features improve held-out next-receiver log loss; alternative passing, carrying and delaying actions are evaluated only in a deterministic simulator. Real intent and action-effect claims remain out of scope.

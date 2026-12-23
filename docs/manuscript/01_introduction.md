# Introduction

Release a synchronized field replay showing what each simulated player could see. Use sample data for the prototype. Tracking coordinates do not reveal gaze or establish a player’s mental state.

This paper reports **Team sport and collective anticipation** in the GNN program's Shared understanding track at stage `Explore`. The motivating question is: **Can local views explain a team’s next pass?** The study tests the comparison "Compare nearest-player, geometry-only and trajectory-based predictors at matched visibility. Score next-receiver log loss and calibration on held-out matches. Evaluate alternative actions only in a simulator." in a bounded local design.

**Research questions and contributions.** The pilot builds: - Pinned synthetic pass-event fixture: 6 matches (4 development, 2 held-out),
  10 events per match (**60 events**), each with carrier, 4 visible teammates,
  visible opponents, match/possession IDs and monotonic clocks. Visibility mask
  radius 16: entities beyond the radius are stored only as `hidden_entities`
  and never read by predictors.
- Ground-truth next receiver sampled from a softmax (temperature 0.55) over
  visible teammates with utility
  `0.45·openness/20 + 0.35·lane/20 + 0.5·trajectory_lead`.
- Three predictors sharing identical masked observations, temperature fit per
  predictor on development matches via deterministic grid:
  - `nearest_player`: score `−distance/10`.
  - `geometry_only`: `0.6·openness/20 + 0.4·lane/20`.
  - `trajectory_based`: `0.35·openness/20 + 0.3·lane/20 + 0.55·trajectory_lead`.
- Held-out scoring: next-receiver log loss, top-1 accuracy, multiclass Brier,
  top-1 confidence and 5-bin ECE.
- Deterministic action simulator on held-out events only: `model_pass`
  (trajectory top teammate), `carry` and `delay` scored by retention
  probability, progress and expected value
  `retention·progress − (1−retention)·8`.
- 7 tests, 5 evidence files (prot It retains all local evidence and reports limitations and release boundaries explicitly.

## Relation to prior work

The study is anchored in the sources recorded with the proposal @anchor29x1; @anchor29x2 and follows simulation-study, preregistration, FAIR-data and software-citation practice [@morris2019simulation; @nosek2018preregistration; @gnnsoftware; @ontologyvfive; @fepsoftware]. These sources provide domain context and methodological discipline; they do not validate the synthetic pilot or imply field performance.

## Design at a glance

The study design is summarized in [@fig:design].

| Element | Choice |
|:---|:---|
| Question | Can local views explain a team’s next pass? |
| Field / program | Joint action / Shared understanding |
| Mechanism | Estimate intended runs, open passing lanes and team intent from short movement histories under synthetic viewing masks. Pass, carry or delay. Trade possession retention against progress. |
| Comparison | Compare nearest-player, geometry-only and trajectory-based predictors at matched visibility. Score next-receiver log loss and calibration on held-out matches. Evaluate alternative actions only in a simulator. |
| Data | Pinned, permitted Metrica tracking and event files aligned by clock, with match and possession IDs and separately documented synthetic visibility masks. |

The remainder describes the protocol and methods (Section 2), reports the committed results (Section 3), discusses validity boundaries and next tests (Section 4), and records reproduction and claim provenance (Section 5).

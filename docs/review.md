# Protocol, review and gate disposition

- **Question:** Can local views explain a team's next pass?
- **Pinned synthetic protocol:** 6 matches (4 development, 2 held out), 10
  events/match (60 events), visibility radius 16 with hidden entities stored
  separately; next receiver sampled from temperature-0.55 softmax utility over
  visible teammates. Predictors nearest/geometry/trajectory share the same
  masked view; temperature fit per predictor on development matches.
  Held-out log loss, accuracy, multiclass Brier, top-1 ECE (5 bins); action
  simulator on held-out events for model_pass/carry/delay with expected value
  = retention*progress - (1-retention)*8.
- **Gate satisfied locally:** matches disjoint and pass-event alignment valid
  (tamper rejection for nonvisible receiver and nonpositive clock); shared
  visibility masks and hidden-entity exclusion verified; held-out evaluation
  complete; trajectory best log loss; action simulator evaluated; deterministic
  replay.
- **Findings:** held-out log loss: trajectory 1.2150 (acc .450, Brier .6756,
  ECE .028), nearest 1.3932 (acc .050, ECE .206), geometry 1.4353 (acc .250,
  ECE .089). Action simulator mean retention/progress/expected: model_pass
  .814/-1.80/-3.030; carry .747/2.50/-0.155; delay .858/-1.00/-1.994.
- **Out of scope:** real Metrica tracking/events, player gaze/intent, richer
  visibility (cones, occlusion), learned trajectory predictors, real action
  effects outside simulator.
- **Boundary:** synthetic protocol only; no remote/public/archive action; prior
  receipts preserved.

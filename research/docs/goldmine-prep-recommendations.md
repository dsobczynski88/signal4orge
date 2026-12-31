# Goldmine prep recommendations after notebook 02

This note records what [`notebooks/02_goldmine_prep_and_models.ipynb`](../../notebooks/02_goldmine_prep_and_models.ipynb) found, and what would have to change in source if a later pass adopts the winning recipe. It does not change production code.

The published B4 study was rerun on the rebuilt fundamentals first. Mean quarter AUC moved from 0.702 to 0.707. Notebook 02 then scored the notebook 01 extras on the same walk-forward window.

## What the scores said

| Recipe | Mean quarter AUC | Flag hit | Label capture |
|---|---:|---:|---:|
| logit-vol | 0.662 | 19.3% | 18.8% |
| logit-risk | 0.658 | 20.2% | 20.2% |
| logit-full, median fill, no scale | 0.644 | 21.0% | 21.0% |
| B4 today | 0.707 | 24.1% | 18.7% |
| logit-full, clip-impute-scale | 0.712 | 24.5% | 24.5% |
| logit-full plus quarter ranks | 0.713 | 24.6% | 24.5% |
| logit-l1 | 0.714 | 24.8% | 24.8% |

The notebook 01 extras did not move B4 by the material bar of 0.005 AUC. They did make logistic regression usable, and the prepared logits then beat current B4.

B4 group ablation on the rebuilt panel:

| Group removed | AUC change |
|---|---:|
| Filing overlay | −0.020 |
| Price and risk | −0.012 |
| Fundamentals | −0.008 |
| Sector | −0.004 |
| Size and liquidity | −0.001 |

## What should not go into `prepare_training_frame()`

[`prepare_training_frame()`](../../src/signal4orge/data/frame.py) should keep building the labeled $2 billion table, the goldmine label, and the sector dummies. It should not write clip bounds, medians, scaled values, or a selected feature list onto that table.

Those statistics leak if they are fit on the full labeled history, including the years a walk-forward fold is about to score. They also change B4's inputs. Notebook 02 showed that winsorizing, median fill, and correlation drops do not help the current tree.

Keep missing values missing on the B4 path. The tree can split on them.

## If the current B4 model stays

No change to `prepare_training_frame()`, [`fit_model()`](../../src/signal4orge/model/spec.py), [`report_v5.py`](../../research/reports/goldmine/report_v5.py), or [`load_live_features()`](../../src/signal4orge/data/frame.py) is earned by the B4 extras.

Optional later B4 work that notebook 02 did not score as a production change: the isotonic map creates tied scores, so the strict top-tenth flag kept 2,805 names instead of about 3,600. Rank the raw tree score, or break isotonic ties, before treating label capture as a model-quality drop.

## If the winning logistic recipe is adopted

The winning notebook recipe is L1 logistic regression on the 51 goldmine columns, after the landmine [`ClipImputeScale`](../../research/landmine/models.py) path: training 1st/99th clip, training median fill, missing flags, then standard scaling.

That path needs these source changes. None of them belong as a silent rewrite inside `prepare_training_frame()`.

1. **Fit-time transformer.** Add a goldmine logistic pipeline next to the B4 fit, either in [`src/signal4orge/model/spec.py`](../../src/signal4orge/model/spec.py) or a new `signal4orge.model.logit` module. Fit `ClipImputeScale` on the training fold only. Save the fitted clip bounds, medians, means, scales, missing-flag setting, coefficient vector, and kept columns with the model artifact.

2. **Walk-forward study.** [`research/reports/goldmine/study.py`](../../research/reports/goldmine/study.py) would call that pipeline instead of `fit_model()` if logistic becomes the published model. Each test year still trains only on earlier quarters. L1 column keep, if used, is chosen on that same training fold.

3. **Live scoring.** [`score_rows()`](../../research/reports/goldmine/study.py) and the v5 report must apply the saved transformer before `predict`. [`load_live_features()`](../../src/signal4orge/data/frame.py) can keep returning the raw nowcast columns. The scorer, not the frame builder, applies the saved clip, fill, flags, and scale.

4. **`prepare_training_frame()` optional extras.** The only frame-builder additions that do not leak are row-level or within-quarter feature columns that use no label and no future quarter:
   - a broken-price screen that nulls blow-up fields such as PPCB 2025
   - within-quarter rank columns for heavy-tailed ratios

   Notebook 02 found those two extras too small to change B4. Quarter ranks added 0.001 AUC to logit-full. Add them to `prepare_training_frame()` only if the adopted logistic model is the ranks variant.

5. **Artifact contract.** Today's [`model.joblib`](../../research/reports/goldmine/model.joblib) stores a tree, an isotonic map, feature names, and sector columns. A logistic artifact must also store the fitted `ClipImputeScale` state. Scoring with yesterday's tree loader would be wrong.

6. **Tests.** Extend [`tests/signal4orge/test_prepare_training_frame.py`](../../tests/signal4orge/test_prepare_training_frame.py) only if the frame builder gains the screen or rank columns. Add a fold-local test that clip bounds and medians are fit on training rows and then applied to a later quarter, and that live scoring uses the saved transformer rather than refitting on the nowcast panel.

## Recommendation

Leave `prepare_training_frame()` unchanged for the current B4 product. The extras that helped are logistic-model repairs, and they belong in a fit-time pipeline if goldmine switches off the tree. Do not put those repairs into the shared training frame, because that would change B4 without helping it.

# One walk-forward fold

One walk-forward fold is one test year. For 2023, the model may learn only from quarters that had already finished before 2023 started. It then scores 2023Q1 through 2023Q4, and that 2023 model is done. The next fold is a new fit for 2024.

This note walks the 2023 fold from [notebooks/02_features_and_one_fold.ipynb](../reports/goldmine/notebooks/02_features_and_one_fold.ipynb). The real fit uses 31,455 training rows from the last published study. Training reads `data/derived/` through `load_frame()`. From 2012 on, those derived fundamentals were later rebuilt from the local EDGAR facts; see [fundamentals-rebuild.md](fundamentals-rebuild.md). The steps below use a handful of names so the split is easy to see. The steps are the same.

Think of the fold as a closed-book exam. Study through 2022, then sit the 2023 test.

## The 2023 split

```
2010 -------- 2021 | 2022 Q1  Q2  Q3  Q4 | 2023 Q1  Q2  Q3  Q4
[ preview tree ] [ calibration window ] [ score these four ]
[ -------- train through 2022Q4 -------- ]
```

A goldmine label is known only after the quarter ends. 2022Q4's returns finish at the end of 2022, so those rows are fair training data for a model that will score 2023Q1.

In this fold the notebook counts:

- 31,455 training rows through 2022Q4
- 4,030 of those rows in 2022, used as the calibration window
- 4,958 test rows across 2023Q1–2023Q4

The same 2023 fit scores all four 2023 quarters.

## Inside `fit_model`

The tree ranks names. The isotonic map turns that ranking number into a probability you can read as a goldmine rate. The map needs scores from names the preview tree has not trained on, so 2022 is held out for that job. The map itself is walked in [isotonic-calibration-description.md](isotonic-calibration-description.md).

### Step 1. Fit a preview tree on 2010–2021

Leave 2022 out. This tree is a practice model.

### Step 2. Score 2022 with that preview tree

Suppose four 2022 names get these raw scores:

| 2022 name | Raw score | Actually a goldmine? |
|---|---:|---|
| Oak | 0.12 | no |
| Pine | 0.18 | no |
| Elm | 0.35 | yes |
| Ash | 0.48 | yes |

If you treated the raw score as a probability, Oak would look like a 12% goldmine chance. The map checks what actually happened among similar 2022 names.

### Step 3. Fit the isotonic map on those 2022 rows

The map is a lookup from raw score to observed goldmine rate. It stays between 0 and 1, and it may stay flat or rise as the raw score rises. In this toy window, low scores like 0.12–0.18 map toward 0, and high scores like 0.35–0.48 map toward 1.

### Step 4. Throw away the preview tree and refit

Refit on all training rows through 2022Q4. 2022 goes back into the training set, because those labels are already known. The map stays the one learned from the preview scores.

### Step 5. Score 2023

A 2023 name, say Cedar, gets a raw score from the refit tree. The map turns that raw score into the published probability. Then 2023 names are ranked inside each quarter.

## After this fold

2024 is a new fold. Training grows by one year, through 2023Q4. The 2023 model is not reused to score 2024.

## The whole process in one line

Train on finished history through 2022Q4 → preview tree scores 2022 → 2022 labels teach the map → refit the tree on all of that history → score 2023 → stop.

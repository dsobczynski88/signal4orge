# Isotonic calibration

The goldmine model has two pieces. The tree ranks names. The isotonic map turns that ranking number into a probability you can read as a goldmine rate.

This note walks the 2023 fold from [notebooks/02_features_and_one_fold.ipynb](../reports/goldmine/notebooks/02_features_and_one_fold.ipynb). The real fit uses 31,455 training rows from the last published study. The steps below use a handful of names so the map is easy to see. The steps are the same. The fold mechanics stay the same after the 2012+ fundamentals rebuild; rerun the goldmine study before treating those published row counts as trained on the restored ratios.

## The question the map answers

The tree already outputs a number between 0 and 1. Call that the **raw score**. Higher means the tree ranks the name as more goldmine-like.

That raw score is still a ranking number. The isotonic map asks a different question:

> Among names that got a similar raw score in 2022, what share actually finished as goldmines?

That share becomes the published score.

## Which models the map is for

Isotonic calibration is a map from a raw score to the rate that actually happened. Any classifier that outputs a score can use it, including a tree and a logistic regression.

Goldmine applies the map to the tree because a boosted tree’s raw score is mainly a ranking number. A raw `0.40` is a strong rank. It is not automatically “40% of similar names finished as goldmines.” The landmine ladder treated that as B4’s job: B3 ranked names, and B4 asked whether the published number matched the observed rate. Rank quality barely moved. Brier skill improved.

A logistic regression already tries to output a probability. It fits a logistic curve and optimizes log loss, so a well-specified logit is often closer to calibrated than a tree. A second map can still help when the linear log-odds assumption is wrong, when clipping or filling shifts the probabilities, or when the 10% goldmine base rate and year-to-year changes leave the fitted curve too steep or too flat. In this repo, B0 and B1 are uncalibrated logits. Only the tree rungs get the isotonic map.

Check a reliability plot on a holdout window before adding the map: bin the raw scores and compare the mean predicted probability with the observed goldmine rate. If a logit already sits near the diagonal, isotonic will change little. The goldmine flag is a within-quarter rank cut, so ranking matters more than the probability scale. If the logit is systematically high or low, calibration is appropriate. For a logistic model, Platt scaling is often the first choice because it fits a simple sigmoid and needs less calibration data. Isotonic is more flexible and can flatten stretches into ties, which this note already shows on the tree map.

The same walk-forward rule still applies: fit the map on scores from quarters the preview model has not trained on, then refit the model on the full training window.

## Step 1. Fit a preview tree, then score 2022

For the 2023 fold, training is everything through 2022Q4. The last four of those quarters, 2022Q1–2022Q4, are the calibration window.

The preview tree is fit only on quarters before 2022Q1. Then it scores the 2022 names, which it has not trained on.

Toy calibration table:

| 2022 name | Preview raw score | Actually a goldmine? |
|---|---:|---:|
| A | 0.08 | 0 |
| B | 0.10 | 0 |
| C | 0.18 | 0 |
| D | 0.20 | 1 |
| E | 0.22 | 0 |
| F | 0.35 | 1 |
| G | 0.38 | 0 |
| H | 0.50 | 1 |

If you read the raw scores as probabilities, name H looks like a 50% goldmine chance. In this tiny window, the high-score names were goldmines more or less often than that. The raw number and the observed rate do not match yet.

## Step 2. Fit the isotonic map on those 2022 rows

Isotonic regression builds a lookup from raw score to goldmine rate, with two rules:

- the published score stays between 0 and 1
- as the raw score goes up, the published score can stay the same or rise; it cannot fall

On the toy table, one possible map is:

| Raw score range | Observed goldmine rate | Mapped score |
|---|---:|---:|
| 0.08 to 0.18 | 0 of 3 = 0% | 0.00 |
| 0.20 to 0.22 | 1 of 2 = 50% | 0.50 |
| 0.35 to 0.38 | 1 of 2 = 50% | 0.50 |
| 0.50 | 1 of 1 = 100% | 1.00 |

Two things happened:

1. Raw 0.20 became **0.50**, because half of the similar 2022 names were goldmines.
2. Raw 0.35 and raw 0.38 both became **0.50**. The map flattened that stretch. Those two names now share a score.

The real 2023 map does the same thing at larger scale. One of its flat stretches sends every raw score from 0.1769 to 0.3954 to **0.1563**. That is why the notebook’s 2023Q2 ranking shows many names tied at `0.1563`.

## Step 3. Throw away the preview tree and refit

The preview tree existed only to produce honest 2022 scores for the map.

The tree that will score 2023 is then refit on all training rows through 2022Q4, including 2022. The map stays the one learned from the preview scores.

## Step 4. Score a 2023 name

Suppose a 2023 name gets raw score **0.21** from the refit tree.

The map looks up 0.21. In the toy table that sits in the 0.20–0.22 range, so the published score is **0.50**.

Read that as: among 2022 names with similar raw scores, about 50% finished as goldmines.

Another 2023 name with raw score **0.36** also maps to **0.50**. The tree ranked the first name lower than the second. After calibration they can still tie, because the 2022 goldmine rate did not rise across that stretch.

## Step 5. Rank and flag inside the quarter

The published scores are then ranked inside 2023Q2, for example. Rank 1 is the highest score. A name is flagged only when its average-rank percentile is strictly above 0.90.

The flag fires from the within-quarter rank of the mapped scores. A fixed score such as 0.50 is a probability, and the flag rule is a rank cut.

## The whole process in one line

Preview tree scores 2022 → 2022 labels teach the map what those scores were worth → refit tree scores 2023 → map turns each 2023 raw score into a goldmine probability → rank those probabilities and flag the top tenth.

The map changes the meaning of the number. Rank order stays almost the same, except where the map ties several raw scores onto one probability.

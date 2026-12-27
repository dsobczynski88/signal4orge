# Goldmine study

This study keeps NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. A name is a goldmine label when its return from TimePoint A to quarter-end is in the top 10% of that quarter's $2 billion universe. The score is a B4 tree plus an isotonic map, fit to that label. The inputs are the 39 B4 columns and one-hot Yahoo sector. Sector comes from today's cache, not from the historical TimePoint A.

The model reads 51 columns: 39 B4 features and 12 sector dummies. A name is flagged when its score is in the highest tenth of that quarter's mid-large scores. Rank 1 and score band 10 are the highest scores.

The test window is 2019 through 2025, plus 2026Q1 and 2026Q2. Each test year is scored by a fit on earlier quarters in the same universe. The earlier winner-label check that reached AUC 0.751 used a different cut: top 10% of the full eligible quarter, including smaller stocks. This note recomputes AUC on the within-universe goldmine label.

The scored set is 35699 names across 30 quarters. 3397 of those names are goldmine flags. 3586 finished as goldmine labels. The within-universe base rate is 10.0%.

## Predictive capability

Mean quarter AUC is 0.702. 23.7% of flagged names finished in the goldmine tenth, against 8.6% of the other names. The flag captured 22.5% of the goldmine labels. 54.7% of the labels landed in score bands 8 through 10.

The flagged median return is -0.3%, against 0.3% for the other names. Across quarters, the average Spearman correlation between the score and the signed return is 0.011. 23.7% of flagged names finished in the best return tenth, and 20.8% finished in the worst return tenth.

## Score bands

Band 10 is the highest score. Band 1 is the lowest. Hit rate is the share of names in that band that finished as goldmine labels. Label share is the share of all goldmine labels that landed in that band.

| Score band | Names | Goldmine flags | Goldmine labels | Hit rate | Label share | Median return | Best return tenth | Worst return tenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3584 | 0 | 87 | 2.4% | 2.4% | 0.3% | 2.4% | 2.9% |
| 2 | 3567 | 0 | 119 | 3.3% | 3.3% | 0.8% | 3.3% | 3.5% |
| 3 | 3566 | 0 | 181 | 5.1% | 5.0% | 0.5% | 5.0% | 3.9% |
| 4 | 3567 | 0 | 190 | 5.3% | 5.3% | 0.8% | 5.3% | 5.0% |
| 5 | 3575 | 0 | 285 | 8.0% | 7.9% | 0.2% | 8.0% | 7.2% |
| 6 | 3560 | 0 | 343 | 9.6% | 9.6% | 0.0% | 9.6% | 10.4% |
| 7 | 3566 | 0 | 421 | 11.8% | 11.7% | 0.4% | 11.7% | 12.0% |
| 8 | 3567 | 0 | 525 | 14.7% | 14.6% | -0.4% | 14.7% | 15.8% |
| 9 | 3566 | 292 | 600 | 16.8% | 16.7% | -0.2% | 16.8% | 19.4% |
| 10 | 3581 | 3105 | 835 | 23.3% | 23.3% | 0.3% | 23.3% | 20.2% |

Band 10's hit rate is 23.3%. Band 1's is 2.4%.

## Reading

The score ranks the chance of a top-10% quarter inside the $2 billion universe. A high score is a stronger goldmine candidate. The flag is a screen, not a guarantee: most flagged names still miss the top tenth, and many goldmine labels land outside the flag.

Quarter rates are in `quarters.csv`. Score-band rates are in `bands.csv`. Walk-forward scores are in `scored.csv`. The live report model is `model.joblib`.

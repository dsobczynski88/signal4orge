# Goldmine study

This study keeps NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. A name is a goldmine label when its return from TimePoint A to quarter-end is in the top 10% of that quarter's $2 billion universe. The score is a B4 tree plus an isotonic map, fit to that label. The inputs are the 39 B4 columns and one-hot Yahoo sector. Sector comes from today's cache, not from the historical TimePoint A.

The model reads 51 columns: 39 B4 features and 12 sector dummies. A name is flagged when its score is in the highest tenth of that quarter's mid-large scores. Rank 1 and score band 10 are the highest scores.

The test window is 2019 through 2025, plus 2026Q1 and 2026Q2. Each test year is scored by a fit on earlier quarters in the same universe. The earlier winner-label check that reached AUC 0.751 used a different cut: top 10% of the full eligible quarter, including smaller stocks. This note recomputes AUC on the within-universe goldmine label.

The scored set is 36093 names across 30 quarters. 2805 of those names are goldmine flags. 3627 finished as goldmine labels. The within-universe base rate is 10.0%.

## Predictive capability

Mean quarter AUC is 0.707. 24.1% of flagged names finished in the goldmine tenth, against 8.9% of the other names. The flag captured 18.7% of the goldmine labels. 55.4% of the labels landed in score bands 8 through 10.

The flagged median return is -0.5%, against 0.4% for the other names. Across quarters, the average Spearman correlation between the score and the signed return is 0.017. 24.1% of flagged names finished in the best return tenth, and 21.5% finished in the worst return tenth.

## Score bands

Band 10 is the highest score. Band 1 is the lowest. Hit rate is the share of names in that band that finished as goldmine labels. Label share is the share of all goldmine labels that landed in that band.

| Score band | Names | Goldmine flags | Goldmine labels | Hit rate | Label share | Median return | Best return tenth | Worst return tenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3623 | 0 | 86 | 2.4% | 2.4% | 0.3% | 2.4% | 3.4% |
| 2 | 3608 | 0 | 115 | 3.2% | 3.2% | 0.4% | 3.2% | 3.2% |
| 3 | 3604 | 0 | 148 | 4.1% | 4.1% | 0.7% | 4.1% | 4.2% |
| 4 | 3609 | 0 | 198 | 5.5% | 5.5% | 0.6% | 5.5% | 4.9% |
| 5 | 3609 | 0 | 308 | 8.5% | 8.5% | 0.6% | 8.5% | 7.0% |
| 6 | 3603 | 0 | 341 | 9.5% | 9.4% | -0.1% | 9.4% | 9.8% |
| 7 | 3604 | 0 | 421 | 11.7% | 11.6% | 0.2% | 11.7% | 12.3% |
| 8 | 3609 | 0 | 562 | 15.6% | 15.5% | 0.1% | 15.5% | 15.5% |
| 9 | 3603 | 110 | 626 | 17.4% | 17.3% | -0.2% | 17.4% | 19.3% |
| 10 | 3621 | 2695 | 822 | 22.7% | 22.7% | 0.0% | 22.7% | 20.6% |

Band 10's hit rate is 22.7%. Band 1's is 2.4%.

## Reading

The score ranks the chance of a top-10% quarter inside the $2 billion universe. A high score is a stronger goldmine candidate. The flag is a screen, not a guarantee: most flagged names still miss the top tenth, and many goldmine labels land outside the flag.

Quarter rates are in `quarters.csv`. Score-band rates are in `bands.csv`. Walk-forward scores are in `scored.csv`. The live report model is `model.joblib`.

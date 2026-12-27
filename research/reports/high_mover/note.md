# High-mover study

This study keeps NYSE and Nasdaq names with a market cap of at least $2 billion at TimePoint A. The score is the landmine model's estimate, refit on that universe, of finishing in the worst 10% of the full quarter. A name is called a high-mover when its score is in the highest tenth of that mid-large quarter. The score is known at TimePoint A. The return runs from TimePoint A to quarter-end.

The test window is 2019 through 2025, plus 2026Q1 and 2026Q2. Each test year is scored by a fit on earlier quarters in the same universe. The exchange list is today's SEC file, not the listing on the historical TimePoint A.

The scored set is 35699 names across 30 quarters. 3493 of those names are high-movers.

## Predictive capability

A high-mover has a higher chance of a large move. 42.8% of high-movers finished at least 20% away from the TimePoint A price, against 13.9% of the other names. That is 3.1 times the rate of the other names. The high-mover rate was higher in 30 of 30 quarters.

The median absolute return is 16.8% for high-movers and 7.6% for the other names. Across quarters, the average Spearman correlation between the score and the absolute return is 0.320. The average correlation between the score and the signed return is -0.052. The score tracks the size of the move more than the direction.

## Downside and upside

The large moves are not symmetric. 26.4% of high-movers lost at least 20%, against 6.1% of the other names, a lift of 4.3. 16.4% of high-movers gained at least 20%, against 7.8%, a lift of 2.1.

High-movers also land in both return tails more often. 31.8% finished in the worst return tenth, against 7.7%. 19.4% finished in the best return tenth, against 9.0%. The median signed return is -4.9% for high-movers and 0.6% for the other names.

## Score bands

Band 10 is the highest score. Band 1 is the lowest. The highest band has the largest median absolute return and the highest large-move rate.

| Score band | Names | Median return | Median absolute return | Move of at least 20% | Worst return tenth | Best return tenth |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3584 | 0.8% | 5.5% | 4.8% | 3.0% | 3.6% |
| 2 | 3567 | 0.8% | 5.6% | 5.8% | 3.5% | 4.2% |
| 3 | 3566 | 0.8% | 6.4% | 7.7% | 4.3% | 5.3% |
| 4 | 3567 | 0.7% | 6.9% | 9.7% | 5.2% | 6.6% |
| 5 | 3575 | 0.8% | 7.5% | 11.5% | 6.2% | 7.7% |
| 6 | 3560 | 1.0% | 8.7% | 15.9% | 7.4% | 11.2% |
| 7 | 3566 | 0.0% | 8.9% | 17.0% | 9.2% | 11.2% |
| 8 | 3567 | -0.1% | 10.6% | 23.6% | 13.4% | 14.0% |
| 9 | 3566 | -0.3% | 11.8% | 28.4% | 17.0% | 17.2% |
| 10 | 3581 | -4.6% | 17.0% | 42.9% | 31.2% | 19.2% |

Band 10's median absolute return is 17.0%. Band 1's is 5.5%.

## Reading

The high-mover flag has predictive capability for the size of the coming move. It is not a winner screen and not a pure loser screen. A high-mover is more likely to finish far from the TimePoint A price, and more of those large moves are losses than gains.

Group rates are in `groups.csv`. Quarter rates are in `quarters.csv`. Score-band rates are in `bands.csv`.

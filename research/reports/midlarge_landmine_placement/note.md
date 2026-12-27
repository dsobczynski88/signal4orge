# Where mid-large returns fall in the landmine ranks

The landmine model was fit again on NYSE and Nasdaq names worth at least $2 billion. The label is still the worst 10% of the full quarter. Each test year from 2019 through 2025, plus 2026Q1 and 2026Q2, is scored by a fit on earlier quarters in this same set. A name is flagged when its score is in the highest tenth of that mid-large quarter.

Band 10 is the highest landmine score. Band 1 is the lowest.

The highest tenth of realized returns does not sit in the safest predicted band. Of those top returners, 19% were flagged. The other 81% were not. Their median predicted band is 8, toward the riskier side. Only 4% of them landed in band 1.

The flagged tenth is still the weaker group on the median: -4.9%, against +0.6% for the names that were not flagged. It also holds more of the worst returns than of the best returns. 31% of the bottom return tenth were flagged, and 31% of flagged names were in that bottom tenth. 19% of flagged names were in the top return tenth.

| Predicted band | Share of the top return tenth | Median realized return |
|---|---:|---:|
| 1 | 3.6% | 0.8% |
| 2 | 4.2% | 0.8% |
| 3 | 5.3% | 0.8% |
| 4 | 6.6% | 0.7% |
| 5 | 7.7% | 0.8% |
| 6 | 11.2% | 1.0% |
| 7 | 11.2% | 0.0% |
| 8 | 13.9% | -0.1% |
| 9 | 17.1% | -0.3% |
| 10 | 19.2% | -4.6% |

The placement counts are in `top_return_placement.csv`. The scored rows are in `scored.csv`.

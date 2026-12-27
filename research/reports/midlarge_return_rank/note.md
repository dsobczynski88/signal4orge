# Mid-large cap return ranks

This note asks whether a model fit to realized return ranks mid-large NYSE and Nasdaq names in an order that matches what those names later returned.

## Universe

A row is included when the price is fresh at TimePoint A, the realized return from TimePoint A to quarter-end is known, the market cap at TimePoint A is at least $2 billion, and the ticker is on NYSE or Nasdaq in the current SEC exchange list. S&P 500 membership is not required. Training starts in 2010.

In 2026Q2 that rule keeps 1450 names (862 NYSE, 588 Nasdaq).

The exchange list is today's SEC file, not the listing on the historical TimePoint A. A name that later changed exchange, or that is missing from the file, is classified by today's list or left out.

## How the ranks were made

For each test year from 2019 through 2025, one regressor is fit on earlier quarters in this universe and then scores that year's four quarters. 2026Q1 and 2026Q2 are scored by one fit on quarters before 2026Q1. The fit uses the 39 B4 columns and a forward return clipped to -100% through +500%. The bands below use the unclipped realized return.

Band 10 is the highest predicted tenth inside that quarter. Band 1 is the lowest. This is the reverse of the landmine report, where rank 1 is the weakest name.

Every planned test quarter had enough names.

## Return fit

The return fit's median realized return does not rise with every band. The ends still separate: the highest predicted band has the higher median return. Across the test quarters the average Spearman correlation between predicted return and realized return is 0.065. Band 10's median return is 1.7%, and band 1's is -1.4%. The gap is 3.1%.

| Band | Names | Median return | Mean return | Positive |
|---|---:|---:|---:|---:|
| 1 | 3584 | -1.4% | -2.2% | 45.6% |
| 2 | 3567 | -0.3% | 0.0% | 49.1% |
| 3 | 3566 | 0.3% | 0.4% | 50.9% |
| 4 | 3567 | 0.2% | 0.3% | 51.1% |
| 5 | 3575 | 0.5% | 0.4% | 51.7% |
| 6 | 3560 | 0.4% | 0.5% | 51.7% |
| 7 | 3566 | 0.3% | 0.6% | 51.4% |
| 8 | 3567 | 0.5% | 0.7% | 51.5% |
| 9 | 3566 | 0.9% | 2.0% | 53.0% |
| 10 | 3581 | 1.7% | 3.7% | 54.4% |

## Saved champion

The champion ranks the chance of a worst-10% quarter. Here it is ordered by the negative of that score, so band 10 is the names it calls least likely to be landmines. The saved file was fit through 2026Q1. Its scores on 2019 through 2026Q1 are not a walk-forward. 2026Q2 is the quarter that fit did not train on.

The champion's median realized return does not rise with every band. Band 1 is the weak group: its median return is well below the other bands. Bands 9 and 10 are close to each other. Across the same test quarters the average Spearman correlation is 0.115. Band 10's median return is 1.2%, and band 1's is -9.0%. The gap is 10.2%. On 2026Q2 alone the champion's Spearman correlation is -0.047.

| Band | Names | Median return | Mean return | Positive |
|---|---:|---:|---:|---:|
| 1 | 3584 | -9.0% | -5.6% | 35.7% |
| 2 | 3567 | -0.9% | 1.6% | 47.9% |
| 3 | 3566 | 0.5% | 1.6% | 51.1% |
| 4 | 3567 | 0.3% | 1.3% | 50.8% |
| 5 | 3575 | 0.7% | 1.4% | 52.2% |
| 6 | 3560 | 1.1% | 1.6% | 54.5% |
| 7 | 3566 | 0.5% | 1.0% | 51.9% |
| 8 | 3567 | 0.9% | 1.0% | 53.9% |
| 9 | 3566 | 1.4% | 1.2% | 56.3% |
| 10 | 3581 | 1.2% | 1.4% | 56.2% |

## By year

Each figure is the average of that year's quarterly Spearman correlations.

| Year | Return fit | Champion |
|---|---:|---:|
| 2019 | 0.128 | 0.146 |
| 2020 | 0.053 | 0.065 |
| 2021 | 0.086 | 0.158 |
| 2022 | 0.028 | 0.237 |
| 2023 | 0.039 | 0.066 |
| 2024 | 0.074 | 0.095 |
| 2025 | 0.037 | 0.077 |
| 2026 | 0.081 | 0.039 |

Quarter-level correlations and gaps are in `quarters.csv`. The yearly averages are in `yearly.csv`. The band totals are in `bands.csv`.

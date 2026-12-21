# Data

## MovieLens 25M

| | |
|---|---|
| Source | GroupLens, `https://files.grouplens.org/datasets/movielens/ml-25m.zip` |
| Version | ml-25m, generated 2019-11-21 (ratings from 1995-01-09 to 2019-11-21) |
| Integrity | 261,978,986 bytes, MD5 `6b51fb2759a8657d3bfcbfc42b592ada` (matches GroupLens' published `.md5`), downloaded 2026-12-20 |
| How | `scripts/download_data.py` (TLS verified with Mozilla's CA bundle; TROUBLESHOOTING T6) |
| License | GroupLens usage license: research use; cite the paper below; **no redistribution without permission**; no commercial use without permission |
| Citation | F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872 |
| Genome citation | Jesse Vig, Shilad Sen, and John Riedl. 2012. The Tag Genome. ACM TiiS 2, 3: 13:1-13:44. https://doi.org/10.1145/2362394.2362395 |

Because of the no-redistribution clause, no MovieLens rows are committed, not even samples. Tests and CI use a synthetic dataset in the same format (`tests/synthetic.py`).

### Row counts (match the dataset README exactly)

| File | Rows |
|---|---:|
| ratings | 25,000,095 |
| tags | 1,093,360 |
| movies | 62,423 |
| links | 62,423 |
| genome-scores | 15,584,448 (13,816 movies x 1,128 tags) |
| genome-tags | 1,128 |

### Split (t1 = 2016-07-01, t2 = 2018-01-01, UTC)

| Split | Ratings | Share | Positives (rating >= 4) | Users | Items | Calendar span |
|---|---:|---:|---:|---:|---:|---|
| train | 20,028,309 | 80.1% | 9,993,844 | 138,001 | 34,691 | 1995-01-09 to 2016-06-30 |
| val | 2,460,391 | 9.8% | 1,213,387 | 17,791 | 36,924 | 2016-07-01 to 2017-12-31 (548 days) |
| test | 2,511,395 | 10.0% | 1,245,580 | 18,512 | 49,427 | 2018-01-01 to 2019-11-21 (689 days) |

### Who and what is in the evaluation windows (share of positives)

| Cohort | val | test |
|---|---:|---:|
| new users (no train ratings) | 86.4% (12,542 users) | 89.9% (14,390 users) |
| warm users (>= 5 train positives) | 13.4% (5,184 users) | 9.8% (4,071 users) |
| light users (some train ratings, < 5 positives) | 0.3% | 0.2% |
| new items (no train ratings) | 4.2% (10,383 items) | 11.4% (21,355 items) |
| sparse items (< 20 train ratings) | 2.3% | 3.0% |
| items with a tag genome vector | 98.3% | 97.1% |

These cohorts are relative to the **train window (before t1)**, which describes the raw data. Evaluation uses cohorts relative to each split's own training data: test models are refit through t2, so a user who rated in the validation window counts as warm for test. Among evaluated test users (half-and-half protocol, D2.1), that gives 11,989 new (67%), 5,848 warm and 73 light. Validation is unaffected. See TROUBLESHOOTING T29.

- New items with at least 5 positives in the window (H1's item set): 688 in val, 1,810 in test.
- Split audit: 0 duplicate (user, item, timestamp) tuples and 0 repeated (user, item) pairs.
- Tag genome: covers 13,816 of 62,423 movies (22% of the catalog), but those are the popular ones. It has no timestamps and was computed on 2019-11-21, after both cutoffs (DECISIONS D1.4).

Sample mode (`--sample`, 4% of users by hash): 1,014,837 ratings with the same proportions (new users hold 86.0% of val positives and 90.0% of test positives).

Source: `reports/data_stats.json`, written by `python -m src.data.stats`.

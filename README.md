# Amazon review sentiment with PC · STAT 5293 V2

Daize Li · Fall 2026 · Revised December 16

**[Six-page final report](reports/STAT5293_V2_Daize_Li.pdf)** · [Data audit notebook](notebooks/01_data_quality.ipynb) · [Model results notebook](notebooks/02_five_categories.ipynb) · [All six models](reports/scores.csv)

The revision adds **6,908,554 PC reviews** to all 482,582 reviews in the original submission. The five-category pipeline assigns every one of the **7,391,136 reviews** to training, validation or testing. It predicts negative (1–2 stars), neutral (3) or positive (4–5) sentiment from the headline and body.

![Rating distributions and model performance](reports/figures/overview.png)

## Findings

Balanced logistic classification trained by averaged stochastic gradient descent won on validation macro F1 (0.7748). On 1,094,451 test reviews, accuracy was **90.53%** and macro F1 was **0.7712**. Neutral reviews were hardest to identify, with [F1 of 0.5062](reports/classes.csv). The original batch logistic regression was also refitted and scored 0.7535 test macro F1.

| Category | Reviews | Test reviews | Test macro F1 |
| --- | ---: | ---: | ---: |
| PC | 6,908,554 | 1,024,490 | 0.7720 |
| Digital Software | 102,084 | 15,353 | 0.7577 |
| Digital Video Games | 145,431 | 21,046 | 0.7572 |
| Gift Card | 149,086 | 20,900 | 0.7235 |
| Personal Care Appliances | 85,981 | 12,662 | 0.7445 |

PC supplies 93.5% of reviews. Giving each category equal weight yields mean macro F1 of 0.7510. Restricting the new predictions to the [original four categories](reports/comparison.csv) gives 0.7567 on 69,961 test reviews, up from 0.7317 in [the previous submission](https://github.com/Daniel0330-hub/stat5293-final-project/tree/817e0d5). Feature fitting and the selected estimator also changed, so this comparison cannot isolate the effect of adding PC.

## Data and execution

1. **AWS Academy Learner Lab** · The PC TSV matched the local file by [SHA-256](configs/sha256.txt). In us-east-1, the file was stored in S3 and registered in Athena. [The SQL appendix](appendix/athena.sql) combines it with the four existing Parquet categories in a new table, `dsoaws.stat5293_five_1216`. [Athena results](reports/athena/five_counts.csv) match independently computed local counts by category, distinct review ID within category and star rating.
2. **Local data analysis** · PyArrow processed the five original TSVs in line-aligned blocks. DuckDB computed [rating and HyperLogLog statistics](reports/audit.csv), [exact counts](reports/activity.csv), [missingness](reports/quality.csv) and [temporal trends](reports/yearly.csv). All review IDs were unique. The 193 blank bodies retained headlines and the six blank headlines retained bodies.
3. **Local training** · BLAKE2b of normalized text assigns identical text to the same split. The [split totals](reports/coverage.csv) are 5,177,779 training, 1,118,906 validation and 1,094,451 test records. Every 64th training text per block supplied 81,060 documents for vocabulary selection and the 24-component SVD basis. Smoothed IDF and classifier training used the entire training split. The models use 35,000 unigram and bigram features or their SVD projection. Ratings and categories are excluded from the predictors.
4. **Evaluation** · Validation macro F1 determines selection. The [confusion matrix](reports/matrix.csv) and [category results](reports/groups.csv) cover the held-out test split. Star language in reviews and recurring products or customers may increase scores relative to future data.

## Verify without AWS

Use Python 3.13 and uv from the repository root. GitHub Actions runs these checks on Linux. macOS may require libomp for LightGBM.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m amazon_review_sentiment.report
uv run --locked python scripts/overview.py
```

The two executed notebooks use pandas and NumPy to inspect the committed aggregates. The [tests](tests/) include a synthetic TSV block, feature weighting, model probabilities, AWS reconciliation and reconstruction of the reported metrics.

## Reproduce training

Use a clean checkout on a local machine or a sufficiently provisioned SageMaker instance. Allow at least 25 GB of free space for the source files, cached matrices and temporary files. The run used a 16 GB machine. Raw reviews, local environments, credentials and model binaries are excluded from Git.

```sh
bash scripts/download_data.sh
bash scripts/run_pipeline.sh
uv run --locked python -m amazon_review_sentiment.predict "The mouse works perfectly"
```

If Kaggle requires authentication, download the [five TSVs](configs/sha256.txt) from [Amazon US Customer Reviews](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset) into data/raw or set RAW_DIR to the TSV directory and skip the download step. The pipeline verifies checksums, reconciles cached labels and splits, and recomputes all IDF weights for verification. Metrics can vary slightly by platform.

## Repeat the AWS check

With a Learner Lab role authorized for the existing table, set ATHENA_OUTPUT to a writable S3 query-results prefix and run the following command. Athena scans incur AWS usage.

```sh
uv run --locked --extra aws python scripts/check_athena.py
```

To rebuild the table in the course environment, place the PC TSV alone under the input prefix in the appendix, supply the bucket name, select database dsoaws and use fresh destination names and an empty output prefix. The source table must contain the four original categories. For additional exploratory queries in [sql](sql/), replace TBL with the five-category table name.

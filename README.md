# Amazon review sentiment — STAT 5293 V2

Daize Li · Fall 2026

**[Read the six-page report](reports/STAT5293_V2_Daize_Li.pdf)** · [Inspect the executed notebook](notebooks/02_four_categories.ipynb) · [Model comparison](reports/scores.csv)

The AWS run used 482,582 reviews from Digital Software, Digital Video Games, Gift Card and Personal Care Appliances. All rows entered the analysis, including three with a headline but no body. The dataset is the [Amazon US Customer Reviews dataset](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset). Raw reviews, model binaries, local environments and credentials are excluded.

![Four-category results](reports/figures/overview.png)

**Selected model** · Logistic regression scored 0.7375 validation macro F1 and 0.7317 test macro F1. Of 69,961 test reviews, 61,155 were correctly classified. The neutral class had the lowest F1 (0.4281).

[Data quality](notebooks/01_data_quality.ipynb) · [Athena DDL](appendix/athena.sql) · [Full split counts](reports/coverage.csv) · [Test suite](tests/) · [Workflow](.github/workflows/ci.yml)

## Inspect without AWS
The notebook embeds aggregate tables for portability. It reads the checked-in CSVs when available, reconciles the sample counts and reconstructs performance from the confusion matrix. It runs offline with Python, pandas and NumPy. To reproduce the tests and PDF from this directory, use Python 3.13 and uv.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m amazon_review_sentiment.report
```

Linux is the CI target. A local macOS LightGBM installation may also require libomp. The test suite uses a synthetic fixture and saved aggregate outputs. No AWS account is needed for the tests.

## Reproduce on SageMaker
Use the Learner Lab role in us-east-1 with access to the dsoaws database and the project's S3 bucket. Run from the project root in a copy of the repository. A rerun writes local report files, Athena results and model binaries and incurs normal AWS resource usage.

```sh
export REVIEW_BUCKET="s3://YOUR-WRITABLE-BUCKET/"
bash scripts/run_pipeline.sh
uv run --locked python -m amazon_review_sentiment.predict "Simple to install and works well"
```

The default run uses the verified Parquet table named in reports/table.txt. If recreating it in another lab, set REVIEW_BUCKET to your writable S3 URI and run the command below. The TSV table must have the 15 fields listed in reports/source.sql. The project checks the live category inventory before writing a new, unique prefix. If only the original game and gift card categories are present, put the two supplemental, uncompressed TSV files in data/raw. No TSV is appended when its category already exists.

```sh
REBUILD_PARQUET=1 bash scripts/run_pipeline.sh
```

The pipeline reads 25,000 rows per conversion batch and 5,000 per modeling batch. It uses a text-grouped 70/15/15 hash split. Repeated text remains in one partition. During the audit, compact model inputs are written in batches to temporary Parquet files. Only after the audit are they loaded for training. The original SageMaker run compared three classifiers and then two additional candidates. This package consolidates both passes and ranks all five by validation macro F1. Only load joblib models that you created yourself.

## Evidence and scope
- Parts I–II use pyproject.toml, uv.lock, configs/, reports/source.sql and src/amazon_review_sentiment/cloud.py.
- Part III uses sql/ and the activity, quality, verified, lengths, yearly and audit CSVs. The earlier Athena exports in reports/athena/ are preserved as reference. Their temporal table excludes three blank bodies. Use reports/yearly.csv for the full population. Python HLL++ and Athena approximate counts can differ.
- Parts IV–VI use sample.py, preprocess.py, train.py, evaluate.py, predict.py and the split, coverage, scores, groups, classes and matrix CSVs.
- Parts VII–IX use tests/, scripts/run_pipeline.sh, Makefile and .github/workflows/ci.yml. CI runs on push and pull requests. The report interprets this fixed dataset and model comparison. Review its text if changing the data or settings.

The AWS CSV values were transcribed from the executed SageMaker outputs and checked against totals. The review notebook was rebuilt from these aggregates. Optional DistilBERT, online SGD, an API endpoint and MLflow are outside this run.

test:
	uv run --locked pytest -q
report:
	uv run --locked python -m amazon_review_sentiment.report
	uv run --locked python scripts/overview.py
train:
	bash scripts/run_pipeline.sh

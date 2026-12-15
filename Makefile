.PHONY: setup test run report
setup:
	uv sync --locked --extra aws
test:
	uv run --locked pytest -q
run:
	bash scripts/run_pipeline.sh
report:
	uv run --locked python -m amazon_review_sentiment.report

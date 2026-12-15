#!/usr/bin/env bash
# Optional local review of the TSV source. Cloud training streams from Athena.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TSV_PREFIX:?Set TSV_PREFIX to the S3 source prefix ending in /}"
mkdir -p data/raw
aws s3 cp "$TSV_PREFIX" data/raw/ --recursive --exclude '*' \
  --include 'amazon_reviews_us_Digital_Software_v1_00.tsv' \
  --include 'amazon_reviews_us_Digital_Video_Games_v1_00.tsv' \
  --include 'amazon_reviews_us_Gift_Card_v1_00.tsv' \
  --include 'amazon_reviews_us_Personal_Care_Appliances_v1_00.tsv'

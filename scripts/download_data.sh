#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${RAW_DIR:-data/raw}
mkdir -p "$dest"
while IFS= read -r category || [[ -n "$category" ]]; do
    file="amazon_reviews_us_${category// /_}_v1_00.tsv"
    if [[ ! -f "$dest/$file" ]]; then
        curl -fL --retry 3 "https://www.kaggle.com/api/v1/datasets/download/cynthiarempel/amazon-us-customer-reviews-dataset/$file" -o "$dest/$file.zip"
        unzip -n "$dest/$file.zip" "$file" -d "$dest"
    fi
done < configs/categories.txt

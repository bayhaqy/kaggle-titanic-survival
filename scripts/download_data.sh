#!/usr/bin/env bash
# Download Titanic competition data with your own Kaggle account.
# Requires the Kaggle CLI and ~/.kaggle/kaggle.json (never commit that file).
set -euo pipefail
mkdir -p data
kaggle competitions download -c titanic -p data
cd data && unzip -o titanic.zip && cd ..
echo "Data ready in ./data (train.csv, test.csv). Do not redistribute."

#!/usr/bin/env bash
# Download closing odds and results from football-data.co.uk as data/LEAGUE-SEASON.csv.
set -euo pipefail
mkdir -p data
for season in 1920 2021 2122 2223 2324 2425 2526; do
  for league in E0 SP1 I1 D1 F1; do
    curl --fail --silent --show-error --retry 3 --output "data/${league}-${season}.csv" \
      "https://www.football-data.co.uk/mmz4281/${season}/${league}.csv"
  done
done
sha256sum data/*.csv

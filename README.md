# Probabilistic Forecast Aggregation Pipeline (HFC)

This repository contains a single Python script that aggregates and evaluates
probabilistic forecasts using data from the Hybrid Forecasting Competition (HFC).

The script aligns individual forecasts by question and day, computes multiple
crowd-level aggregation rules, evaluates them using proper scoring rules, and
applies an extended aggregation procedure using only information available
prior to outcome resolution.

## Data

Download the following CSV files from the HFC Harvard Dataverse:

https://dataverse.harvard.edu/dataverse/hfc

Place the files in a directory called `data/` in the repository root:

- rct-a-prediction-sets.csv
- rct-a-daily-forecasts.csv
- rct-a-questions-answers.csv

## Requirements

- Python 3.9 or newer
- numpy
- pandas

## How to run

1. Install dependencies:

```bash
pip install -r requirements.txt

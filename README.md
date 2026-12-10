# Big Data Analytics

Coursework analyses and visualizations for the LD7186 Big Data Analytics assignment.

## Project contents

- `task1_eda.py` — exploratory analysis of the Facebook stock history dataset.
- `task3_analysis.py` — stock data preprocessing, statistical analysis, and hypothesis testing.
- `analyze_air_traffic.py` — European airport passenger traffic analysis.
- `FB_stock_history.csv`, `European_Airport_Traffic.csv`, and `Health_and_Lifestyle.csv` — input datasets.
- `output/images/` — generated figures and collected screenshots.
- `figures/` and `task3_outputs/` — analysis CSV outputs.

## Setup

Use Python 3.9 or newer. From the project root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the analyses

Run each script from the project root so it can find the CSV files:

```bash
python task1_eda.py
python task3_analysis.py
python analyze_air_traffic.py
```

The stock analysis scripts print their findings in the terminal. `task1_eda.py` also opens plots interactively. Saved figures go to `output/images/`; the analyses' generated CSV files are saved in `figures/` or `task3_outputs/`.

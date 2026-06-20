# ML Pipeline Monitoring Dashboard

A Streamlit dashboard for monitoring and analyzing an industrial computer vision pipeline in near real-time. It provides two complementary views: a **quality inspection** tab that parses pipeline logs and visualizes defect detection results, and a **SKU classification** tab that loads daily CSV outputs and measures model accuracy against a ground-truth reference.

This dashboard is the observability layer for the [Dagster pipeline](../dagster-ml-pipeline-public/) and [AI Services API](../fastapi-cv-services-public/) in this portfolio.

## Features

### Quality Inspection tab
- Timeline of pipeline operations parsed from structured log files
- Defect type breakdown (Amassados, Riscos, etc.) by product type
- Quality classification distribution: BOM / MEDIO / RUIM
- Per-interaction image viewer with bounding-box overlays and defect detail tables
- Summary metrics: total interactions processed, defect rates, quality pass rate

### SKU Classification tab
- Date selector for browsing daily pipeline output CSVs
- Super-class distribution chart
- Brand and product type accuracy vs ground truth
- Per-interaction drill-down: predicted vs ground-truth values side by side
- Filter by super-class, date, or product type

## Tech Stack

- **UI:** Streamlit
- **Charts:** Plotly (bar, pie, timeline)
- **Data:** Pandas
- **Source data:** CSV files produced by the Dagster pipeline + a structured pipeline log

## Project Structure

```
app/
├── dashboard.py       # Streamlit entry point — page layout and tab routing
├── base.py            # PipelineLog, QualityResult, log parsing utilities
├── base_sku.py        # SKU CSV loading, accuracy metrics, filter helpers
├── base_quality.py    # Quality CSV loading, defect stats, quality trend helpers
└── config.py          # Environment variable loading (paths)
ground_truth.csv       # Sample ground-truth data (synthetic — replace with your own)
requirements.txt
```

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate    # macOS / Linux
.venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 2. Configure paths

```bash
cp .env.example .env
```

Edit `.env` with the paths to your pipeline output:

| Variable | Description | Example |
|---|---|---|
| `DATA_BASE_PATH` | Root folder with date-named subdirectories (SKU CSVs + images) | `/path/to/data/` |
| `GROUND_TRUTH_CSV` | CSV file with ground-truth SKU labels | `/path/to/ground_truth.csv` |
| `LOG_FILE_PATH` | Pipeline log file produced by the Dagster pipeline | `/path/to/pipeline.log` |
| `INTERACTION_DATA_DIR` | Subdirectory name for processed interaction CSVs | `interaction_complete_data` |

### 3. Run

```bash
streamlit run app/dashboard.py
```

The app opens at `http://localhost:8501`.

## Data layout

The dashboard reads the output produced by the Dagster pipeline. `DATA_BASE_PATH` should contain date-named subdirectories:

```
DATA_BASE_PATH/
└── 2026-05-20/
    ├── 2026-05-20_sku_result.csv      # SKU classification results
    ├── 2026-05-20_quality_result.csv  # Quality evaluation results
    └── <interaction_id>/
        └── <image_file>.jpg
```

A `ground_truth.csv` file with the following columns is expected for the SKU accuracy view:

```
ID_INTERACAO, SKU, TIPO_PRODUTO, MARCA, COR, VOLTAGEM, ...
```

A synthetic sample file is included at `ground_truth.csv` to demonstrate the expected format.

## Development

```bash
# Lint
pip install ruff
ruff check app/

# Tests
pip install pytest
pytest tests/
```

## Known limitations

- `get_all_predictions` in `base.py` uses `eval()` on log content — replace with `ast.literal_eval()` before deploying in a shared environment.
- The quality trend chart requires at least two days of data to render meaningfully.
- Large log files (> 100k lines) may cause noticeable cold-start delay on the first `st.cache_data` call.

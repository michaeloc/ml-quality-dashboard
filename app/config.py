import os
from dotenv import load_dotenv

load_dotenv()

# Path to the pipeline execution log
PIPELINE_LOG_FILE: str = os.getenv("PIPELINE_LOG_FILE", "pipeline.log")

# Directory that holds per-interaction processed CSV files
INTERACTION_PROCESSED_DATA_DIR: str = os.getenv("INTERACTION_PROCESSED_DATA_DIR", "interaction_complete_data")

# Root folder for date-organised SKU classification output (must end with /)
DATA_BASE_PATH: str = os.getenv("DATA_BASE_PATH", "./data/")

# CSV file used as ground truth for SKU accuracy evaluation
GROUND_TRUTH_CSV: str = os.getenv("GROUND_TRUTH_CSV", "ground_truth.csv")

# Prefix that date-named sub-folders must start with (e.g. "2026")
DATE_FOLDER_PREFIX: str = os.getenv("DATE_FOLDER_PREFIX", "2026")

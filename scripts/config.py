# pathlib.Path gives OS-independent file paths.
from pathlib import Path


# Project root = the folder above this scripts folder, so every path below is relative to the project and works on any machine.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Where the raw CICIDS2017 CSV files are expected to sit.
RAW_DIR = PROJECT_ROOT / "data" / "raw"
# Where cleaned datasets (parquet files) are written.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
# Parent folder for everything the experiments produce.
OUTPUT_DIR = PROJECT_ROOT / "outputs"
# Audit files (cleaning logs, constant-column list) go here.
AUDIT_DIR = OUTPUT_DIR / "audit"
# Saved train/test split indices go here so splits can be reproduced.
SPLITS_DIR = OUTPUT_DIR / "splits"
# Saved feature rankings from each selection method go here.
RANKINGS_DIR = OUTPUT_DIR / "rankings"
# Stability results (how much the selected features change between splits) go here.
STABILITY_DIR = OUTPUT_DIR / "stability"
# Model evaluation tables go here.
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
# Figures for the thesis go here.
FIGURES_DIR = OUTPUT_DIR / "figures"

# File name of the Wednesday CICIDS2017 CSV, the main analysis file per the comments below.
WEDNESDAY_FILE = "Wednesday-workingHours.pcap_ISCX.csv"
# The three Friday CSV files (morning, DDoS afternoon, PortScan afternoon), keyed by a short name.
FRIDAY_FILES = {
    "friday_morning": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "friday_ddos": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "friday_portscan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
}

# The 20 inner-split seeds, 42 to 61; each seed gives one random split and so one feature ranking per method.
SEEDS = list(range(42, 62))
# Fraction of rows held out as the test set (20%).
TEST_SIZE = 0.20
# Fixed seed for the outer train/test split so the test set never changes between runs.
OUTER_TEST_SEED = 2026
# Fraction of the training part kept aside as inner validation data (20%).
INNER_VALIDATION_SIZE = 0.20
# Default number of top-ranked features to keep (k = 20).
TOP_K = 20
# Rows sampled for the Mutual Information calculation (100,000), to keep it fast.
MI_SAMPLE_SIZE = 100_000
# Rows in the validation sample used by permutation importance (20,000), to keep it fast.
PERMUTATION_VALIDATION_SIZE = 20_000
# Times each feature is shuffled in permutation importance (5), averaged to reduce noise.
PERMUTATION_REPEATS = 5
# Number of trees in the Random Forest used for selection (50), a speed/quality trade-off.
RANDOM_FOREST_TREES = 50

# The supplied 79-column MachineLearningCSV files already omit the other
# identity/time fields. Destination Port is excluded from the main analysis
# because it is strongly associated with Wednesday's attack labels.
# Columns removed before modelling: Destination Port (it is strongly tied to Wednesday's attack labels, so it would act as a shortcut) and the Label itself (the target, not a feature).
EXCLUDE_COLUMNS = ["Destination Port", "Label"]
# Fwd Header Length.1 is an exact duplicate of another column, so it is dropped.
DUPLICATE_COLUMNS = ["Fwd Header Length.1"]

# This list is populated by 01_clean_data.py from cleaned Wednesday data and
# then reused unchanged for every Friday file.
# Location of the JSON list of constant columns, learned on cleaned Wednesday data and reused unchanged on the Friday files.
CONSTANT_COLUMNS_FILE = AUDIT_DIR / "constant_columns.json"

# Create each output folder if missing.
for directory in [
    RAW_DIR,
    PROCESSED_DIR,
    AUDIT_DIR,
    SPLITS_DIR,
    RANKINGS_DIR,
    STABILITY_DIR,
    EVALUATION_DIR,
    FIGURES_DIR,
]:
    # parents=True builds missing parent folders; exist_ok=True means no error if it already exists.
    directory.mkdir(parents=True, exist_ok=True)

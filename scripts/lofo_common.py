"""Shared settings and helpers for the leave-one-attack-family-out (LOFO) scripts 29-31.

THE DESIGN CONSTANTS BELOW ARE PROVISIONAL UNTIL THE TIMING PILOT.
After the pilot they are frozen: nothing here may be changed after the
hidden-family results have been looked at.  The pilot (see script 29 --pilot and
script 30 --pilot) is used only to check that the code runs and to measure time.
"""
# json is used to save and load the small fold-description files.
import json

# numpy handles the row-index arrays and random draws.
import numpy as np
# pandas holds the flow table.
import pandas as pd

# Project paths and settings from config.py.
import config

# ----------------------------------------------------------------- design constants
# Folder where all leave-one-family-out (LOFO) outputs are written.
LOFO_DIR = config.OUTPUT_DIR / "lofo"
# The cleaned all-days dataset with a family column, produced by script 28.
DATA_FILE = config.PROCESSED_DIR / "all_days_family_clean.parquet"

# One round per family.  Fixed order: the position is used to seed random subsets.
# The five attack families that take turns as the hidden family; the order is fixed because a family's position seeds its random draws.
FAMILIES = ["flooding", "portscan", "bot", "patator", "web_attack"]
# Families too small to be hidden or to train on; left out of every round.
# Families too small to hide or train on; they are removed from every round.
EXCLUDED_FAMILIES = ["heartbleed", "infiltration"]
# A family needs at least 1,500 flows to be used as a hidden family.
MIN_HIDDEN_FLOWS = 1500            # a family below this is skipped as a hidden family

# Non-feature columns (target, family, raw label, source file, original row number); everything else is a model feature.
META_COLUMNS = ["target", "family", "raw_label", "source_file", "orig_row"]

# Splitting.  Rows are split in contiguous blocks of orig_row (a proxy for time order).
# Flows per block when splitting; splitting in contiguous blocks keeps neighbouring flows together (orig_row is a proxy for time order).
BLOCK_SIZE = 1000                  # flows per block
# About 20% of blocks, per file and family, go to the test side.
TEST_BLOCK_SHARE = 0.20            # share of blocks (per file and family) that go to the test side
# Fixed seed so the block split is reproducible.
SPLIT_SEED = 2026

# Bias controls.
# Cap on training flows from each seen attack family (60,000), chosen from the script 28 counts.
TRAIN_CAP_PER_ATTACK_FAMILY = 60_000   # fixed from the script-28 counts (2026-10-11)
# When True, benign training rows are matched to attack training rows (1:1 balance).
BALANCE_TRAINING = True               # benign training rows = attack training rows (1:1)
# Upper limit on benign training/selection flows per round (150,000).
DEV_BENIGN = 150_000                   # benign training/selection flows per round (attack share 32-46%)
# Upper limit on the benign test set (200,000), shared by every round.
BENIGN_TEST_CAP = 200_000              # one common benign test set for every round
# Upper limit on test flows per seen family (20,000), used as a control.
SEEN_TEST_CAP = 20_000                 # seen-family test flows per family (control)

# Selection (same procedure and repetitions as Chapter 3).
# The 20 inner-split seeds, 42 to 61, as in the earlier experiment.
INNER_SEEDS = list(range(42, 62))      # 20 inner splits (as experiment 1)
# Feature-subset sizes (k) at which selection stability is measured.
STABILITY_K = [5, 10, 15, 20, 30, 40, 50]
# Feature counts the RFE method steps down through, from 60 to 5 in steps of 5.
RFE_SCHEDULE = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
# Maps each method's display name to its short file-name key.
METHODS = {
    "Mutual Information": "mutual_information",
    "Permutation importance": "permutation_importance",
    "Gini importance": "gini_importance",
    "RFE (Random Forest)": "rfe_random_forest",
}

# Evaluation settings follow.
# Evaluation.
# Feature-subset sizes (k) at which models are evaluated.
K_EVAL = [5, 10, 15, 20, 30, 40, 50]   # all sizes (as experiment 1)
# Five model seeds, so each result is averaged over model randomness.
MODEL_SEEDS = [2026, 2027, 2028, 2029, 2030]   # as experiment 1
# Number of random feature subsets drawn per k and round, used as a baseline; each draw is trained with every model seed.
RANDOM_DRAWS = 10                      # random subsets per k and round; every draw is trained with every model seed (as experiment 1)
# Base number added to build the seeds of the random-subset draws.
RANDOM_SEED_BASE = 777_000
# Display name for the model that uses all features.
FULL_NAME = "Full-feature baseline"


# ----------------------------------------------------------------- data
# Loads the cleaned dataset; path and columns can be overridden by the caller.
def load_data(path=None, columns=None):
    # Use the default data file when no path is given.
    path = path or DATA_FILE
    # Prefer the parquet file if it exists.
    if path.exists():
        # Read parquet, optionally only the requested columns (faster and lighter).
        return pd.read_parquet(path, columns=columns)
    # Otherwise look for a gzip CSV with the same base name.
    alt = path.with_suffix(".csv.gz")
    # If the gzip CSV exists, use it.
    if alt.exists():
        # Read the compressed CSV.
        df = pd.read_csv(alt, compression="gzip")
        # Return only the requested columns if any, otherwise all.
        return df[columns] if columns else df
    # Neither file exists, so stop with a message pointing to script 28.
    raise FileNotFoundError(f"{path} not found. Run 28_clean_all_days_with_families.py first.")


# Returns the model feature columns.
def feature_columns(data):
    # Every column that is not a metadata column is a feature.
    return [c for c in data.columns if c not in META_COLUMNS]


# Marks which flows belong to test blocks.
def assign_test_blocks(data):
    """Boolean array: True where the flow lies in a test block.

    Blocks are BLOCK_SIZE consecutive flows of one raw file.  Within each
    (file, family) group about TEST_BLOCK_SHARE of the blocks (at least one, if the
    group has two or more) are test blocks.  The assignment does not depend on the
    hidden family, so every round shares the same benign test blocks.
    """
    # Random generator with a fixed seed so the block choice is reproducible.
    rng = np.random.default_rng(SPLIT_SEED)
    # Start with every flow marked as not-test.
    is_test = np.zeros(len(data), dtype=bool)
    # Block number of each flow: original row number integer-divided by the block size.
    block = (data["orig_row"].to_numpy() // BLOCK_SIZE).astype(np.int64)
    # Key combining source file and family, so blocks are chosen separately inside each file/family group.
    keys = data["source_file"].astype(str) + "|" + data["family"].astype(str)
    # Loop over groups in sorted order so the random draws are the same every run.
    for key in sorted(keys.unique()):
        # Positions of the flows belonging to this group.
        rows = np.flatnonzero((keys == key).to_numpy())
        # The distinct block numbers present in this group.
        blocks = np.unique(block[rows])
        # A group with fewer than two blocks cannot be split into train and test blocks.
        if len(blocks) < 2:
            # Leave such a group entirely on the training side.
            continue
        # Number of test blocks: 20% of the blocks, rounded, at least one.
        n_test = max(1, int(round(TEST_BLOCK_SHARE * len(blocks))))
        # Randomly pick which blocks become test blocks, without repeats.
        chosen = rng.choice(blocks, size=n_test, replace=False)
        # Mark flows in the chosen blocks as test.
        is_test[rows] = np.isin(block[rows], chosen)
    # Return the test-flag array.
    return is_test


# Randomly caps a set of row positions at a maximum size.
def _cap(rows, cap, rng):
    # Ensure rows is a numpy array.
    rows = np.asarray(rows)
    # If already within the cap, keep everything.
    if len(rows) <= cap:
        # Return all of them in sorted order.
        return np.sort(rows)
    # Otherwise draw cap rows without replacement, sorted.
    return np.sort(rng.choice(rows, size=cap, replace=False))


# Lists the families that have enough flows to be hidden.
def eligible_hidden_families(data):
    # Number of flows per family in the data.
    counts = data["family"].value_counts()
    # Keep families, in the fixed order, with at least MIN_HIDDEN_FLOWS flows (0 if absent).
    return [f for f in FAMILIES if counts.get(f, 0) >= MIN_HIDDEN_FLOWS]


# Builds the row-position sets (train/selection, tests, hidden) for one round.
def build_fold(data, hidden, is_test):
    """Row positions (into data) for one round.  Deterministic."""
    # Family label of every flow as an array.
    fam = data["family"].to_numpy()
    # Mask of benign flows.
    benign = fam == "benign"
    # Mask of flows whose family is not excluded.
    in_play = ~np.isin(fam, EXCLUDED_FAMILIES)
    # Generator for the benign test draw; fixed seed gives the same benign test set in every round.
    rng_b = np.random.default_rng(SPLIT_SEED + 1)           # common benign test, same in every round
    # Benign test flows: benign rows in test blocks, capped at the benign test cap.
    benign_test = _cap(np.flatnonzero(benign & is_test), BENIGN_TEST_CAP, rng_b)

    # Generator for this round's other draws; seed depends on the hidden family's position in FAMILIES.
    rng = np.random.default_rng(SPLIT_SEED + 2 + FAMILIES.index(hidden))
    # Containers for training parts, their counts, and per-family seen-test rows.
    dev_parts, dev_counts, seen_test = [], {}, {}
    # Seen families: every family except the hidden one that actually appears in the data.
    seen = [f for f in FAMILIES if f != hidden and (fam == f).any()]
    # Loop over each seen family.
    for f in seen:
        # Training candidates: this family, in play, and not in a test block.
        rows = np.flatnonzero((fam == f) & in_play & ~is_test)
        # Cap the family's training rows at the per-family limit.
        part = _cap(rows, TRAIN_CAP_PER_ATTACK_FAMILY, rng)
        # Keep this family's training part.
        dev_parts.append(part)
        # Record how many rows were taken.
        dev_counts[f] = len(part)
        # Seen-family test rows (control): this family in test blocks, capped.
        seen_test[f] = _cap(np.flatnonzero((fam == f) & is_test), SEEN_TEST_CAP, rng)
    # 1:1 training balance: benign rows = attack rows in this round (never more than DEV_BENIGN)
    # Total attack training rows in this round.
    n_attack = int(sum(len(p) for p in dev_parts))
    # Benign count: matched to the attack count (1:1) but never above the benign limit; if balancing is off use the benign limit.
    n_benign = min(n_attack, DEV_BENIGN) if BALANCE_TRAINING else DEV_BENIGN
    # Draw the benign training rows from benign flows outside test blocks.
    benign_dev = _cap(np.flatnonzero(benign & ~is_test), n_benign, rng)
    # Put the benign rows first in the list of training parts.
    dev_parts.insert(0, benign_dev)
    # Add the benign count at the front of the count dictionary.
    dev_counts = {"benign": len(benign_dev), **dev_counts}
    # Join all parts into one sorted array of training/selection rows.
    dev = np.sort(np.concatenate(dev_parts))
    # All flows of the hidden family; they are used only for testing.
    hidden_rows = np.flatnonzero(fam == hidden)
    # Safety check: no hidden-family row is in the training set.
    assert not np.isin(hidden_rows, dev).any()
    # Safety check: no benign test row is in the training set.
    assert not np.isin(benign_test, dev).any()
    # Check each seen-family test set too.
    for rows in seen_test.values():
        # Safety check: no seen-family test row is in the training set.
        assert not np.isin(rows, dev).any()
    # Return the fold as a dictionary of row-position arrays and counts.
    return dict(dev=dev, benign_test=benign_test, hidden=hidden_rows, seen_test=seen_test,
                seen_families=seen, dev_counts=dev_counts)


# Saves one round's fold to disk.
def save_fold(hidden, fold, out_dir):
    # Create the output folder if missing.
    out_dir.mkdir(parents=True, exist_ok=True)
    # Collect the main index arrays to save.
    arrays = {"dev": fold["dev"], "benign_test": fold["benign_test"], "hidden": fold["hidden"]}
    # Loop over the seen-family test sets.
    for f, rows in fold["seen_test"].items():
        # Store each under a key named seen_<family>.
        arrays[f"seen_{f}"] = rows
    # Write all arrays to one compressed file.
    np.savez_compressed(out_dir / "fold_indices.npz", **arrays)
    # Build a summary dictionary of the fold with sizes as plain integers.
    meta = dict(hidden_family=hidden, seen_families=fold["seen_families"],
                dev_rows=int(len(fold["dev"])), dev_counts={k: int(v) for k, v in fold["dev_counts"].items()},
                benign_test_rows=int(len(fold["benign_test"])), hidden_rows=int(len(fold["hidden"])),
                seen_test_rows={f: int(len(r)) for f, r in fold["seen_test"].items()})
    # Write the summary as readable JSON.
    (out_dir / "fold_meta.json").write_text(json.dumps(meta, indent=2))
    # Return the summary.
    return meta


# Loads a saved fold and its summary.
def load_fold(out_dir):
    # Open the saved index arrays.
    z = np.load(out_dir / "fold_indices.npz")
    # Read the summary JSON.
    meta = json.loads((out_dir / "fold_meta.json").read_text())
    # Rebuild the fold dictionary from the saved arrays.
    return dict(dev=z["dev"], benign_test=z["benign_test"], hidden=z["hidden"],
                seen_test={f: z[f"seen_{f}"] for f in meta["seen_families"]}), meta


# Converts a table to Markdown text.
def md_table(df):
    # Column names as strings.
    cols = [str(c) for c in df.columns]
    # Header row and the separator row.
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    # Loop over the rows of the table.
    for _, r in df.iterrows():
        # Add one Markdown line per row.
        lines.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    # Join all lines with newlines and return.
    return "\n".join(lines)

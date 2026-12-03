# Data

The dataset is **CICIDS2017** (Canadian Institute for Cybersecurity, University of New Brunswick), which is not redistributed here because of its size (about 1.1 GB raw).

1. Download the CSV files from the CIC dataset page: https://www.unb.ca/cic/datasets/ids-2017.html (the archive **MachineLearningCSV.zip**; the other archive, GeneratedLabelledFlows.zip, is not used).
2. Put the eight day files in `data/raw/`.
3. Run `python scripts/01_clean_data.py --include-friday` and `python scripts/28_clean_all_days_with_families.py` to create `data/processed/`.

The saved results of every experiment are already in `outputs/`, so the figures and tables can be redrawn without the data (see `FIGURES.md`).

Please cite the dataset paper: Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. *Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)*, 108-116.

## Running the code

These instructions create an isolated Python environment, install dependencies, and run preprocessing and the model scripts. When opening the repository, first change directory into the inner project folder before running any commands:

```bash
# from the repository root
cd 4al3_final_project
```

OPTIONAL:
Place the raw dataset CSV from https://data.mendeley.com/datasets/zhj366m53p/2/files/57c2ed32-a9b6-4af8-9510-9b064625d5d7 in this inner folder (not the repo root) with the exact filename:

  synthetic_mobile_money_transaction_dataset.csv

(This step is optional because we already provide the processed data)

All commands below assume you are inside the inner `4al3_final_project` folder.

1) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

2) Install required packages

```bash
pip install -r requirements.txt
```

3) OPTIONAL - Preprocess raw data (to duplicate our results using our processed dataset please skip this step)

This script reads `synthetic_mobile_money_transaction_dataset.csv` from the current folder and writes processed CSVs into `processed_data/` in the same folder.

```bash
python3 4al3_final_project.py
```

4) Run modeling scripts (they read from `processed_data/` in the inner folder)

If `processed_data/` already contains `X_train.csv`, `X_test.csv`, `y_train.csv`, and `y_test.csv`, run:

```bash
python3 baseline_models.py
python3 advanced_models.py
```

Notes:
- For XGBoost to work you may also need the OpenMP runtime (libomp) on macOS or the proper runtime on Windows:
  - macOS: install OpenMP via Homebrew and then reinstall the Python packages:
    ```bash
    brew install libomp
    # inside your venv
    pip uninstall -y xgboost
    pip install --no-cache-dir --force-reinstall xgboost
    ```
  - Windows: prebuilt wheels often require the Visual C++ runtime / OpenMP support. A simpler cross-platform option is to use conda:
    ```bash
    conda create -n fraud python=3.11
    conda activate fraud
    conda install -c conda-forge xgboost
    ```

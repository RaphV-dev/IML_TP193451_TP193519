# IML_TP193451_TP193519

Used-car market value prediction (regression on `current_market_price`).

## Repository layout

| Path | Content |
|---|---|
| `notebooks/` | One Jupyter notebook per pipeline step (01 → 08) |
| `data/` | Local data (generated files are git-ignored) |
| `config/columns.json` | Shared decisions: target, dropped columns, feature types, split and preprocessing records (created by notebook 01, completed by notebooks 03, 04 and 05) |
| `report/tables`, `report/figures` | Tables and figures exported by the notebooks (the file prefix is the step number) |
| `models/` | Local model files (`*.joblib` are git-ignored) and the Test predictions of Step 08 |

## Dataset

Origin: *Cars Dataset (2026)* by `datascikhan` on Kaggle:
https://www.kaggle.com/datasets/datascikhan/cars-dataset/data

Notebook 01 downloads a copy hosted on Hugging Face (semicolon-separated CSV, ~100 000 rows x 437 columns):
https://huggingface.co/datasets/WarP03/cars_dataset/resolve/main/cars_dataset.csv

```python
pd.read_csv(url, sep=";", low_memory=False)
```

A local copy can be placed in `data/cars_dataset.csv` (git-ignored).

## Pipeline

1. Problem + Dataset -> `notebooks/01_problem_and_dataset.ipynb`
2. Data Understanding -> `notebooks/02_data_understanding.ipynb`
3. Data Cleaning -> `notebooks/03_data_cleaning.ipynb`
4. Data Split (80 / 20) -> `notebooks/04_data_split.ipynb`
5. Data Preprocessing -> `notebooks/05_data_preprocessing.ipynb`
6. ML Model Building (base models) -> `notebooks/06_model_building.ipynb`
7. Hyperparameter Tuning -> `notebooks/07_hyperparameter_tuning.ipynb`
8. Final Evaluation on the Test Set (MAE, RMSE, R², RMSE_log) -> `notebooks/08_final_evaluation.ipynb`

## Running the notebooks

- **Run them in order, 01 → 08.** Each step writes files used by the next ones, including `config/columns.json`. Running one notebook alone, out of order, can fail: for example notebook 02 expects the configuration written by notebook 01, before notebook 03 updates it. Running notebook 01 again rewrites the configuration file from scratch, so notebooks 03, 04 and 05 must then be run again.
- **Heavy cells.** Notebooks 06 and 07 contain the model fits and hyperparameter searches (several tens of minutes on a laptop CPU). Their outputs are kept in the notebooks; they do not need to be re-executed to read the results.
- **Step 08.** The two final models are refitted only if `RUN_MLP_FIT` / `RUN_RF_FIT` are set to `True` in the setup cell (measured: about 3 minutes for the MLP and 70 minutes for the Random Forest). Otherwise the notebook loads the saved models from `models/`, which are not versioned (`*.joblib`): the fits must be run once to create them.
- **Test Set.** The Test Set is created in Step 04, transformed in Step 05 and used for evaluation only in Step 08.

## Setup

```bash
pip install -r requirements.txt
```

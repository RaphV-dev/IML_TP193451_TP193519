# IML_TP193451_TP193519

Used-car market value prediction (regression on `current_market_price`).

## Repository layout

| Path | Content |
|---|---|
| `notebooks/` | One Jupyter notebook per pipeline step (01 → 08) |
| `data/` | Local data (generated files are git-ignored) |
| `config/columns.json` | Shared decisions: target, dropped columns, feature types (created by notebook 01) |

## Dataset

Hosted on Hugging Face (semicolon-separated CSV, ~100 000 rows x 437 columns):
https://huggingface.co/datasets/WarP03/cars_dataset/resolve/main/cars_dataset.csv

```python
pd.read_csv(url, sep=";", low_memory=False)
```

## Pipeline

1. Problem + Dataset  -> `notebooks/01_problem_and_dataset.ipynb`
2. Data Understanding
3. Data Cleaning
4. Data Split (80 / 20)
5. Data Preprocessing
6. ML Model Building (base models)
7. Hyperparameter Tuning -> Tuned Model
8. Evaluation (MSE, RMSE, MAE)

## Setup

```bash
pip install -r requirements.txt
```

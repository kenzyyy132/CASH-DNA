# CASH DNA
### Explainable Banknote Authentication Using Machine Learning

[Read the executed notebook](notebooks/CASH_DNA.ipynb) · [Open in Colab](https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA.ipynb) · [Final report](docs/FINAL_REPORT.md) · [Checklist](docs/REQUIREMENTS_CHECKLIST.md)

Can statistical summaries of a specimen image distinguish two categories? This educational lab compares KNN, Decision Tree and Random Forest with majority voting on UCI data. The interface accepts four extracted measurements. It cannot inspect a photograph or certify a banknote.

**Selected on development data** · three uniform neighbours, standardised original inputs, mean five-fold accuracy 99.81%. The locked model classified 270 of 270 test vectors correctly. It missed two out-of-fold development examples. These findings apply to this dataset and split.

## Run locally

Use Python 3.12 in a fresh virtual environment. From this directory on Windows run the following in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m streamlit run app.py
```

On Linux or macOS replace `.venv\Scripts\python` with `.venv/bin/python`. Use only trusted joblib artifacts. The app reads the bundled results without training. Enter four finite values or select a UCI row. A range warning indicates possible extrapolation. The notebook view displays stored output. Streamlit's code toolbar copies a cell.

## Reproduce

Open the notebook using the environment above in Jupyter, or follow the [Colab handover](docs/COLAB_HANDOVER.md). Run from top to bottom. The code checks the file hash, partitions distinct inputs with seed 42, learns preprocessing within development folds and saves the locked pipeline. Running again replaces results. The GitHub verification workflow can also be started manually from Actions. The entry point for later Streamlit hosting is app.py with Python 3.12. No deployment has been made.

## Evidence map

- [Data dictionary](docs/DATA_DICTIONARY.md) and [source records](data/data_banknote_authentication.txt)
- [Development comparison](results/comparison.csv), [folds](results/folds.csv), [feature experiment](results/features.csv) and [test predictions](results/predictions.csv)
- [Study notes](docs/STUDY_NOTES.md), [oral questions](docs/DISCUSSION_QUESTIONS.md) and [short demo](docs/CASH_DNA_demo.mp4) and [demo notes](docs/DEMO_RECORDING.md)

## Attribution

Volker Lohweg (2012). [Banknote Authentication](https://doi.org/10.24432/C55P57). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original file is unchanged. Derived analyses exclude identical repeat records. UCI identifies genuine and forged specimens but supplies no explicit mapping for 0 and 1. All displays preserve the numerical codes.

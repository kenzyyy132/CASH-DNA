# CASH DNA

<!-- academic-cover -->
### Explainable Banknote Authentication Using Machine Learning

**Egyptian Chinese University (ECU) · Machine Learning**

**Prepared by**<br>
Kenzy Amir Mahmoud<br>
Mohammad Mostafa Shalaby

**Supervised by**<br>
Dr. Noha Yehia — Course Instructor<br>
Eng. Doha Khaled — Teaching Assistant
<!-- /academic-cover -->

[Open CASH DNA](https://cash-dna.streamlit.app/) · [Submission guide](docs/SUBMISSION.md) · [Original artwork](assets/visuals/README.md)

[Read the executed notebook](notebooks/CASH_DNA.ipynb) · [Open in Colab](https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA.ipynb) · [Final report](docs/FINAL_REPORT.md) · [Checklist](docs/REQUIREMENTS_CHECKLIST.md)

Can statistical summaries of a specimen image distinguish two categories? This educational lab compares KNN, Decision Tree and Random Forest with majority voting on UCI data. The interface accepts four extracted measurements. It cannot inspect a photograph or certify a banknote.

**Selected on development data** · three uniform neighbours, standardised original inputs, mean five-fold accuracy 99.81%. The locked model classified 270 of 270 test vectors correctly. It missed two out-of-fold development examples. These findings apply to this dataset and split.

## Streamlit Community Cloud

No local installation is required. [Open Community Cloud](https://share.streamlit.io/) and sign in with the GitHub account that has access to this repository.

1. Select **Create app** → **Yup, I have an app** → **Paste GitHub URL**.
2. Paste `https://github.com/kenzyyy132/CASH-DNA/blob/main/app.py`. The corresponding fields are repository `kenzyyy132/CASH-DNA`, branch `main`, main file `app.py`.
3. Use **Advanced settings** to select Python **3.12**. Leave secrets empty and save. Choose an available subdomain or keep the generated one.
4. Select **Deploy**. When Overview appears, open Live Prediction, select UCI row 1164 and choose **Analyse measurements**. Expect suspected forgery (class 1), score 1.000 and the local explanation. Check Model Performance and ML Notebook. Verify the public link in a signed-out window before sharing it.

The cloud runtime uses requirements.txt and the tracked model, data, results and executed notebook. No system packages, API keys or training step are needed. The dependency check runs in [GitHub Actions](https://github.com/kenzyyy132/CASH-DNA/actions/runs/49899680259). See the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Optional local development

Use Python 3.12 in a fresh virtual environment. From this directory on Windows run the following in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m streamlit run app.py
```

On Linux or macOS replace `.venv\Scripts\python` with `.venv/bin/python`. Use only trusted joblib artifacts. The app reads the bundled results without training. Enter four finite values or select a UCI row. A range warning indicates possible extrapolation. The notebook view displays stored output. Streamlit's code toolbar copies a cell.

## Reproduce

The repository notebook writes the canonical application result schema. The standalone Colab notebook is a reproduction; never overwrite the deployed results with mismatched files. Open the notebook using the environment above in Jupyter, or follow the [Colab handover](docs/COLAB_HANDOVER.md). Run from top to bottom. The code checks the file hash, partitions distinct inputs with seed 42, learns preprocessing within development folds and saves the locked pipeline. Running again replaces results. The GitHub verification workflow can also be started manually from Actions. The entry point for later Streamlit hosting is app.py with Python 3.12.

## Evidence map

- [Data dictionary](docs/DATA_DICTIONARY.md) and [source records](data/data_banknote_authentication.txt)
- [Development comparison](results/comparison.csv), [folds](results/folds.csv), [feature experiment](results/features.csv) and [test predictions](results/predictions.csv)
- [Study notes](docs/STUDY_NOTES.md), [oral questions](docs/DISCUSSION_QUESTIONS.md) and [short demo](docs/CASH_DNA_demo.mp4) and [demo notes](docs/DEMO_RECORDING.md)

## Attribution

Volker Lohweg (2012). [Banknote Authentication](https://doi.org/10.24432/C55P57). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original file is unchanged. Derived analyses exclude identical repeat records. UCI's catalogue does not define the code key. A published 2020 correspondence with dataset creator Volker Lohweg and his colleague supports 0 = genuine and 1 = forged. [Label provenance](https://jamesmccaffreyblog.com/2020/08/18/in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/). These are dataset labels, not a guarantee of physical authenticity. Original numeric codes are retained for fitting and now displayed with readable names.

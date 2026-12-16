# Run in Google Colab

Open [the notebook](https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA.ipynb). Use a Python 3.12 runtime if offered. Before running the first cell, insert this temporary setup cell.

```python
%pip install numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.3 seaborn==0.13.2 scikit-learn==1.6.1 joblib==1.5.1 tabulate==0.9.0
```

Restart the Python session after installing, then run the original cells in order. The working directory is normally /content. The first cell retrieves the UCI ZIP if data is absent and checks the original text checksum. No Drive mount or API key is necessary. The split uses seed 42. Expect 1,348 distinct vectors, 1,078 development rows and 270 test rows. Compare with FINAL_REPORT.md. Timings and ties can vary with the environment.

Use Files to retrieve results/model.joblib, tables and plots before disconnecting. To collect them together, run `import shutil; shutil.make_archive('cash-results','zip','results')` and download cash-results.zip. Save a copy of the notebook including outputs. Hosted Colab execution has not been verified.

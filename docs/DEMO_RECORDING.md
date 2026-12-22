# CASH DNA demo

[Watch the 40-second demo](CASH_DNA_demo.mp4) · [Open the live app](https://cash-dna.streamlit.app/) · [Open the current notebook](https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA_Beginner.ipynb)

This silent walkthrough uses captioned screenshots captured from a local run of the current Streamlit app.

| Time | What to try |
|---|---|
| 00:00 | Start on Overview and open Laboratory. |
| 00:08 | Select UCI row 1164 and choose **Analyse measurements**. KNN predicts class 1 (forged). |
| 00:16 | Inspect the local explanation. Replacing variance with its training median changes the class 1 vote from three neighbours to zero. |
| 00:20 | Select row 131 and analyse it. All three neighbours vote for class 0 (genuine). |
| 00:28 | Open Intelligence to compare KNN, Decision Tree and Random Forest before and after tuning. |
| 00:36 | Open ML Notebook and select **Open in Google Colab**. |

The score is the share of the three neighbours that voted for the predicted class. A score of 1.000 means all three agreed.

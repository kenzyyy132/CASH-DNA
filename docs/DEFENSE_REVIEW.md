# Defense review and verification

The label semantics were revised using the published correspondence with the UCI dataset creator and colleague: **0 = genuine; 1 = forged**. The official catalogue itself does not specify the code key. [Provenance](https://jamesmccaffreyblog.com/2020/08/18/in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/).

The numeric target, raw dataset, historical split, fitted model, result tables and academic/visual branding are unchanged. The application now displays likely genuine/suspected forgery and the numerical class. This is dataset classification, not a guarantee of physical authenticity. The UCI feature statistics are supplied, and the exact formula for the signed variance column is not specified.

The two KNN out-of-fold errors were genuine examples flagged as forged (false positives). The original 270 test rows are historical, not a new external test set.

## Verification
- All modified Python modules compile.
- The original saved pipeline reproduces all 270 stored predictions.
- Five regression tests exercise the label key, numeric/schema validation, range checks, both classes, XAI, and the historical predictions.
- Streamlit 1.46.1 AppTest exercised all five pages, both named predictions (UCI rows 131 and 1164), invalid input and range warnings with scikit-learn 1.6.1. No exceptions were observed.
- The revised standalone Colab notebook ran all cells in a separate directory; KNN remained the winner, metrics and 270 original predictions matched, and the export schema checks passed. The reproduction used scikit-learn 1.8.0 locally; the pinned deployment remains on 1.6.1.
- No new external currency specimens were collected. The hosted Streamlit deployment must be checked after updating main; local AppTest is not a hosted/browser deployment check.

## Demo
1. Overview: explain the dataset, four pre-extracted values, labels and scope.
2. Dataset: compare the class distributions and inspect variance and skewness.
3. Laboratory: choose row 131 (likely genuine) or 1164 (suspected forgery), predict, then reveal the source class. Explain the three-neighbour agreement and median-replacement XAI.
4. Intelligence: explain the baseline, tuned model choice, 270 historical test cases and two validation false alarms.
5. ML Notebook: point to the full analysis and stored outputs.

The supplementary development-only vote diagnostic found 5 split votes (all correct) and 1,073 unanimous votes (1,071 correct). This is not calibration; it demonstrates why unanimous votes are not proof. Run `python validation_reliability.py` to reproduce.

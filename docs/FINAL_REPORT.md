# CASH DNA | Final report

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

## Question and scope

Can four image summaries distinguish two banknote specimen classes? For financial analysts and students we compared three supervised classifiers, using majority voting as a reference. Our criterion was to beat majority macro F1 and aim for 97% accuracy on reserved data. This is a numerical decision-support exercise. It does not inspect currency photos.

## Source and integrity

Lohweg, V. (2012). [Banknote Authentication](https://doi.org/10.24432/C55P57). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Download original ZIP](https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip). The unchanged data_banknote_authentication.txt has SHA-256 `d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9`.

An industrial camera captured greyscale images of genuine and forged specimens at about 660 dpi and 400 × 400 pixels. Wavelet statistics describe spread, asymmetry and tail weight. Entropy reflects image irregularity. UCI's catalogue does not define the code key. A published 2020 correspondence with dataset creator Volker Lohweg and his colleague supports 0 = genuine and 1 = forged. [Label provenance](https://jamesmccaffreyblog.com/2020/08/18/in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/). These are dataset labels, not a guarantee of physical authenticity. Class 1 (forged) is the positive class. The published features are supplied as-is. The column called variance includes negative values, so it is not an ordinary untransformed mathematical variance; UCI does not specify the exact calculation or normalization. Entropy is described by UCI as an image statistic. We do not reconstruct either measure from photographs. See the [dictionary](DATA_DICTIONARY.md).

Of 1,372 rows, 762 were class 0 and 610 class 1. No missing, nonfinite or contradictory records appeared. Counting identical vectors once removed 24 extra copies. This avoids memorisation and changes the population of interest to distinct feature vectors. Stratification with seed 42 gave 1,078 development rows (590 and 488) and 270 test rows (148 and 122). All splits and folds were checked for vector overlap. Physical specimen identifiers were unavailable.

## Development findings

Mean wavelet variance separated the groups (2.41 versus −1.79), while mean entropy was much closer (−1.09 versus −1.24). Overlap suggests using several measurements jointly. The highest VIF was 3.58 for skewness. We kept all features and tested pairwise products. The 53 curtosis and 27 entropy IQR flags were retained because rarity alone is insufficient evidence of damage.

![Joint patterns](../results/pairs.png)

## Model comparison

Five-fold stratified validation used the same folds throughout. Scaling was learned only within KNN training partitions. We compared 12 KNN, 24 tree and 16 forest configurations. Values below are fold averages. Gap is training accuracy minus validation accuracy, in percentage points.

| Candidate | Accuracy | Macro F1 | F1 SD | Gap |
|---|---:|---:|---:|---:|
| Majority | 54.73% | .35372 | .00052 | −.0003 |
| KNN default | 99.44% | .99439 | .00350 | .232 |
| Tree default | 97.96% | .97942 | .00375 | 2.041 |
| Forest default | 99.16% | .99159 | .00457 | .835 |
| KNN tuned | 99.81% | .99813 | .00229 | −.023 |
| Tree tuned | 98.42% | .98411 | .00633 | 1.578 |
| Forest tuned | 99.54% | .99534 | .00721 | .463 |

Three uniformly weighted neighbours led macro F1, accuracy and tuned stability. Keeping 1,078 rows is feasible here. The tuned tree used 37 nodes and the forest 2,582. In this run the five evaluation fits and refit took about 0.069 seconds for KNN, 0.059 for the tree and 0.515 for the forest. Runtime is hardware dependent. Products improved forest macro F1 but reduced KNN macro F1 from .99813 to .99532. We locked the original four inputs, StandardScaler and KNN.

The tuned classifiers missed 2, 17 and 5 development rows respectively. KNN assigned class 1 (forged) to genuine rows 349 and 694: both were false positives. False positives can trigger unnecessary review; false negatives may miss a forged specimen. Row 349 has low variance (−4.2859) relative to its class. Neither record was deleted. These diagnostic predictions reuse the tuning folds, so the selection results may be optimistic.

## Held-out evidence

The locked classifier got **270 of 270** correct. Both classes had precision, recall and F1 of 1.000. Macro F1, weighted F1 and ROC AUC were 1.000. No test mistakes existed to analyse. An independent calculation standardised distances using development standard deviations, sorted neighbours and compared the three votes to every saved score. All 270 matched. All labels and partition IDs matched the UCI file and split manifest. This check kept the model fixed.

![Confusion matrix and ROC](../results/evaluation.png)

## Interpretation and limitations

Permutation of variance reduced macro F1 by about .341 on average, compared with .268 for skewness and .024 for entropy. Shared information affects these rankings. On row 1164 replacing variance with its development median reduced class 1 support from 1 to 0. Replacing entropy reduced it by one third. On row 131 no individual replacement changed the vote. The checks depend on their baseline. They do not establish cause or provide calibrated probabilities.

This split met the target, yet development errors demonstrate that difficult examples exist. A single source cannot establish performance across currencies, scanners or time. A stronger evaluation would separate physical specimens and collection devices. [Executed notebook](../notebooks/CASH_DNA.ipynb) · [Cloud training and tests](https://github.com/kenzyyy132/CASH-DNA/actions/runs/49892715860) · [Reproduction](COLAB_HANDOVER.md).
## Development vote reliability diagnostic

The frozen KNN settings were evaluated with out-of-fold probabilities on the same development folds. There were 5 two-of-three votes (5 correct), and 1,073 unanimous votes (1,071 correct, 2 incorrect). This demonstrates that even unanimous agreement can be wrong. Five split votes are too few for calibration; tuning reused these folds, so the table is descriptive only. No test labels or scores informed this diagnostic. Reproduce using `python validation_reliability.py`.

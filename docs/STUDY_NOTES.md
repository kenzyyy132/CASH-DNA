# Oral revision

## What did we measure?
We ask whether a classifier can distinguish two categories of banknote-like specimens. UCI offers labelled observations, a documented imaging procedure and a reusable license. The industrial camera recorded greyscale images. A wavelet transform describes changes at several scales. Variance measures spread, skewness shows asymmetry and curtosis describes tail weight. Entropy describes image irregularity. Each row has four numbers and one class. UCI's catalogue does not define the code key. A published 2020 correspondence with dataset creator Volker Lohweg and his colleague supports 0 = genuine and 1 = forged. [Label provenance](https://jamesmccaffreyblog.com/2020/08/18/in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/). These are dataset labels, not a guarantee of physical authenticity. The published features are supplied as-is. The column called variance includes negative values, so it is not an ordinary untransformed mathematical variance; UCI does not specify the exact calculation or normalization. Entropy is described by UCI as an image statistic. We do not reconstruct either measure from photographs.

## How do we read the charts?
Histograms show typical values and long tails. Class counts show the imbalance. Boxplots compare medians and middle halves. Points beyond the whiskers deserve inspection. They can be legitimate. No missing values need filling. We removed exact copies after checking for contradictory outcomes. We split before choosing predictors and kept row numbers out of training.

Class boxplots show location differences. A correlation heatmap shows linear direction and strength. Pairwise scatter reveals clusters that a single number cannot separate. VIF asks how well other features linearly explain each one. Related predictors can share importance.

## What learns?
KNN votes among nearby rows. Scaling subtracts the training mean and divides by the training standard deviation so units have less influence. A tree asks threshold questions to form purer groups. A forest averages many trees to reduce sensitivity to a single split. Trees depend on order, so we skip scaling. A pipeline relearns each transformation inside each fold.

Default bars compare seen and unseen scores. The fold plot shows consistency across five different validation groups. GridSearchCV compares a short list of settings on the same five folds. Every row receives one out-of-fold prediction per candidate. Compare average macro F1 first, then accuracy, stability and gap. See FINAL_REPORT.md for the actual decision.

## How do we read errors?
Divide correct predictions by total evaluated rows for accuracy. In a confusion matrix each row is an observed class. Diagonal entries are correct. Precision asks how often a positive prediction is right. Recall asks how many actual positives we found. Macro F1 averages the two class F1 scores equally. The ROC curve compares detection and false alarms as the threshold moves. AUC describes ranking.

## How do we explain a prediction?
The app loads the saved pipeline, checks four finite inputs in order and calls predict and predict_proba. The latter produces model support without calibration. For a local bar we replace one value with a typical development value and subtract the new score from the old one. For global bars we shuffle one column within validation rows and measure the loss of macro F1.

SHAP would average each feature's contribution across different feature subsets relative to a background. We used direct sensitivity checks because they can be explained in a few lines. Neither method establishes cause. Test performance on distinct vectors does not cover every scanner, currency or physical note.

## Numbers to remember

1,372 original rows minus 24 repeats left 1,348. Development used 1,078 and the test used 270. Three equal votes on four standardised measurements gave 99.81% mean validation accuracy. There were two out-of-fold errors, both genuine examples flagged as forged (false positives). Test accuracy was (148 + 122) / 270 = 100%. The largest global influence was variance. Row 1164 shows how replacing variance can reverse a decision.
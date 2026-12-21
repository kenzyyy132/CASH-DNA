# Questions to practise

**Why use classification?** The outcome is one of two categories. Arithmetic distance between label numbers has no meaning.

**Can we call 1 a forgery?** Yes, in this dataset, based on published correspondence with the dataset's creator and colleague. 0 = genuine, 1 = forged. The UCI catalogue itself has no code key. [Source](https://jamesmccaffreyblog.com/2020/08/18/in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/). The predicted label is not a physical authenticity guarantee.

**Why remove duplicates before splitting?** Otherwise a neighbour could be a copy of the validation point. We kept the first instance of each consistent vector. Separate scans of the same physical specimen could still exist.

**Why keep outliers?** A rare valid specimen matters. A statistical fence alone does not prove an error.

**Why examine products?** A product can expose joint behaviour to a single threshold. It can distort distances too. The features table measures the trade-off.

**Why cross-validation and a test set?** Folds help us choose. Searching many configurations can reward chance, so a separate partition estimates performance after the choice.

**Is the default model always weaker?** No. Default settings appear among the options and may tie or win. Compare the development table.

**What if two folds disagree?** Check the spread and mistakes. A very high training score with weaker validation is a warning of overfitting.

**Why does a score of one still carry risk?** The model may agree unanimously in an unfamiliar region. The score was never calibrated to real-world prevalence.

**Can I submit a photo?** No. Reproducing and validating the original imaging and extraction process is separate work.

**What is the strongest follow-up?** Collect independently identified specimens from other devices and evaluate the frozen pipeline by specimen and camera.

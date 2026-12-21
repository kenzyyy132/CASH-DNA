# UCI fields in model order

|          | description                                    | type    | role   |   example |
|:---------|:-----------------------------------------------|:--------|:-------|----------:|
| variance | Spread of wavelet coefficients                 | float64 | input  |  -0.16108 |
| skewness | Asymmetry of wavelet coefficients              | float64 | input  |  -6.4624  |
| curtosis | Tail weight of wavelet coefficients (kurtosis) | float64 | input  |   8.3573  |
| entropy  | Image irregularity statistic                   | float64 | input  |  -1.5216  |
| class    | Specimen category: 0 genuine, 1 forged            | int64   | target |   0       |

Example from source row 326 (zero based).

UCI's catalogue does not define the code key. A published 2020 correspondence with dataset creator Volker Lohweg and his colleague supports 0 = genuine and 1 = forged. [Label provenance](https://jamesmccaffreyblog.com/2020/08/18/in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/). These are dataset labels, not a guarantee of physical authenticity.

The published features are supplied as-is. The column called variance includes negative values, so it is not an ordinary untransformed mathematical variance; UCI does not specify the exact calculation or normalization. Entropy is described by UCI as an image statistic. We do not reconstruct either measure from photographs.

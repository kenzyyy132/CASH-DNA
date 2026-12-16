# UCI fields in model order

|          | description                                    | type    | role   |   example |
|:---------|:-----------------------------------------------|:--------|:-------|----------:|
| variance | Spread of wavelet coefficients                 | float64 | input  |  -0.16108 |
| skewness | Asymmetry of wavelet coefficients              | float64 | input  |  -6.4624  |
| curtosis | Tail weight of wavelet coefficients (kurtosis) | float64 | input  |   8.3573  |
| entropy  | Image irregularity statistic                   | float64 | input  |  -1.5216  |
| class    | Specimen category, code key unknown            | int64   | target |   0       |

Example from source row 326 (zero based).
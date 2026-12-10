# Experiment summary

Mean ± standard deviation over seeds; all runs share one engine split. **Validation** (test-like windows from
held-out training engines of all four datasets) is the only thing used to choose a model; the test columns are
reported for information. NASA = total NASA score over each test set's engines (lower is better).

| Config | Seeds | Val NASA/sample | Val RMSE | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE | FD001 NASA | FD002 NASA | FD003 NASA | FD004 NASA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| transformer_w40_d128 **(selected)** | 5 | 2.470 ± 0.102 | 12.76 ± 0.34 | 13.53 ± 0.37 | 25.79 ± 0.51 | 14.31 ± 0.57 | 26.49 ± 0.82 | 291 ± 11 | 6270 ± 837 | 321 ± 45 | 5209 ± 1076 |
| transformer_w40_d64 | 3 | 2.550 ± 0.187 | 12.58 ± 0.23 | 13.41 ± 0.19 | 25.85 ± 0.86 | 14.13 ± 0.62 | 25.59 ± 0.26 | 302 ± 10 | 6507 ± 1006 | 336 ± 69 | 4317 ± 121 |
| lstm_w40_h128 | 3 | 2.721 ± 0.024 | 13.83 ± 0.39 | 14.23 ± 0.79 | 27.36 ± 0.59 | 15.80 ± 0.91 | 27.57 ± 0.31 | 270 ± 38 | 9458 ± 2671 | 386 ± 70 | 5423 ± 862 |
| baseline_gbm | 3 | 2.727 ± 0.060 | 13.13 ± 0.07 | 13.02 ± 0.25 | 24.83 ± 0.13 | 12.95 ± 0.16 | 27.19 ± 0.04 | 262 ± 15 | 4711 ± 256 | 257 ± 11 | 6783 ± 288 |
| lstm_w40_h64 | 3 | 2.813 ± 0.182 | 13.45 ± 0.51 | 13.92 ± 0.33 | 26.90 ± 0.21 | 15.08 ± 1.29 | 27.35 ± 0.71 | 277 ± 10 | 8680 ± 1784 | 349 ± 67 | 6252 ± 1218 |
| cnn_lstm_w40_h64 | 3 | 2.999 ± 0.043 | 14.14 ± 0.40 | 14.50 ± 0.23 | 26.84 ± 0.59 | 15.53 ± 0.74 | 28.21 ± 0.20 | 295 ± 7 | 7563 ± 1229 | 463 ± 150 | 6706 ± 1192 |
| lstm_w30_h64 | 3 | 3.145 ± 0.104 | 14.21 ± 0.22 | 14.11 ± 0.34 | 27.86 ± 0.58 | 14.21 ± 0.21 | 27.65 ± 0.43 | 271 ± 8 | 12248 ± 2203 | 297 ± 18 | 5872 ± 102 |
| baseline_mean_rul | 3 | 215.263 ± 0.000 | 42.35 ± 0.00 | 42.13 ± 0.00 | 53.79 ± 0.00 | 42.00 ± 0.00 | 54.68 ± 0.00 | 22147 ± 0 | 127948 ± 0 | 20831 ± 0 | 115330 ± 0 |

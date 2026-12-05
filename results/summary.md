# Experiment summary

Mean ± standard deviation over seeds. **Validation** (test-like windows from held-out training engines) is the only
thing used to choose a model; FD001/FD003 test columns are reported for information. NASA = total NASA score
over the 100 test engines (lower is better). Capped = true test RUL capped at 125 (common in papers).

| Config | Seeds | Val NASA/sample | Val RMSE | FD001 RMSE | FD001 MAE | FD001 NASA | FD001 RMSE (capped) | FD003 RMSE | FD003 NASA |
|---|---|---|---|---|---|---|---|---|---|
| cnn_lstm_w40_h128 **(selected)** | 3 | 2.039 ± 0.052 | 12.09 ± 0.36 | 14.83 ± 0.33 | 10.37 ± 0.29 | 323 ± 14 | 13.18 ± 0.26 | 13.90 ± 0.40 | 277 ± 15 |
| cnn_lstm_w40_h64 | 5 | 2.094 ± 0.345 | 12.33 ± 0.73 | 14.59 ± 0.55 | 10.41 ± 0.53 | 306 ± 23 | 12.98 ± 0.51 | 14.05 ± 0.54 | 277 ± 28 |
| cnn_lstm_w40_h32 | 3 | 2.112 ± 0.157 | 12.43 ± 0.59 | 14.91 ± 0.40 | 10.47 ± 0.39 | 331 ± 13 | 13.26 ± 0.35 | 14.82 ± 0.24 | 321 ± 27 |
| cnn_lstm_w30_h64 | 3 | 2.279 ± 0.202 | 12.99 ± 0.79 | 14.84 ± 0.18 | 10.73 ± 0.48 | 306 ± 17 | 13.07 ± 0.26 | 14.77 ± 0.40 | 307 ± 35 |
| baseline_gbm | 3 | 2.295 ± 0.328 | 11.86 ± 0.35 | 13.67 ± 0.22 | 10.05 ± 0.27 | 303 ± 32 | 12.50 ± 0.25 | 12.85 ± 0.56 | 262 ± 25 |
| cnn_lstm_w50_h64 | 3 | 27.431 ± 44.348 | 22.98 ± 19.97 | 24.54 ± 16.56 | 20.23 ± 16.32 | 2672 ± 4079 | 22.99 ± 16.40 | 24.09 ± 16.77 | 3021 ± 4687 |
| lstm_w40_h64 | 3 | 74.378 ± 5.170 | 45.16 ± 1.18 | 43.61 ± 0.39 | 39.03 ± 0.28 | 7399 ± 65 | 41.88 ± 0.37 | 43.40 ± 0.38 | 8427 ± 215 |
| baseline_mean_rul | 3 | 265.171 ± 31.148 | 42.00 ± 1.37 | 42.25 ± 0.06 | 35.95 ± 0.01 | 23718 ± 746 | 41.01 ± 0.07 | 42.13 ± 0.06 | 22268 ± 683 |

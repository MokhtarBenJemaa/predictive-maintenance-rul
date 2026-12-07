# Experiment summary

Mean ± standard deviation over seeds. **Validation** (test-like windows from held-out training engines) is the only
thing used to choose a model; FD001/FD003 test columns are reported for information. NASA = total NASA score
over the 100 test engines (lower is better). Capped = true test RUL capped at 125 (common in papers).

| Config | Seeds | Val NASA/sample | Val RMSE | FD001 RMSE | FD001 MAE | FD001 NASA | FD001 RMSE (capped) | FD003 RMSE | FD003 NASA |
|---|---|---|---|---|---|---|---|---|---|
| lstm_w40_h64 **(selected)** | 5 | 1.890 ± 0.039 | 11.70 ± 0.29 | 14.45 ± 0.22 | 10.15 ± 0.27 | 294 ± 27 | 12.83 ± 0.22 | 14.13 ± 0.43 | 306 ± 44 |
| cnn_lstm_w50_h64 | 3 | 1.960 ± 0.087 | 11.99 ± 0.27 | 15.93 ± 0.87 | 11.48 ± 0.62 | 355 ± 34 | 14.53 ± 0.81 | 14.75 ± 0.78 | 376 ± 100 |
| cnn_lstm_w40_h64 | 3 | 2.065 ± 0.101 | 12.34 ± 0.51 | 14.86 ± 0.14 | 10.68 ± 0.06 | 306 ± 18 | 13.22 ± 0.30 | 14.77 ± 0.26 | 318 ± 22 |
| cnn_lstm_w40_h32 | 3 | 2.094 ± 0.125 | 12.21 ± 0.50 | 14.65 ± 0.35 | 10.13 ± 0.42 | 314 ± 13 | 13.06 ± 0.29 | 14.68 ± 0.76 | 332 ± 89 |
| cnn_lstm_w40_h128 | 3 | 2.122 ± 0.232 | 12.29 ± 0.49 | 14.63 ± 0.50 | 10.12 ± 0.15 | 319 ± 21 | 13.06 ± 0.46 | 14.57 ± 0.68 | 327 ± 40 |
| baseline_gbm | 3 | 2.295 ± 0.328 | 11.86 ± 0.35 | 13.67 ± 0.22 | 10.05 ± 0.27 | 303 ± 32 | 12.50 ± 0.25 | 12.85 ± 0.56 | 262 ± 25 |
| cnn_lstm_w30_h64 | 3 | 2.379 ± 0.338 | 12.53 ± 0.45 | 14.40 ± 0.06 | 10.27 ± 0.22 | 292 ± 7 | 12.72 ± 0.14 | 14.48 ± 0.73 | 336 ± 33 |
| baseline_mean_rul | 3 | 265.171 ± 31.148 | 42.00 ± 1.37 | 42.25 ± 0.06 | 35.95 ± 0.01 | 23718 ± 746 | 41.01 ± 0.07 | 42.13 ± 0.06 | 22268 ± 683 |

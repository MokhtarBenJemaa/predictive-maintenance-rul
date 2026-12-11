# Label cap study

Design: transformer_w40_d128, 3 seeds per cap, one shared engine split. Validation: 3550 windows from the
validation engines, cut where they have at most 200 cycles left and scored against the true remaining life
(29% of them above 125 cycles). Test columns for information; single networks, mean ± std over seeds.

The deployed model keeps the 125 cap even though a higher cap has the lowest overall validation RMSE: 125 is
the most precise where maintenance decisions are made, near failure (column "up to 125"). See the README.

| Cap | Val RMSE (true RUL) | Val RMSE, true RUL up to 125 | Val RMSE, above 125 | Val bias | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE | FD001 RMSE capped | FD002 RMSE capped | FD003 RMSE capped | FD004 RMSE capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 125 **(deployed)** | 27.89 ± 0.50 | 13.53 ± 0.27 | 46.98 ± 1.03 | -13.55 ± 1.64 | 13.58 ± 0.50 | 26.09 ± 0.39 | 13.99 ± 0.51 | 26.63 ± 0.85 | 12.35 ± 0.53 | 13.33 ± 0.51 | 12.37 ± 0.58 | 13.61 ± 0.76 |
| 150 | 23.77 ± 0.32 | 15.68 ± 0.17 | 36.49 ± 0.86 | -7.75 ± 1.45 | 15.32 ± 0.31 | 23.22 ± 0.43 | 16.64 ± 0.69 | 22.45 ± 0.23 | 15.06 ± 0.31 | 14.43 ± 0.15 | 16.62 ± 0.87 | 16.06 ± 0.19 |
| 175 **(lowest overall validation RMSE)** | 23.64 ± 0.94 | 17.62 ± 0.53 | 33.94 ± 2.88 | -7.11 ± 3.15 | 17.69 ± 0.77 | 23.28 ± 1.01 | 19.77 ± 0.69 | 22.41 ± 0.80 | 17.59 ± 0.76 | 16.46 ± 0.58 | 19.98 ± 0.88 | 18.92 ± 0.93 |

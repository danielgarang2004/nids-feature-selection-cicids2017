| classifier | variant | n_features | recall_mean | recall_sd | fpr_mean | balanced_accuracy_mean | parent | change_vs_parent_pts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | PI-10 | 10 | 88.81 | 0.02 | 0.14 | 94.33 | PI-10 | 0.0 |
| Random Forest | PI-10 minus Init_Win_bytes_forward | 9 | 88.9 | 0.04 | 0.28 | 94.31 | PI-10 | 0.09 |
| Random Forest | PI-10 minus Init_Win_bytes_backward | 9 | 88.43 | 0.55 | 0.25 | 94.09 | PI-10 | -0.38 |
| Random Forest | PI-10 minus Fwd Header Length | 9 | 88.8 | 0.03 | 0.15 | 94.32 | PI-10 | -0.01 |
| Random Forest | PI-10 minus URG Flag Count | 9 | 88.85 | 0.0 | 0.15 | 94.35 | PI-10 | 0.04 |
| Random Forest | PI-10 minus min_seg_size_forward | 9 | 88.79 | 0.02 | 0.14 | 94.32 | PI-10 | -0.02 |
| Random Forest | PI-10 minus Flow IAT Std | 9 | 88.75 | 0.0 | 0.15 | 94.3 | PI-10 | -0.06 |
| Random Forest | PI-10 minus PSH Flag Count | 9 | 88.77 | 0.03 | 0.14 | 94.31 | PI-10 | -0.04 |
| Random Forest | PI-10 minus Fwd IAT Min | 9 | 4.98 | 0.13 | 0.16 | 52.41 | PI-10 | -83.83 |
| Random Forest | PI-10 minus Fwd Packet Length Max | 9 | 88.74 | 0.09 | 0.17 | 94.28 | PI-10 | -0.07 |
| Random Forest | PI-10 minus Bwd Header Length | 9 | 88.8 | 0.03 | 0.15 | 94.33 | PI-10 | -0.01 |
| Random Forest | PI-20 | 20 | 84.46 | 0.6 | 0.12 | 92.17 | PI-20 | 0.0 |
| Random Forest | PI-20 minus Fwd IAT Min | 19 | 2.13 | 0.27 | 0.11 | 51.01 | PI-20 | -82.33 |
| Random Forest | Full | 66 | 32.77 | 29.18 | 0.11 | 66.33 | Full | 0.0 |
| Random Forest | Full minus Fwd IAT Min | 65 | 2.04 | 0.24 | 0.11 | 50.97 | Full | -30.72 |
| XGBoost | PI-10 | 10 | 88.74 | 0.09 | 0.19 | 94.28 | PI-10 | 0.0 |
| XGBoost | PI-10 minus Init_Win_bytes_forward | 9 | 88.81 | 0.06 | 0.27 | 94.27 | PI-10 | 0.07 |
| XGBoost | PI-10 minus Init_Win_bytes_backward | 9 | 84.83 | 5.9 | 0.28 | 92.28 | PI-10 | -3.91 |
| XGBoost | PI-10 minus Fwd Header Length | 9 | 88.81 | 0.05 | 0.2 | 94.31 | PI-10 | 0.07 |
| XGBoost | PI-10 minus URG Flag Count | 9 | 88.77 | 0.1 | 0.2 | 94.28 | PI-10 | 0.03 |
| XGBoost | PI-10 minus min_seg_size_forward | 9 | 88.74 | 0.05 | 0.19 | 94.28 | PI-10 | 0.0 |
| XGBoost | PI-10 minus Flow IAT Std | 9 | 88.83 | 0.05 | 0.25 | 94.29 | PI-10 | 0.08 |
| XGBoost | PI-10 minus PSH Flag Count | 9 | 88.76 | 0.06 | 0.19 | 94.29 | PI-10 | 0.02 |
| XGBoost | PI-10 minus Fwd IAT Min | 9 | 4.1 | 0.1 | 0.26 | 51.92 | PI-10 | -84.65 |
| XGBoost | PI-10 minus Fwd Packet Length Max | 9 | 88.69 | 0.08 | 0.21 | 94.24 | PI-10 | -0.06 |
| XGBoost | PI-10 minus Bwd Header Length | 9 | 88.78 | 0.03 | 0.2 | 94.29 | PI-10 | 0.04 |
| XGBoost | PI-20 | 20 | 85.11 | 0.35 | 0.14 | 92.49 | PI-20 | 0.0 |
| XGBoost | PI-20 minus Fwd IAT Min | 19 | 2.73 | 0.08 | 0.14 | 51.3 | PI-20 | -82.38 |
| XGBoost | Full | 66 | 62.83 | 22.68 | 0.09 | 81.37 | Full | 0.0 |
| XGBoost | Full minus Fwd IAT Min | 65 | 12.8 | 4.05 | 0.09 | 56.36 | Full | -50.02 |
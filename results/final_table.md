# Final results (test set, RTX 3070, Turkey grid)

Acceptance: MAE_own <= min(1.15 x 5.924, 0.6 x 15.328) = **6.813**

| model | params | MFLOPs/img | test MAE | RMSE | R2 | train kWh | train kg | config kg | ms/img | MB | kWh/1000 pred | ok | Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mean baseline | 0 | 0 | 15.33 | 19.80 | -0.000 | - | - | - | - | - | - | | |
| std_resnet18_ft_final | 11,177,025 | 1184.4 | 5.924 | 8.21 | 0.828 | 0.0061 | 0.0028 | 0.0029 | 2.94 | 42.7 | 1.34e-05 | yes | * |
| owncnn_avg_96px_final | 280,433 | 201.4 | 5.952 | 8.47 | 0.817 | 0.0149 | 0.0069 | 0.0070 | 2.59 | 1.1 | 7.95e-06 | yes |  |
| owncnn_max_64px_final | 280,433 | 89.5 | 6.036 | 8.57 | 0.813 | 0.0074 | 0.0034 | 0.0034 | 2.61 | 1.1 | 5.47e-06 | yes |  |
| owncnn_avg_64px_final | 280,433 | 89.5 | 6.061 | 8.62 | 0.810 | 0.0062 | 0.0029 | 0.0029 | 2.59 | 1.1 | 5.17e-06 | yes |  |
| owncnn_avg_128px_final | 280,433 | 358.1 | 6.082 | 8.63 | 0.810 | 0.0280 | 0.0130 | 0.0131 | 2.56 | 1.1 | 1.26e-05 | yes |  |
| std_mobilenet_v3_large_ft_final | 4,203,313 | 144.3 | 7.003 | 9.55 | 0.767 | 0.0096 | 0.0045 | 0.0046 | 7.01 | 16.2 | 1.91e-05 | yes |  |

## Project footprint (sum of all measured runs)

| part | runs | kWh | kg CO2eq |
|---|---|---|---|
| own CNN (all configs + ablations) | 12 | 0.0568 | 0.0264 |
| ResNet-18 ft | 3 | 0.0062 | 0.0029 |
| MobileNetV3-L ft | 3 | 0.0098 | 0.0046 |
| shared: data_prep | 2 | 0.00022 | 0.00010 |
| shared: cache_images | 3 | 0.00222 | 0.00103 |
| shared: baseline | 1 | 0.00000 | 0.00000 |
| shared: smoke | 1 | 0.00070 | 0.00032 |
| **whole project** | 25 | 0.0760 | 0.0353 |

Not measured: std_resnet18_ft_final_aborted: killed after 1 epoch, not measured (est. ~0.0002 kg CO2eq, see logs/runs.csv).
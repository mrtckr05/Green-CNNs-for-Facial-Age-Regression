# Layer verification: OwnCNN, 64px input, pool=max

| block | exp shape | meas shape | ok | exp params | meas params | ok | exp MACs | meas MACs (hooks) | FlopCounter MACs | ok | exp RF | meas RF | ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00 DoubleConv 3->16 | (16, 64, 64) | (16, 64, 64) | PASS | 2,800 | 2,800 | PASS | 11,206,656 | 11,206,656 | 11,206,656 | PASS | 5 | 5 | PASS |
| 01 Pool 2x2 | (16, 32, 32) | (16, 32, 32) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 6 | 6 | PASS |
| 02 DoubleConv 16->32 | (32, 32, 32) | (32, 32, 32) | PASS | 13,952 | 13,952 | PASS | 14,155,776 | 14,155,776 | 14,155,776 | PASS | 14 | 14 | PASS |
| 03 Pool 2x2 | (32, 16, 16) | (32, 16, 16) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 16 | 16 | PASS |
| 04 DoubleConv 32->64 | (64, 16, 16) | (64, 16, 16) | PASS | 55,552 | 55,552 | PASS | 14,155,776 | 14,155,776 | 14,155,776 | PASS | 32 | 32 | PASS |
| 05 Pool 2x2 | (64, 8, 8) | (64, 8, 8) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 36 | 36 | PASS |
| 06 Bottleneck 64->128 (mid 32) | (128, 8, 8) | (128, 8, 8) | PASS | 24,192 | 24,192 | PASS | 1,507,328 | 1,507,328 | 1,507,328 | PASS | 52 | 52 | PASS |
| 07 Bottleneck 128->128 (mid 32) | (128, 8, 8) | (128, 8, 8) | PASS | 17,792 | 17,792 | PASS | 1,114,112 | 1,114,112 | 1,114,112 | PASS | 68 | 68 | PASS |
| 08 Pool 2x2 | (128, 4, 4) | (128, 4, 4) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 76 | 76 | PASS |
| 09 Bottleneck 128->256 (mid 64) | (256, 4, 4) | (256, 4, 4) | PASS | 95,488 | 95,488 | PASS | 1,507,328 | 1,507,328 | 1,507,328 | PASS | 108 | 108 | PASS |
| 10 Bottleneck 256->256 (mid 64) | (256, 4, 4) | (256, 4, 4) | PASS | 70,400 | 70,400 | PASS | 1,114,112 | 1,114,112 | 1,114,112 | PASS | 140 | 140 | PASS |
| 11 GAP | (256, 1, 1) | (256, 1, 1) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | global | global | PASS |
| 12 Dropout+Linear | (1,) | (1,) | PASS | 257 | 257 | PASS | 256 | 256 | 256 | PASS | global | global | PASS |

| total | expected | measured | ok |
|---|---|---|---|
| total params: analytic == model.parameters() | 280,433 | 280,433 | PASS |
| total params == report 280,433 | 280,433 | 280,433 | PASS |
| total MACs: analytic == hooks | 44,761,344 | 44,761,344 | PASS |
| total MACs: hooks == FlopCounterMode/2 | 44,761,344 | 44,761,344 | PASS |
| total MACs == report (44.8 M) | 44,761,344 | 44,761,344 | PASS |
| analytic table == report table (13 rows) | - | - | PASS |

Total MACs = 44.76 M (~89.5 MFLOPs). BN running_mean/running_var/num_batches_tracked = 3,540 buffer values (saved in the state_dict, NOT trainable parameters).
RF measured with a 256x256 input of ones and the gradient of the centre output pixel (MaxPool replaced by AvgPool with the same window).

ALL CHECKS PASSED

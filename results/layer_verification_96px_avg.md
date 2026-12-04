# Layer verification: OwnCNN, 96px input, pool=avg

| block | exp shape | meas shape | ok | exp params | meas params | ok | exp MACs | meas MACs (hooks) | FlopCounter MACs | ok | exp RF | meas RF | ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00 DoubleConv 3->16 | (16, 96, 96) | (16, 96, 96) | PASS | 2,800 | 2,800 | PASS | 25,214,976 | 25,214,976 | 25,214,976 | PASS | 5 | 5 | PASS |
| 01 Pool 2x2 | (16, 48, 48) | (16, 48, 48) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 6 | 6 | PASS |
| 02 DoubleConv 16->32 | (32, 48, 48) | (32, 48, 48) | PASS | 13,952 | 13,952 | PASS | 31,850,496 | 31,850,496 | 31,850,496 | PASS | 14 | 14 | PASS |
| 03 Pool 2x2 | (32, 24, 24) | (32, 24, 24) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 16 | 16 | PASS |
| 04 DoubleConv 32->64 | (64, 24, 24) | (64, 24, 24) | PASS | 55,552 | 55,552 | PASS | 31,850,496 | 31,850,496 | 31,850,496 | PASS | 32 | 32 | PASS |
| 05 Pool 2x2 | (64, 12, 12) | (64, 12, 12) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 36 | 36 | PASS |
| 06 Bottleneck 64->128 (mid 32) | (128, 12, 12) | (128, 12, 12) | PASS | 24,192 | 24,192 | PASS | 3,391,488 | 3,391,488 | 3,391,488 | PASS | 52 | 52 | PASS |
| 07 Bottleneck 128->128 (mid 32) | (128, 12, 12) | (128, 12, 12) | PASS | 17,792 | 17,792 | PASS | 2,506,752 | 2,506,752 | 2,506,752 | PASS | 68 | 68 | PASS |
| 08 Pool 2x2 | (128, 6, 6) | (128, 6, 6) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 76 | 76 | PASS |
| 09 Bottleneck 128->256 (mid 64) | (256, 6, 6) | (256, 6, 6) | PASS | 95,488 | 95,488 | PASS | 3,391,488 | 3,391,488 | 3,391,488 | PASS | 108 | 108 | PASS |
| 10 Bottleneck 256->256 (mid 64) | (256, 6, 6) | (256, 6, 6) | PASS | 70,400 | 70,400 | PASS | 2,506,752 | 2,506,752 | 2,506,752 | PASS | 140 | 140 | PASS |
| 11 GAP | (256, 1, 1) | (256, 1, 1) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | global | global | PASS |
| 12 Dropout+Linear | (1,) | (1,) | PASS | 257 | 257 | PASS | 256 | 256 | 256 | PASS | global | global | PASS |

| total | expected | measured | ok |
|---|---|---|---|
| total params: analytic == model.parameters() | 280,433 | 280,433 | PASS |
| total params == report 280,433 | 280,433 | 280,433 | PASS |
| total MACs: analytic == hooks | 100,712,704 | 100,712,704 | PASS |
| total MACs: hooks == FlopCounterMode/2 | 100,712,704 | 100,712,704 | PASS |
| total MACs == report (100.7 M) | 100,700,000 | 100,712,704 | PASS |

Total MACs = 100.71 M (~201.4 MFLOPs). BN running_mean/running_var/num_batches_tracked = 3,540 buffer values (saved in the state_dict, NOT trainable parameters).
RF measured with a 256x256 input of ones and the gradient of the centre output pixel (MaxPool replaced by AvgPool with the same window).

ALL CHECKS PASSED

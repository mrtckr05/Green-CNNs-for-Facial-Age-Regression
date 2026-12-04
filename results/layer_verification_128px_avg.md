# Layer verification: OwnCNN, 128px input, pool=avg

| block | exp shape | meas shape | ok | exp params | meas params | ok | exp MACs | meas MACs (hooks) | FlopCounter MACs | ok | exp RF | meas RF | ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00 DoubleConv 3->16 | (16, 128, 128) | (16, 128, 128) | PASS | 2,800 | 2,800 | PASS | 44,826,624 | 44,826,624 | 44,826,624 | PASS | 5 | 5 | PASS |
| 01 Pool 2x2 | (16, 64, 64) | (16, 64, 64) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 6 | 6 | PASS |
| 02 DoubleConv 16->32 | (32, 64, 64) | (32, 64, 64) | PASS | 13,952 | 13,952 | PASS | 56,623,104 | 56,623,104 | 56,623,104 | PASS | 14 | 14 | PASS |
| 03 Pool 2x2 | (32, 32, 32) | (32, 32, 32) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 16 | 16 | PASS |
| 04 DoubleConv 32->64 | (64, 32, 32) | (64, 32, 32) | PASS | 55,552 | 55,552 | PASS | 56,623,104 | 56,623,104 | 56,623,104 | PASS | 32 | 32 | PASS |
| 05 Pool 2x2 | (64, 16, 16) | (64, 16, 16) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 36 | 36 | PASS |
| 06 Bottleneck 64->128 (mid 32) | (128, 16, 16) | (128, 16, 16) | PASS | 24,192 | 24,192 | PASS | 6,029,312 | 6,029,312 | 6,029,312 | PASS | 52 | 52 | PASS |
| 07 Bottleneck 128->128 (mid 32) | (128, 16, 16) | (128, 16, 16) | PASS | 17,792 | 17,792 | PASS | 4,456,448 | 4,456,448 | 4,456,448 | PASS | 68 | 68 | PASS |
| 08 Pool 2x2 | (128, 8, 8) | (128, 8, 8) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | 76 | 76 | PASS |
| 09 Bottleneck 128->256 (mid 64) | (256, 8, 8) | (256, 8, 8) | PASS | 95,488 | 95,488 | PASS | 6,029,312 | 6,029,312 | 6,029,312 | PASS | 108 | 108 | PASS |
| 10 Bottleneck 256->256 (mid 64) | (256, 8, 8) | (256, 8, 8) | PASS | 70,400 | 70,400 | PASS | 4,456,448 | 4,456,448 | 4,456,448 | PASS | 140 | 140 | PASS |
| 11 GAP | (256, 1, 1) | (256, 1, 1) | PASS | 0 | 0 | PASS | 0 | 0 | 0 | PASS | global | global | PASS |
| 12 Dropout+Linear | (1,) | (1,) | PASS | 257 | 257 | PASS | 256 | 256 | 256 | PASS | global | global | PASS |

| total | expected | measured | ok |
|---|---|---|---|
| total params: analytic == model.parameters() | 280,433 | 280,433 | PASS |
| total params == report 280,433 | 280,433 | 280,433 | PASS |
| total MACs: analytic == hooks | 179,044,608 | 179,044,608 | PASS |
| total MACs: hooks == FlopCounterMode/2 | 179,044,608 | 179,044,608 | PASS |
| total MACs == report (179.0 M) | 179,000,000 | 179,044,608 | PASS |

Total MACs = 179.04 M (~358.1 MFLOPs). BN running_mean/running_var/num_batches_tracked = 3,540 buffer values (saved in the state_dict, NOT trainable parameters).
RF measured with a 256x256 input of ones and the gradient of the centre output pixel (MaxPool replaced by AvgPool with the same window).

ALL CHECKS PASSED

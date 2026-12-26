## Targeted minus random, paired edge P95 in mm.

| Domain | Total | Valid pairs | Targeted | Random | Delta CI |
| :-- | --: | --: | --: | --: | --: |
| Reference | 12,000 | 11,766 | 14.070 | 14.065 | 0.005 [-0.019, 0.022] |
| Hard | 6,000 | 5,169 | 16.736 | 16.747 | -0.011 [-0.055, 0.045] |
| Anchor | 12,000 | 12,000 | 11.729 | 11.729 | -0.001 [-0.013, 0.018] |

## Independent mining sessions. Failure or wrong call, once per session.

| Method | All | Failed | Wrong | Combined | Rate |
| :-- | --: | --: | --: | --: | --: |
| B1-C | 6,000 | 188 | 1613 | 1801 | 30.02% |
| B2 | 6,000 | 221 | 1582 | 1803 | 30.05% |
| B3 + dt | 6,000 | 112 | 567 | 679 | 11.32% |
| Ours | 6,000 | 115 | 512 | 627 | 10.45% |

## Reference panel. Absolute contact-edge error in mm. Calls conditional on solver output.

| Method | Valid | Mean | Median | RMSE | P95 | Max | Wrong |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Base | 11,766 | 5.556 | 4.578 | 7.127 | 14.069 | 35.537 | 8.07% |
| Random | 11,766 | 5.556 | 4.580 | 7.128 | 14.065 | 35.487 | 8.06% |
| Stratified | 11,766 | 5.555 | 4.580 | 7.126 | 14.080 | 35.523 | 8.07% |
| Targeted | 11,766 | 5.557 | 4.579 | 7.129 | 14.070 | 35.541 | 8.06% |
| NoUpdate | 11,766 | 5.556 | 4.578 | 7.127 | 14.069 | 35.537 | 8.07% |

## Hard panel. Absolute contact-edge error in mm. Calls conditional on solver output.

| Method | Valid | Mean | Median | RMSE | P95 | Max | Wrong |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Base | 5,169 | 6.737 | 5.534 | 8.591 | 16.709 | 46.326 | 25.56% |
| Random | 5,169 | 6.738 | 5.543 | 8.591 | 16.747 | 46.334 | 25.59% |
| Stratified | 5,169 | 6.736 | 5.539 | 8.589 | 16.746 | 46.324 | 25.59% |
| Targeted | 5,169 | 6.736 | 5.536 | 8.589 | 16.736 | 46.325 | 25.59% |
| NoUpdate | 5,169 | 6.737 | 5.534 | 8.591 | 16.709 | 46.326 | 25.56% |

## Targeted minus Random at one additional label per two base labels. Paired 95 percent intervals.

| Base | Added | Reference P95 change | Hard P95 change |
| :-- | --: | --: | --: |
| 500 | 250 | 0.022 [-0.033, 0.058] | 0.008 [-0.138, 0.100] |
| 1,000 | 500 | -0.008 [-0.037, 0.040] | 0.022 [-0.089, 0.090] |
| 2,000 | 1,000 | -0.004 [-0.026, 0.031] | -0.016 [-0.076, 0.059] |
| 4,000 | 2,000 | 0.005 [-0.019, 0.022] | -0.011 [-0.055, 0.045] |

## Targeted minus Random at 2000 additional labels per seed. Paired 95 percent intervals.

| Base | Added | Reference P95 change | Hard P95 change |
| :-- | --: | --: | --: |
| 500 | 2,000 | 0.016 [-0.030, 0.039] | -0.004 [-0.098, 0.062] |
| 1,000 | 2,000 | 0.010 [-0.025, 0.033] | -0.019 [-0.086, 0.060] |
| 2,000 | 2,000 | 0.003 [-0.024, 0.034] | -0.007 [-0.078, 0.059] |
| 4,000 | 2,000 | 0.005 [-0.019, 0.022] | -0.011 [-0.055, 0.045] |

## Paired Targeted minus Random changes by seed in mm.

| Set | Seed | Pairs | P95 change | Mean |
| :-- | --: | --: | --: | --: |
| Reference | 732601 | 3,919 | 0.013 [-0.024, 0.060] | 0.0010 |
| Reference | 732602 | 3,923 | -0.012 [-0.025, 0.014] | 0.0004 |
| Reference | 732603 | 3,924 | 0.015 [-0.034, 0.049] | 0.0012 |
| Hard | 732601 | 1,705 | -0.009 [-0.125, 0.068] | -0.0029 |
| Hard | 732602 | 1,740 | -0.040 [-0.080, 0.045] | -0.0015 |
| Hard | 732603 | 1,724 | 0.012 [-0.081, 0.119] | -0.0008 |

## Label pool cost over three seeds. Each augmented fit also uses the common base.

| Pool | Tried | Kept | Frames | Generate s | Fit s |
| :-- | --: | --: | --: | --: | --: |
| Base | 12,000 | 12,000 | 556,128 | 2.99 | 0.56 |
| Random | 6,000 | 6,000 | 278,068 | 1.49 | 0.82 |
| Stratified | 6,000 | 6,000 | 271,289 | 1.46 | 0.82 |
| Targeted | 6,000 | 6,000 | 277,611 | 1.47 | 0.81 |

## 95 percent CP. Eligible coverage, area (square mm), width (mm), automation and conditional risk.

| Panel | Arm | XY | Area | Edge | Width | Auto | Risk |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Reference | Base | 94.82% | 1202.8 | 94.92% | 27.61 | 67.58% | 0.419% |
| Reference | Random | 94.86% | 1204.0 | 94.93% | 27.60 | 67.57% | 0.419% |
| Reference | Stratified | 94.87% | 1203.2 | 94.91% | 27.60 | 67.58% | 0.407% |
| Reference | Targeted | 94.83% | 1203.0 | 94.95% | 27.61 | 67.55% | 0.407% |
| Hard | Base | 95.16% | 1487.1 | 94.72% | 32.45 | 28.57% | 2.684% |
| Hard | Random | 95.18% | 1488.2 | 94.70% | 32.43 | 28.58% | 2.682% |
| Hard | Stratified | 95.22% | 1487.0 | 94.70% | 32.42 | 28.55% | 2.685% |
| Hard | Targeted | 95.16% | 1487.5 | 94.78% | 32.44 | 28.57% | 2.684% |

## Risk among automatic calls. Differences and paired bounds in percentage points.

| Panel | Auto | Targeted | Random | Diff | Lower | Upper |
| :-- | --: | --: | --: | --: | --: | --: |
| Reference | 50% | 0.000% | 0.000% | 0.000 | 0.000 | 0.000 |
| Reference | 75% | 1.156% | 1.167% | -0.011 | -0.022 | 0.022 |
| Reference | 90% | 5.139% | 5.130% | 0.009 | -0.027 | 0.028 |
| Reference | 95% | 6.833% | 6.825% | 0.009 | -0.026 | 0.033 |
| Hard | 50% | 12.533% | 12.600% | -0.067 | -0.162 | 0.104 |
| Hard | 75% | 22.156% | 22.133% | 0.022 | -0.089 | 0.111 |
| Hard | 90% | NA | NA | NA | NA | NA |
| Hard | 95% | NA | NA | NA | NA | NA |

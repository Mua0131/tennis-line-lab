## One frame late. Median distances in mm.

| fps | Delay (ms) | Shift [95% CI] | Normal | Absolute |
| :-- | --: | --: | --: | --: |
| 60 | 16.67 | 129.79 [128.23, 131.33] | 81.96 | 130.39 |
| 120 | 8.33 | 64.97 [64.31, 65.85] | 40.94 | 65.91 |
| 240 | 4.17 | 32.52 [32.15, 32.96] | 20.47 | 33.70 |

## Reconstruction in mm and absolute time error in ms.

| Method | Valid | Median | P95 | Edge P95 | Time | Wrong |
| :-- | --: | --: | --: | --: | --: | --: |
| B1 raw | 12,000 | 31.47 | 63.86 | 58.49 | 1.673 | 2588 |
| B1-C | 12,000 | 16.60 | 48.96 | 47.88 | 0.766 | 1988 |
| B2 | 12,000 | 13.52 | 39.22 | 38.25 | 0.638 | 1818 |
| B3 raw | 12,000 | 10.90 | 23.27 | 16.23 | 0.547 | 1096 |
| B3 + dt | 12,000 | 6.21 | 13.68 | 12.41 | 0.203 | 949 |
| Ours | 12,000 | 6.01 | 13.20 | 11.74 | 0.188 | 932 |

## Clock stress with time in ms and distances in mm.

| Condition | Valid | Normal | Edge P95 [95% CI] | Time |
| :-- | --: | --: | --: | --: |
| Fixed, no update | 1,536 | 32.46 | 74.78 [72.08, 78.10] | 3.945 |
| Fixed, estimated | 1,536 | 7.40 | 18.96 [17.85, 20.04] | 1.004 |
| Step, estimated | 1,536 | 46.83 | 93.25 [87.99, 98.27] | 0.570 |

## In-distribution coverage. Area in square mm or interval length in mm.

| Set | Hit | Coverage | 95% CI | Size |
| :-- | --: | --: | --: | --: |
| Gaussian | 11,482 | 95.68% | 95.33% - 96.04% | 532.99 |
| EuclideanCP | 11,353 | 94.61% | 93.95% - 95.13% | 536.83 |
| MahalanobisCP | 11,277 | 93.98% | 93.21% - 94.81% | 474.59 |
| EdgeCP | 11,316 | 94.30% | 93.60% - 95.16% | 22.67 |

## Frozen deployment points. Risk is conditional on automatic decisions.

| Rule | Auto | Review | Auto rate | Wrong | Risk |
| :-- | --: | --: | --: | --: | --: |
| binary | 12,000 | 0 | 100.00% | 912 | 7.600% |
| fixed | 8,970 | 3,030 | 74.75% | 45 | 0.502% |
| sigma | 8,593 | 3,407 | 71.61% | 11 | 0.128% |
| cp | 8,823 | 3,177 | 73.53% | 27 | 0.306% |

## Transfer of source quantiles under distribution changes.

| Domain | Valid | XY | Edge | Width (mm) | Auto | Risk |
| :-- | --: | --: | --: | --: | --: | --: |
| ID | 12,000 | 93.98% | 94.30% | 22.67 | 73.53% | 0.31% |
| S1_narrow | 2,999 | 93.80% | 94.16% | 27.34 | 70.47% | 0.24% |
| S2_long | 3,000 | 93.07% | 94.33% | 23.18 | 73.20% | 0.59% |
| S2_offset | 3,000 | 41.40% | 85.30% | 22.77 | 74.27% | 1.03% |
| S2_jump | 3,000 | 1.67% | 2.80% | 23.22 | 91.90% | 24.08% |
| S3_fast | 3,000 | 95.23% | 95.73% | 24.48 | 71.93% | 0.28% |
| S4_material | 3,000 | 13.43% | 9.20% | 22.59 | 87.90% | 13.96% |

## Edge P95 in mm on reference and hard distributions.

| Arm | Ref. valid | Ref. P95 | Hard valid | Hard P95 |
| :-- | --: | --: | --: | --: |
| Base | 11,766 | 14.069 | 5,169 | 16.709 |
| Random | 11,766 | 14.065 | 5,169 | 16.747 |
| Stratified | 11,766 | 14.080 | 5,169 | 16.746 |
| Targeted | 11,766 | 14.070 | 5,169 | 16.736 |

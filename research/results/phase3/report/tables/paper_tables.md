## Mean marginal variance in square mm, root mean variance in mm.

| Source | Normal | Along | Edge | RMS SD |
| :-- | --: | --: | --: | --: |
| detector | 17.48 | 3.63 | 17.55 | 4.19 |
| calibration | 17.76 | 16.11 | 17.76 | 4.21 |
| clock | 0.40 | 0.84 | 0.40 | 0.64 |
| contact | 4.87 | 0.17 | 5.08 | 2.25 |
| all | 40.51 | 20.74 | 40.79 | 6.39 |
| laplace | 35.77 | 20.60 | 35.85 | 5.99 |

## Parent means of edge SD and signed bias (mm), variance ratios and segment changes.

| Source | Pred. SD | MC SD | Var. ratio and CI | Bias | Switch |
| :-- | --: | --: | --: | --: | --: |
| detector | 4.025 | 4.018 | 0.993 [0.975, 1.012] | 0.012 | 5.01% |
| calibration | 4.208 | 4.195 | 0.995 [0.980, 1.009] | 0.017 | 0.81% |
| clock | 0.594 | 0.596 | 1.011 [0.993, 1.028] | -0.001 | 1.02% |
| contact | 2.214 | 2.200 | 0.986 [0.972, 1.000] | -0.007 | 1.15% |
| all | 6.321 | 6.307 | 0.997 [0.983, 1.011] | 0.025 | 6.61% |

## Per-model marginal calibration quantiles. Euclidean radius in mm.

| Seed | Target | m | k | MD | Edge | Radius |
| :-- | --: | --: | --: | --: | --: | --: |
| 732601 | 90% | 2000 | 1801 | 2.0308 | 1.5350 | 11.333 |
| 732601 | 95% | 2000 | 1901 | 2.2863 | 1.7536 | 13.063 |
| 732602 | 90% | 2000 | 1801 | 2.0500 | 1.5094 | 11.234 |
| 732602 | 95% | 2000 | 1901 | 2.3354 | 1.8234 | 13.122 |
| 732603 | 90% | 2000 | 1801 | 1.9998 | 1.5033 | 11.278 |
| 732603 | 95% | 2000 | 1901 | 2.3072 | 1.7845 | 13.030 |

## Marginal coverage and two types of 95 percent cluster intervals.

| Score | Target | Valid | Hit | Fixed cal | Refit cal |
| :-- | --: | --: | --: | --: | --: |
| MahalanobisCP | 90% | 12,000 | 88.68% | [88.13%, 89.24%] | [87.67%, 89.54%] |
| EdgeCP | 90% | 12,000 | 89.62% | [89.07%, 90.17%] | [88.68%, 90.64%] |
| MahalanobisCP | 95% | 12,000 | 93.98% | [93.56%, 94.40%] | [93.21%, 94.81%] |
| EdgeCP | 95% | 12,000 | 94.30% | [93.88%, 94.71%] | [93.60%, 95.16%] |

## Additional calibration-test pairs only. Stratified by the fixed model.

| Method | Target | Pairs | Mean | CI | Min | Max |
| :-- | --: | --: | --: | --: | --: | --: |
| MahalanobisCP | 90% | 36 | 89.80% | [89.49%, 90.09%] | 87.63% | 91.23% |
| MahalanobisCP | 95% | 36 | 94.99% | [94.77%, 95.19%] | 93.33% | 96.10% |
| EdgeCP | 90% | 36 | 89.98% | [89.70%, 90.27%] | 88.15% | 91.75% |
| EdgeCP | 95% | 36 | 94.80% | [94.58%, 95.01%] | 93.25% | 96.05% |

## Deployment in ID. Errors conditional on automation.

| Policy | Auto | Review | Share | Wrong | In-out | Out-in | Risk |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Binary | 12,000 | 0 | 100.00% | 912 | 448 | 464 | 7.600% |
| Fixed band | 8,970 | 3,030 | 74.75% | 45 | 26 | 19 | 0.502% |
| Raw SD | 8,593 | 3,407 | 71.61% | 11 | 6 | 5 | 0.128% |
| Edge CP | 8,823 | 3,177 | 73.53% | 27 | 15 | 12 | 0.306% |

## Edge CP at 95 percent. Error on the automatic subset, Wilson intervals.

| Distance | All | Auto | Wrong | Share | Risk | CI |
| :-- | --: | --: | --: | --: | --: | --: |
| [0,5) | 2346 | 223 | 25 | 9.51% | 11.21% | [7.71%, 16.03%] |
| [5,20) | 2434 | 1405 | 2 | 57.72% | 0.14% | [0.04%, 0.52%] |
| [20,50] | 2437 | 2412 | 0 | 98.97% | 0.00% | [0.00%, 0.16%] |
| (50,100] | 2425 | 2425 | 0 | 100.00% | 0.00% | [0.00%, 0.16%] |
| (100,150] | 2358 | 2358 | 0 | 100.00% | 0.00% | [0.00%, 0.16%] |

## Risk at matched automation. Zero counts use a one-sided upper limit.

| Auto | Fixed | Raw SD | CP | CP interval |
| :-- | --: | --: | --: | --: |
| 50% | 0.000% | 0.000% | 0.000% | ≤ 0.050% |
| 75% | 0.511% | 0.433% | 0.422% | [0.289%, 0.578%] |
| 90% | 3.843% | 3.824% | 3.824% | [3.417%, 4.241%] |
| 95% | 5.500% | 5.509% | 5.535% | [5.089%, 5.965%] |

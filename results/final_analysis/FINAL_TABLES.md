# Final analysis tables (generated)

## Headline, big test (n=6,000)

| Model | Exact | Within-1 | QWK | Undertriage | Overtriage | ECE | T* | Coverage | Width | Ret. urg=0 | Und. ret. urg=0 | Ret. urg=2 | Und. ret. urg=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 big (direct) | 43.90 % | 95.33 % | 0.2038 | 25.58 % | 30.52 % | 0.1746 | 3 | 90.38 % | 3.913 | 13.42 % | 5.59 % | 0.00 % | — |
| Gemma 4 E4B big (direct) | 25.65 % | 65.73 % | 0.1084 | 46.17 % | 28.18 % | 0.0564 | 12 | 89.13 % | 4.186 | 4.65 % | 69.18 % | 2.78 % | 98.80 % |
| logreg (tabular) | 62.88 % | 96.97 % | 0.3339 | 24.62 % | 12.50 % | 0.0222 | 1 | 90.03 % | 2.170 | 23.87 % | 12.50 % | 19.48 % | 14.37 % |
| histgb (tabular) | 64.58 % | 98.57 % | 0.4933 | 20.85 % | 14.57 % | 0.0162 | 1 | 85.55 % | 1.598 | 45.87 % | 13.34 % | 34.28 % | 17.11 % |

## Bootstrap 95% CI (cluster by subject, B=1000), big test

| Model | Metric | Estimate | 95% CI |
|---|---|---:|---:|
| nvfp4 | exact | 0.4390 | [0.4224, 0.4568] |
| nvfp4 | within_one | 0.9531 | [0.9462, 0.9593] |
| nvfp4 | undertriage | 0.2554 | [0.2393, 0.2727] |
| nvfp4 | coverage | 0.9035 | [0.8950, 0.9126] |
| nvfp4 | mean_width | 3.9110 | [3.8537, 3.9656] |
| gemma | exact | 0.2567 | [0.2435, 0.2698] |
| gemma | within_one | 0.6575 | [0.6414, 0.6734] |
| gemma | undertriage | 0.4608 | [0.4420, 0.4789] |
| gemma | coverage | 0.8915 | [0.8787, 0.9033] |
| gemma | mean_width | 4.1863 | [4.1467, 4.2245] |
| NVFP4-Gemma | exact | +0.1823 | [+0.1666, +0.2003] |
| NVFP4-Gemma | within_one | +0.2956 | [+0.2793, +0.3115] |
| NVFP4-Gemma | undertriage | -0.2055 | [-0.2239, -0.1892] |

## Subject-disjoint sensitivity (exclude subjects seen in both partitions)

| Model | Overlap subjects | Cal n | Test n | Exact | Within-1 | Undertriage | T* | Coverage | Width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nvfp4 | 825 | 11042 | 3044 | 43.36 % | 95.20 % | 26.68 % | 3 | 89.42 % | 3.896 |
| gemma | 825 | 11042 | 3044 | 24.90 % | 65.41 % | 47.27 % | 12 | 90.01 % | 4.202 |

## Nested calibration (T and threshold on first 10,000 of cal, evaluated on last 4,000)

| Model | T* inner | Coverage | Width | ECE |
|---|---:|---:|---:|---:|
| nvfp4 | 3 | 91.05 % | 3.961 | 0.1860 |
| gemma | 12 | 89.35 % | 4.183 | 0.0588 |

Extension (additional local models, structured decision model, hybrid stacking and ESI-1 safeguard): [IMPROVEMENT_TABLES.md](IMPROVEMENT_TABLES.md) and [../../IMPROVEMENTS_REPORT.md](../../IMPROVEMENTS_REPORT.md).

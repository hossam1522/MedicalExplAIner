# Hybrid models with out-of-fold calibration

All models use the nine tabular fields on 14,000 development and 6,000 test stays. The LLMs are NVFP4, Qwen3.6 and Gemma 4 E4B. Laya features use one held-out prediction per development stay and the normalized mean of the fold models on test. Each hybrid uses its own out-of-fold threshold.

| Model | Exact | Within-one | QWK | Undertriage | Overtriage | ECE | Coverage | Mean width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogReg + LLMs | 68.25% | 99.12% | 0.5475 | 17.50% | 14.25% | 0.0122 | 90.62% | 2.058 |
| LogReg + Laya | 69.60% | 99.07% | 0.5713 | 15.47% | 14.93% | 0.0285 | 91.58% | 2.105 |
| LogReg + LLMs + Laya | 70.27% | 99.27% | 0.5975 | 14.78% | 14.95% | 0.0086 | 90.98% | 1.971 |
| HistGB + LLMs | 69.55% | 99.15% | 0.5912 | 15.72% | 14.73% | 0.0132 | 90.52% | 2.082 |
| HistGB + Laya | 70.78% | 99.03% | 0.6060 | 14.75% | 14.47% | 0.0196 | 91.32% | 2.026 |
| HistGB + LLMs + Laya | 70.88% | 99.32% | 0.6192 | 14.63% | 14.48% | 0.0086 | 91.12% | 2.012 |

The width rule sends intervals spanning multiple levels for review. Urgency adds review of intervals containing ESI 1 or 2. Retention uses all test stays. Undertriage uses retained stays only.

| Model | Width only, retained n | Retention | Undertriage | Width or urgency, retained n | Retention | Undertriage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LogReg + LLMs | 2262 | 37.70% | 10.52% | 1832 | 30.53% | 11.63% |
| LogReg + Laya | 2169 | 36.15% | 10.05% | 1797 | 29.95% | 11.30% |
| LogReg + LLMs + Laya | 2511 | 41.85% | 9.68% | 1949 | 32.48% | 11.03% |
| HistGB + LLMs | 2343 | 39.05% | 10.24% | 1781 | 29.68% | 12.41% |
| HistGB + Laya | 2271 | 37.85% | 9.11% | 1706 | 28.43% | 10.96% |
| HistGB + LLMs + Laya | 2455 | 40.92% | 9.49% | 1799 | 29.98% | 11.40% |

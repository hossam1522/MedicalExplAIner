# Input field ablations

All comparisons use the same 6,000 test stays. The supervised models used the same 12,600 training stays. Values in parentheses are differences from the corresponding full model, computed before rounding. Rates are percentages and changes are percentage points. QWK and its change are on the quadratic kappa scale.

Exact agreement requires the recorded ESI. Within-one allows an absolute error of one level. A higher numerical prediction indicates undertriage and a lower one overtriage.

Laya predictions come from `study_laya_sft_big/test.csv` and `laya_ablations/*.csv` under `results/`. [Tabular CSV](tabular_ablations.csv) values were checked against the [unrounded JSON](tabular_ablations.json), which also supplies within-one and overtriage. LLM comparisons pair `study_*_direct_big/test.csv` with `abl_llm_no_cc/*_no_cc_test.csv`.

## Laya-SFT

| Variant | Exact | Within-one | QWK | Undertriage | Overtriage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 69.27 | 98.87 | 0.5734 | 13.97 | 16.77 |
| `no_cc` | 61.00 (-8.27) | 98.43 (-0.43) | 0.4347 (-0.1388) | 26.18 (+12.22) | 12.82 (-3.95) |
| `drop_gender` | 70.15 (+0.88) | 99.02 (+0.15) | 0.5918 (+0.0184) | 13.37 (-0.60) | 16.48 (-0.28) |
| `drop_arrival_transport` | 70.18 (+0.92) | 98.93 (+0.07) | 0.5796 (+0.0062) | 14.53 (+0.57) | 15.28 (-1.48) |
| `drop_heartrate` | 70.50 (+1.23) | 98.87 (+0.00) | 0.5852 (+0.0118) | 14.10 (+0.13) | 15.40 (-1.37) |
| `drop_resprate` | 69.63 (+0.37) | 98.83 (-0.03) | 0.5669 (-0.0065) | 14.98 (+1.02) | 15.38 (-1.38) |
| `drop_o2sat` | 69.43 (+0.17) | 98.75 (-0.12) | 0.5606 (-0.0128) | 14.72 (+0.75) | 15.85 (-0.92) |
| `drop_sbp` | 69.72 (+0.45) | 98.73 (-0.13) | 0.5742 (+0.0007) | 14.30 (+0.33) | 15.98 (-0.78) |
| `drop_dbp` | 70.03 (+0.77) | 98.95 (+0.08) | 0.5749 (+0.0014) | 13.98 (+0.02) | 15.98 (-0.78) |
| `drop_pain` | 69.78 (+0.52) | 98.82 (-0.05) | 0.5701 (-0.0034) | 13.33 (-0.63) | 16.88 (+0.12) |

## LogReg

| Variant | Exact | Within-one | QWK | Undertriage | Overtriage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 62.88 | 96.93 | 0.3320 | 24.55 | 12.57 |
| `no_cc` | 58.08 (-4.80) | 96.33 (-0.60) | 0.2199 (-0.1121) | 29.52 (+4.97) | 12.40 (-0.17) |
| `drop_gender` | 62.03 (-0.85) | 96.67 (-0.27) | 0.3058 (-0.0262) | 25.22 (+0.67) | 12.75 (+0.18) |
| `drop_arrival_transport` | 61.73 (-1.15) | 96.30 (-0.63) | 0.2685 (-0.0635) | 28.43 (+3.88) | 9.83 (-2.73) |
| `drop_heartrate` | 62.80 (-0.08) | 96.73 (-0.20) | 0.3156 (-0.0164) | 24.53 (-0.02) | 12.67 (+0.10) |
| `drop_resprate` | 61.97 (-0.92) | 96.63 (-0.30) | 0.2960 (-0.0360) | 25.37 (+0.82) | 12.67 (+0.10) |
| `drop_o2sat` | 62.87 (-0.02) | 96.93 (+0.00) | 0.3311 (-0.0009) | 24.57 (+0.02) | 12.57 (+0.00) |
| `drop_sbp` | 62.83 (-0.05) | 96.90 (-0.03) | 0.3285 (-0.0034) | 24.55 (+0.00) | 12.62 (+0.05) |
| `drop_dbp` | 62.82 (-0.07) | 96.92 (-0.02) | 0.3306 (-0.0014) | 24.58 (+0.03) | 12.60 (+0.03) |
| `drop_pain` | 61.82 (-1.07) | 96.77 (-0.17) | 0.3055 (-0.0265) | 26.05 (+1.50) | 12.13 (-0.43) |

## HistGB

| Variant | Exact | Within-one | QWK | Undertriage | Overtriage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 65.42 | 98.40 | 0.4967 | 20.47 | 14.12 |
| `no_cc` | 61.03 (-4.38) | 98.37 (-0.03) | 0.4297 (-0.0670) | 26.03 (+5.57) | 12.93 (-1.18) |
| `drop_gender` | 65.32 (-0.10) | 98.40 (+0.00) | 0.4956 (-0.0010) | 20.43 (-0.03) | 14.25 (+0.13) |
| `drop_arrival_transport` | 64.88 (-0.53) | 98.47 (+0.07) | 0.4893 (-0.0074) | 21.90 (+1.43) | 13.22 (-0.90) |
| `drop_heartrate` | 64.70 (-0.72) | 97.88 (-0.52) | 0.4497 (-0.0470) | 21.17 (+0.70) | 14.13 (+0.02) |
| `drop_resprate` | 64.50 (-0.92) | 98.38 (-0.02) | 0.4783 (-0.0184) | 21.07 (+0.60) | 14.43 (+0.32) |
| `drop_o2sat` | 64.85 (-0.57) | 98.27 (-0.13) | 0.4801 (-0.0166) | 20.83 (+0.37) | 14.32 (+0.20) |
| `drop_sbp` | 64.70 (-0.72) | 98.17 (-0.23) | 0.4677 (-0.0290) | 21.28 (+0.82) | 14.02 (-0.10) |
| `drop_dbp` | 65.33 (-0.08) | 98.42 (+0.02) | 0.4946 (-0.0020) | 20.60 (+0.13) | 14.07 (-0.05) |
| `drop_pain` | 64.65 (-0.77) | 98.37 (-0.03) | 0.4839 (-0.0128) | 21.77 (+1.30) | 13.58 (-0.53) |

## NVFP4

| Variant | Exact | Within-one | QWK | Undertriage | Overtriage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 43.90 | 95.33 | 0.2038 | 25.58 | 30.52 |
| `no_cc` | 34.83 (-9.07) | 82.58 (-12.75) | -0.0675 (-0.2713) | 36.17 (+10.58) | 29.00 (-1.52) |

## Qwen3.6

| Variant | Exact | Within-one | QWK | Undertriage | Overtriage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 41.43 | 85.15 | 0.2537 | 29.82 | 28.75 |
| `no_cc` | 19.22 (-22.22) | 54.90 (-30.25) | -0.0001 (-0.2539) | 51.45 (+21.63) | 29.33 (+0.58) |

`no_cc` omits chief complaint. Each `drop_*` variant omits the named field. Laya comparisons use a single seed. Additional seeds and subject-disjoint sensitivity are separate from these ablations.

**Table 1. Layout generation on held-out test queries** (n = 1459, library = 11657 training plans, mean ± 95% CI over queries with a valid layout)

| Metric | Value |
|---|---|
| Queries returning at least one valid layout | 100.0% |
| Boundary fit of top-1 (IoU) | 0.829 ± 0.004 |
| Scale quality of top-1 | 0.921 ± 0.003 |
| Vastu score of top-1 | 0.883 ± 0.006 |
| Room-type similarity to the real layout, top-1 (native orientation) | 0.197 ± 0.008 |
| Room-type similarity to the real layout, closest retrievable (upper bound) | 0.659 ± 0.009 |
| Queries with a near-duplicate in training (closest similarity >= 0.9) | 9.2% |
| Boundary fit / Vastu excluding those (n = 1325) | 0.827 ± 0.004 / 0.884 ± 0.006 |
| Search time per query (s) | 18.1 ± 0.6 |

**Table 2. Ablation** (same 1456 queries for every row, mean ± 95% CI of the top-1 result)

| Variant | Valid layout returned | Vastu | Fit (IoU) | Scale quality |
|---|---|---|---|---|
| Full system | 100.0% | 0.884 ± 0.006 | 0.829 ± 0.004 | 0.922 ± 0.003 |
| No Vastu in ranking | 100.0% | 0.280 ± 0.012 | 0.904 ± 0.004 | 0.946 ± 0.002 |
| No orientation search (0° only) | 99.8% | 0.821 ± 0.007 | 0.799 ± 0.004 | 0.883 ± 0.004 |
| Random valid layout | 100.0% | 0.301 ± 0.012 | 0.815 ± 0.004 | 0.918 ± 0.003 |
| Real test plans, native orientation | - | 0.243 ± 0.010 | - | - |

Paired Vastu difference, full system minus variant (positive = full system better):

| Variant | Mean difference ± 95% CI |
|---|---|
| No Vastu in ranking | 0.604 ± 0.013 |
| No orientation search (0° only) | 0.064 ± 0.006 |
| Random valid layout | 0.583 ± 0.013 |

**Table 3. Results by number of bedrooms**

| Bedrooms | Queries | Valid layout returned | Vastu of top-1 |
|---|---|---|---|
| 1 | 139 | 100.0% | 0.857 ± 0.022 |
| 2 | 714 | 100.0% | 0.914 ± 0.007 |
| 3 | 538 | 100.0% | 0.869 ± 0.009 |
| 4+ | 68 | 100.0% | 0.724 ± 0.041 |

**Table 4. Plot-boundary extraction** (IoU between the extracted and true outline, in metres)

| Drawing style | n | Failed | Mean IoU ± CI | Median | 10th pct | IoU >= 0.90 |
|---|---|---|---|---|---|---|
| Clean outline | 1000 | 0.0% | 0.974 ± 0.001 | 0.982 | 0.940 | 99.0% |
| + dimension arrows and text | 1000 | 0.0% | 0.974 ± 0.001 | 0.982 | 0.940 | 99.0% |
| + tilt, noise, blur | 1000 | 0.0% | 0.961 ± 0.002 | 0.967 | 0.926 | 97.0% |
| Outline with a gap | 1000 | 0.0% | 0.974 ± 0.001 | 0.982 | 0.940 | 99.0% |
| Filled shape, no outline | 1000 | 0.0% | 0.979 ± 0.002 | 0.989 | 0.943 | 98.5% |
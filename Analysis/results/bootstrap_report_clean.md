# Bootstrap report_clean

B = 10000; hierarchical (250 documents x 3 seeds); paired documents; Holm within family. UNCLEAR included (as in the official evaluator runs).

## G1: generative CPT vs base control

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|cima_e1 | gen|llama2|base_control | 0.92 | 8.83 | -7.91 | [-15.95, -1.46] | 0.1674 |
| gen|llama2|cima_e2 | gen|llama2|base_control | 2.33 | 8.83 | -6.49 | [-14.53, +0.11] | 0.8265 |
| gen|llama2|fda_e1 | gen|llama2|base_control | 2.42 | 8.83 | -6.41 | [-15.00, +1.29] | 1.0000 |
| gen|llama2|fda_e2 | gen|llama2|base_control | 0.57 | 8.83 | -8.26 | [-16.10, -1.95] | 0.0620 |
| gen|llama2|cimafda_e1 | gen|llama2|base_control | 4.51 | 8.83 | -4.32 | [-12.89, +3.31] | 1.0000 |
| gen|llama2|cimafda_e2 | gen|llama2|base_control | 0.04 | 8.83 | -8.79 | [-16.59, -2.49] | 0.0024 * |
| gen|llama3|cima_e1 | gen|llama3|base_control | 61.35 | 64.94 | -3.59 | [-7.81, +0.48] | 1.0000 |
| gen|llama3|cima_e2 | gen|llama3|base_control | 54.86 | 64.94 | -10.08 | [-15.65, -4.99] | 0.0024 * |
| gen|llama3|fda_e1 | gen|llama3|base_control | 62.01 | 64.94 | -2.93 | [-5.80, -0.08] | 0.7056 |
| gen|llama3|fda_e2 | gen|llama3|base_control | 58.87 | 64.94 | -6.07 | [-10.84, -1.75] | 0.0817 |
| gen|llama3|cimafda_e1 | gen|llama3|base_control | 59.77 | 64.94 | -5.17 | [-8.20, -2.15] | 0.0231 * |
| gen|llama3|cimafda_e2 | gen|llama3|base_control | 57.66 | 64.94 | -7.28 | [-12.02, -3.32] | 0.0066 * |
| gen|llama3_1|cima_e1 | gen|llama3_1|base_control | 65.83 | 68.59 | -2.76 | [-6.39, +0.55] | 1.0000 |
| gen|llama3_1|cima_e2 | gen|llama3_1|base_control | 66.21 | 68.59 | -2.38 | [-5.98, +1.00] | 1.0000 |
| gen|llama3_1|fda_e1 | gen|llama3_1|base_control | 65.57 | 68.59 | -3.02 | [-6.92, +0.66] | 1.0000 |
| gen|llama3_1|fda_e2 | gen|llama3_1|base_control | 66.12 | 68.59 | -2.47 | [-5.28, +0.64] | 1.0000 |
| gen|llama3_1|cimafda_e1 | gen|llama3_1|base_control | 64.02 | 68.59 | -4.57 | [-8.45, -0.96] | 0.2465 |
| gen|llama3_1|cimafda_e2 | gen|llama3_1|base_control | 65.77 | 68.59 | -2.82 | [-5.94, +0.31] | 1.0000 |
| gen|llama3_2|cima_e1 | gen|llama3_2|base_control | 61.33 | 63.26 | -1.93 | [-5.22, +1.30] | 1.0000 |
| gen|llama3_2|cima_e2 | gen|llama3_2|base_control | 61.18 | 63.26 | -2.08 | [-4.79, +0.48] | 1.0000 |
| gen|llama3_2|fda_e1 | gen|llama3_2|base_control | 60.58 | 63.26 | -2.69 | [-6.97, +1.04] | 1.0000 |
| gen|llama3_2|fda_e2 | gen|llama3_2|base_control | 64.23 | 63.26 | +0.97 | [-2.88, +5.15] | 1.0000 |
| gen|llama3_2|cimafda_e1 | gen|llama3_2|base_control | 63.93 | 63.26 | +0.67 | [-1.87, +2.90] | 1.0000 |
| gen|llama3_2|cimafda_e2 | gen|llama3_2|base_control | 62.62 | 63.26 | -0.64 | [-3.88, +2.09] | 1.0000 |

## T1: token-cls CPT vs matched baseline

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|cima_e1 | tc|llama2|baseline | 75.28 | 75.21 | +0.06 | [-1.26, +1.35] | 1.0000 |
| tc|llama2|cima_e2 | tc|llama2|baseline | 75.36 | 75.21 | +0.15 | [-1.39, +1.67] | 1.0000 |
| tc|llama2|fda_e1 | tc|llama2|baseline | 75.15 | 75.21 | -0.06 | [-1.30, +1.21] | 1.0000 |
| tc|llama2|fda_e2 | tc|llama2|baseline | 75.16 | 75.21 | -0.05 | [-1.39, +1.28] | 1.0000 |
| tc|llama2|cimafda_e1 | tc|llama2|baseline | 75.52 | 75.21 | +0.31 | [-0.95, +1.55] | 1.0000 |
| tc|llama2|cimafda_e2 | tc|llama2|baseline | 75.26 | 75.21 | +0.05 | [-1.25, +1.38] | 1.0000 |
| tc|llama3|cima_e1 | tc|llama3|baseline | 73.96 | 74.46 | -0.50 | [-2.19, +1.27] | 1.0000 |
| tc|llama3|cima_e2 | tc|llama3|baseline | 73.20 | 74.46 | -1.26 | [-3.15, +0.73] | 1.0000 |
| tc|llama3|fda_e1 | tc|llama3|baseline | 73.19 | 74.46 | -1.28 | [-3.10, +0.55] | 1.0000 |
| tc|llama3|fda_e2 | tc|llama3|baseline | 72.57 | 74.46 | -1.90 | [-3.68, -0.05] | 1.0000 |
| tc|llama3|cimafda_e1 | tc|llama3|baseline | 74.51 | 74.46 | +0.05 | [-1.77, +1.93] | 1.0000 |
| tc|llama3|cimafda_e2 | tc|llama3|baseline | 73.85 | 74.46 | -0.61 | [-2.41, +1.24] | 1.0000 |
| tc|llama3_1|cima_e1 | tc|llama3_1|baseline | 74.98 | 74.81 | +0.17 | [-1.29, +1.49] | 1.0000 |
| tc|llama3_1|cima_e2 | tc|llama3_1|baseline | 73.81 | 74.81 | -1.01 | [-2.43, +0.39] | 1.0000 |
| tc|llama3_1|fda_e1 | tc|llama3_1|baseline | 73.77 | 74.81 | -1.04 | [-2.69, +0.52] | 1.0000 |
| tc|llama3_1|fda_e2 | tc|llama3_1|baseline | 73.67 | 74.81 | -1.14 | [-2.48, +0.19] | 1.0000 |
| tc|llama3_1|cimafda_e1 | tc|llama3_1|baseline | 73.83 | 74.81 | -0.98 | [-2.39, +0.42] | 1.0000 |
| tc|llama3_1|cimafda_e2 | tc|llama3_1|baseline | 73.87 | 74.81 | -0.95 | [-2.32, +0.37] | 1.0000 |
| tc|llama3_2|cima_e1 | tc|llama3_2|baseline | 72.60 | 72.25 | +0.35 | [-1.34, +2.12] | 1.0000 |
| tc|llama3_2|cima_e2 | tc|llama3_2|baseline | 72.40 | 72.25 | +0.16 | [-1.66, +1.98] | 1.0000 |
| tc|llama3_2|fda_e1 | tc|llama3_2|baseline | 72.30 | 72.25 | +0.05 | [-2.01, +2.11] | 1.0000 |
| tc|llama3_2|fda_e2 | tc|llama3_2|baseline | 71.67 | 72.25 | -0.58 | [-2.56, +1.46] | 1.0000 |
| tc|llama3_2|cimafda_e1 | tc|llama3_2|baseline | 72.14 | 72.25 | -0.11 | [-1.76, +1.66] | 1.0000 |
| tc|llama3_2|cimafda_e2 | tc|llama3_2|baseline | 71.83 | 72.25 | -0.42 | [-1.98, +1.30] | 1.0000 |

## C1: controls

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|instruct30 | gen|llama2|base_control | 34.69 | 8.83 | +25.86 | [+17.30, +34.56] | 0.0008 * |
| gen|llama2|instruct6 | gen|llama2|instruct30 | 22.35 | 34.69 | -12.34 | [-23.24, -2.02] | 0.0572 |
| gen|llama3|instruct30 | gen|llama3|base_control | 64.37 | 64.94 | -0.57 | [-4.26, +2.76] | 1.0000 |
| gen|llama3|instruct6 | gen|llama3|instruct30 | 48.44 | 64.37 | -15.93 | [-20.38, -11.47] | 0.0008 * |
| gen|llama3_1|instruct30 | gen|llama3_1|base_control | 68.71 | 68.59 | +0.12 | [-2.82, +3.39] | 1.0000 |
| gen|llama3_1|instruct6 | gen|llama3_1|instruct30 | 58.68 | 68.71 | -10.03 | [-16.41, -3.29] | 0.0045 * |
| gen|llama3_2|instruct30 | gen|llama3_2|base_control | 64.70 | 63.26 | +1.44 | [-0.93, +3.88] | 0.6465 |
| gen|llama3_2|instruct6 | gen|llama3_2|instruct30 | 57.73 | 64.70 | -6.97 | [-11.31, -3.21] | 0.0018 * |

## P1: paradigm (best of each)

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|cimafda_e1 | gen|llama2|cimafda_e1 | 75.52 | 4.51 | +71.01 | [+65.79, +75.51] | 0.0005 * |
| tc|llama3|cimafda_e1 | gen|llama3|fda_e1 | 74.51 | 62.01 | +12.50 | [+7.23, +18.05] | 0.0005 * |
| tc|llama3_1|cima_e1 | gen|llama3_1|cima_e2 | 74.98 | 66.21 | +8.77 | [+3.53, +14.37] | 0.0005 * |
| tc|llama3_2|cima_e1 | gen|llama3_2|fda_e2 | 72.60 | 64.23 | +8.37 | [+4.11, +13.21] | 0.0005 * |
| tc|encoder|roberta_bio_clin | tc|llama2|cimafda_e1 | 91.29 | 75.52 | +15.77 | [+13.79, +17.87] | 0.0005 * |

## N1: new backbones (E7)

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|salamandra_7b|baseline | tc|llama2|cimafda_e1 | 80.39 | 75.52 | +4.87 | [+3.16, +6.60] | 0.0006 * |
| tc|qwen3_8b|baseline | tc|llama2|cimafda_e1 | 75.55 | 75.52 | +0.02 | [-1.55, +1.58] | 0.9939 |
| tc|encoder|roberta_bio_clin | tc|salamandra_7b|baseline | 91.29 | 80.39 | +10.90 | [+8.89, +12.94] | 0.0006 * |
| gen|qwen3_8b|base_control | gen|llama3_1|base_control | 62.28 | 68.59 | -6.31 | [-11.43, -1.71] | 0.0162 * |
| tc|qwen3_8b|baseline | gen|qwen3_8b|base_control | 75.55 | 62.28 | +13.26 | [+6.84, +19.69] | 0.0006 * |
| tc|salamandra_7b|baseline | gen|salamandra_7b|base_control | 80.39 | 0.35 | +80.04 | [+77.80, +82.15] | 0.0006 * |


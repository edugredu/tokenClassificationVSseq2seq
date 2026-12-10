# Bootstrap report_clean_noUNCLEAR

B = 10000; hierarchical (250 documents x 3 seeds); paired documents; Holm within family. UNCLEAR excluded.

## G1: generative CPT vs base control

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|cima_e1 | gen|llama2|base_control | 0.93 | 9.02 | -8.09 | [-16.28, -1.50] | 0.1488 |
| gen|llama2|cima_e2 | gen|llama2|base_control | 2.38 | 9.02 | -6.64 | [-14.84, +0.11] | 0.6721 |
| gen|llama2|fda_e1 | gen|llama2|base_control | 2.47 | 9.02 | -6.55 | [-15.25, +1.34] | 0.6721 |
| gen|llama2|fda_e2 | gen|llama2|base_control | 0.58 | 9.02 | -8.44 | [-16.49, -2.00] | 0.0589 |
| gen|llama2|cimafda_e1 | gen|llama2|base_control | 4.57 | 9.02 | -4.45 | [-13.19, +3.33] | 1.0000 |
| gen|llama2|cimafda_e2 | gen|llama2|base_control | 0.04 | 9.02 | -8.98 | [-16.96, -2.53] | 0.0024 * |
| gen|llama3|cima_e1 | gen|llama3|base_control | 63.47 | 67.37 | -3.91 | [-8.09, +0.03] | 0.6721 |
| gen|llama3|cima_e2 | gen|llama3|base_control | 57.35 | 67.37 | -10.02 | [-16.19, -4.64] | 0.0024 * |
| gen|llama3|fda_e1 | gen|llama3|base_control | 64.41 | 67.37 | -2.97 | [-5.73, -0.30] | 0.4845 |
| gen|llama3|fda_e2 | gen|llama3|base_control | 60.84 | 67.37 | -6.53 | [-11.14, -2.46] | 0.0300 * |
| gen|llama3|cimafda_e1 | gen|llama3|base_control | 61.89 | 67.37 | -5.49 | [-8.56, -2.58] | 0.0063 * |
| gen|llama3|cimafda_e2 | gen|llama3|base_control | 59.74 | 67.37 | -7.64 | [-12.88, -3.41] | 0.0024 * |
| gen|llama3_1|cima_e1 | gen|llama3_1|base_control | 67.14 | 70.20 | -3.06 | [-6.67, +0.06] | 0.6721 |
| gen|llama3_1|cima_e2 | gen|llama3_1|base_control | 67.57 | 70.20 | -2.63 | [-6.24, +0.64] | 0.6721 |
| gen|llama3_1|fda_e1 | gen|llama3_1|base_control | 67.06 | 70.20 | -3.14 | [-6.71, +0.18] | 0.6721 |
| gen|llama3_1|fda_e2 | gen|llama3_1|base_control | 67.34 | 70.20 | -2.86 | [-5.62, +0.11] | 0.6721 |
| gen|llama3_1|cimafda_e1 | gen|llama3_1|base_control | 65.21 | 70.20 | -5.00 | [-8.78, -1.55] | 0.0918 |
| gen|llama3_1|cimafda_e2 | gen|llama3_1|base_control | 66.91 | 70.20 | -3.29 | [-6.31, -0.35] | 0.4845 |
| gen|llama3_2|cima_e1 | gen|llama3_2|base_control | 62.25 | 65.22 | -2.97 | [-6.49, +0.40] | 0.6721 |
| gen|llama3_2|cima_e2 | gen|llama3_2|base_control | 61.88 | 65.22 | -3.34 | [-6.00, -0.88] | 0.1275 |
| gen|llama3_2|fda_e1 | gen|llama3_2|base_control | 61.91 | 65.22 | -3.31 | [-7.72, +0.34] | 0.6721 |
| gen|llama3_2|fda_e2 | gen|llama3_2|base_control | 65.06 | 65.22 | -0.16 | [-3.98, +4.11] | 1.0000 |
| gen|llama3_2|cimafda_e1 | gen|llama3_2|base_control | 64.80 | 65.22 | -0.42 | [-3.00, +1.71] | 1.0000 |
| gen|llama3_2|cimafda_e2 | gen|llama3_2|base_control | 63.74 | 65.22 | -1.49 | [-4.87, +1.29] | 1.0000 |

## T1: token-cls CPT vs matched baseline

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|cima_e1 | tc|llama2|baseline | 75.51 | 75.47 | +0.04 | [-1.32, +1.38] | 1.0000 |
| tc|llama2|cima_e2 | tc|llama2|baseline | 75.55 | 75.47 | +0.08 | [-1.48, +1.65] | 1.0000 |
| tc|llama2|fda_e1 | tc|llama2|baseline | 75.37 | 75.47 | -0.10 | [-1.36, +1.20] | 1.0000 |
| tc|llama2|fda_e2 | tc|llama2|baseline | 75.38 | 75.47 | -0.08 | [-1.48, +1.30] | 1.0000 |
| tc|llama2|cimafda_e1 | tc|llama2|baseline | 75.67 | 75.47 | +0.20 | [-1.06, +1.46] | 1.0000 |
| tc|llama2|cimafda_e2 | tc|llama2|baseline | 75.37 | 75.47 | -0.10 | [-1.42, +1.26] | 1.0000 |
| tc|llama3|cima_e1 | tc|llama3|baseline | 74.29 | 74.82 | -0.53 | [-2.18, +1.23] | 1.0000 |
| tc|llama3|cima_e2 | tc|llama3|baseline | 73.59 | 74.82 | -1.24 | [-3.13, +0.78] | 1.0000 |
| tc|llama3|fda_e1 | tc|llama3|baseline | 73.54 | 74.82 | -1.29 | [-3.09, +0.51] | 1.0000 |
| tc|llama3|fda_e2 | tc|llama3|baseline | 72.82 | 74.82 | -2.00 | [-3.78, -0.14] | 0.8760 |
| tc|llama3|cimafda_e1 | tc|llama3|baseline | 74.80 | 74.82 | -0.02 | [-1.83, +1.89] | 1.0000 |
| tc|llama3|cimafda_e2 | tc|llama3|baseline | 74.17 | 74.82 | -0.65 | [-2.45, +1.21] | 1.0000 |
| tc|llama3_1|cima_e1 | tc|llama3_1|baseline | 75.20 | 75.20 | -0.00 | [-1.43, +1.29] | 1.0000 |
| tc|llama3_1|cima_e2 | tc|llama3_1|baseline | 74.07 | 75.20 | -1.13 | [-2.55, +0.24] | 1.0000 |
| tc|llama3_1|fda_e1 | tc|llama3_1|baseline | 74.12 | 75.20 | -1.08 | [-2.70, +0.45] | 1.0000 |
| tc|llama3_1|fda_e2 | tc|llama3_1|baseline | 73.93 | 75.20 | -1.27 | [-2.57, +0.01] | 1.0000 |
| tc|llama3_1|cimafda_e1 | tc|llama3_1|baseline | 74.07 | 75.20 | -1.13 | [-2.45, +0.19] | 1.0000 |
| tc|llama3_1|cimafda_e2 | tc|llama3_1|baseline | 74.05 | 75.20 | -1.14 | [-2.48, +0.13] | 1.0000 |
| tc|llama3_2|cima_e1 | tc|llama3_2|baseline | 72.96 | 72.63 | +0.33 | [-1.31, +2.05] | 1.0000 |
| tc|llama3_2|cima_e2 | tc|llama3_2|baseline | 72.81 | 72.63 | +0.18 | [-1.59, +1.98] | 1.0000 |
| tc|llama3_2|fda_e1 | tc|llama3_2|baseline | 72.69 | 72.63 | +0.05 | [-1.93, +2.04] | 1.0000 |
| tc|llama3_2|fda_e2 | tc|llama3_2|baseline | 72.04 | 72.63 | -0.60 | [-2.48, +1.37] | 1.0000 |
| tc|llama3_2|cimafda_e1 | tc|llama3_2|baseline | 72.50 | 72.63 | -0.13 | [-1.71, +1.57] | 1.0000 |
| tc|llama3_2|cimafda_e2 | tc|llama3_2|baseline | 72.17 | 72.63 | -0.46 | [-1.97, +1.23] | 1.0000 |

## C1: controls

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|instruct30 | gen|llama2|base_control | 35.23 | 9.02 | +26.21 | [+17.41, +35.07] | 0.0008 * |
| gen|llama2|instruct6 | gen|llama2|instruct30 | 22.72 | 35.23 | -12.51 | [-23.57, -2.08] | 0.0596 |
| gen|llama3|instruct30 | gen|llama3|base_control | 66.77 | 67.37 | -0.60 | [-4.11, +2.53] | 1.0000 |
| gen|llama3|instruct6 | gen|llama3|instruct30 | 48.98 | 66.77 | -17.79 | [-22.20, -13.50] | 0.0008 * |
| gen|llama3_1|instruct30 | gen|llama3_1|base_control | 70.26 | 70.20 | +0.06 | [-2.82, +3.13] | 1.0000 |
| gen|llama3_1|instruct6 | gen|llama3_1|instruct30 | 59.54 | 70.26 | -10.72 | [-17.46, -3.72] | 0.0045 * |
| gen|llama3_2|instruct30 | gen|llama3_2|base_control | 65.55 | 65.22 | +0.33 | [-1.97, +2.63] | 1.0000 |
| gen|llama3_2|instruct6 | gen|llama3_2|instruct30 | 58.87 | 65.55 | -6.68 | [-11.09, -2.90] | 0.0018 * |

## P1: paradigm (best of each)

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|cimafda_e1 | gen|llama2|cimafda_e1 | 75.67 | 4.57 | +71.10 | [+65.84, +75.62] | 0.0005 * |
| tc|llama3|cimafda_e1 | gen|llama3|fda_e1 | 74.80 | 64.41 | +10.39 | [+4.96, +16.17] | 0.0005 * |
| tc|llama3_1|cima_e1 | gen|llama3_1|cima_e2 | 75.20 | 67.57 | +7.63 | [+2.28, +13.32] | 0.0037 * |
| tc|llama3_2|cima_e1 | gen|llama3_2|fda_e2 | 72.96 | 65.06 | +7.90 | [+3.58, +12.82] | 0.0005 * |
| tc|encoder|roberta_bio_clin | tc|llama2|cimafda_e1 | 91.48 | 75.67 | +15.81 | [+13.82, +17.89] | 0.0005 * |

## N1: new backbones (E7)

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|salamandra_7b|baseline | tc|llama2|cimafda_e1 | 80.70 | 75.67 | +5.03 | [+3.30, +6.77] | 0.0006 * |
| tc|qwen3_8b|baseline | tc|llama2|cimafda_e1 | 75.74 | 75.67 | +0.07 | [-1.49, +1.62] | 0.9469 |
| tc|encoder|roberta_bio_clin | tc|salamandra_7b|baseline | 91.48 | 80.70 | +10.78 | [+8.78, +12.82] | 0.0006 * |
| gen|qwen3_8b|base_control | gen|llama3_1|base_control | 62.71 | 70.20 | -7.49 | [-12.62, -2.95] | 0.0034 * |
| tc|qwen3_8b|baseline | gen|qwen3_8b|base_control | 75.74 | 62.71 | +13.03 | [+6.51, +19.56] | 0.0006 * |
| tc|salamandra_7b|baseline | gen|salamandra_7b|base_control | 80.70 | 0.36 | +80.34 | [+78.12, +82.45] | 0.0006 * |


# Bootstrap report_clean_noUNCLEAR

B = 10000; hierarchical (250 documents x 3 seeds); paired documents; Holm within family. UNCLEAR excluded (official 3-class PharmaCoNER scoring).

## G1: generative CPT vs base control

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|cima_e1 | gen|llama2|base_control | 0.93 | 9.35 | -8.42 | [-16.28, -1.50] | 0.1488 |
| gen|llama2|cima_e2 | gen|llama2|base_control | 2.38 | 9.35 | -6.97 | [-14.84, +0.11] | 0.6721 |
| gen|llama2|fda_e1 | gen|llama2|base_control | 2.63 | 9.35 | -6.72 | [-15.25, +1.34] | 0.6721 |
| gen|llama2|fda_e2 | gen|llama2|base_control | 0.58 | 9.35 | -8.77 | [-16.49, -2.00] | 0.0589 |
| gen|llama2|cimafda_e1 | gen|llama2|base_control | 4.66 | 9.35 | -4.69 | [-13.19, +3.33] | 1.0000 |
| gen|llama2|cimafda_e2 | gen|llama2|base_control | 0.04 | 9.35 | -9.31 | [-16.96, -2.53] | 0.0024 * |
| gen|llama3|cima_e1 | gen|llama3|base_control | 63.54 | 67.37 | -3.83 | [-8.09, +0.03] | 0.6721 |
| gen|llama3|cima_e2 | gen|llama3|base_control | 57.53 | 67.37 | -9.84 | [-16.19, -4.64] | 0.0024 * |
| gen|llama3|fda_e1 | gen|llama3|base_control | 64.41 | 67.37 | -2.96 | [-5.73, -0.30] | 0.4845 |
| gen|llama3|fda_e2 | gen|llama3|base_control | 60.90 | 67.37 | -6.47 | [-11.14, -2.46] | 0.0300 * |
| gen|llama3|cimafda_e1 | gen|llama3|base_control | 61.89 | 67.37 | -5.49 | [-8.56, -2.58] | 0.0063 * |
| gen|llama3|cimafda_e2 | gen|llama3|base_control | 59.75 | 67.37 | -7.62 | [-12.88, -3.41] | 0.0024 * |
| gen|llama3_1|cima_e1 | gen|llama3_1|base_control | 67.14 | 70.20 | -3.06 | [-6.67, +0.06] | 0.6721 |
| gen|llama3_1|cima_e2 | gen|llama3_1|base_control | 67.57 | 70.20 | -2.63 | [-6.24, +0.64] | 0.6721 |
| gen|llama3_1|fda_e1 | gen|llama3_1|base_control | 67.06 | 70.20 | -3.14 | [-6.71, +0.18] | 0.6721 |
| gen|llama3_1|fda_e2 | gen|llama3_1|base_control | 67.34 | 70.20 | -2.86 | [-5.62, +0.11] | 0.6721 |
| gen|llama3_1|cimafda_e1 | gen|llama3_1|base_control | 65.21 | 70.20 | -4.99 | [-8.78, -1.55] | 0.0918 |
| gen|llama3_1|cimafda_e2 | gen|llama3_1|base_control | 66.92 | 70.20 | -3.28 | [-6.31, -0.35] | 0.4845 |
| gen|llama3_2|cima_e1 | gen|llama3_2|base_control | 62.26 | 65.23 | -2.97 | [-6.49, +0.40] | 0.6721 |
| gen|llama3_2|cima_e2 | gen|llama3_2|base_control | 61.89 | 65.23 | -3.34 | [-6.00, -0.88] | 0.1275 |
| gen|llama3_2|fda_e1 | gen|llama3_2|base_control | 61.94 | 65.23 | -3.28 | [-7.72, +0.34] | 0.6721 |
| gen|llama3_2|fda_e2 | gen|llama3_2|base_control | 65.09 | 65.23 | -0.14 | [-3.98, +4.11] | 1.0000 |
| gen|llama3_2|cimafda_e1 | gen|llama3_2|base_control | 64.81 | 65.23 | -0.42 | [-3.00, +1.71] | 1.0000 |
| gen|llama3_2|cimafda_e2 | gen|llama3_2|base_control | 63.76 | 65.23 | -1.47 | [-4.87, +1.29] | 1.0000 |

## T1: token-cls CPT vs matched baseline

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|cima_e1 | tc|llama2|baseline | 75.51 | 75.47 | +0.05 | [-1.32, +1.38] | 1.0000 |
| tc|llama2|cima_e2 | tc|llama2|baseline | 75.55 | 75.47 | +0.08 | [-1.48, +1.65] | 1.0000 |
| tc|llama2|fda_e1 | tc|llama2|baseline | 75.37 | 75.47 | -0.10 | [-1.36, +1.20] | 1.0000 |
| tc|llama2|fda_e2 | tc|llama2|baseline | 75.38 | 75.47 | -0.09 | [-1.48, +1.30] | 1.0000 |
| tc|llama2|cimafda_e1 | tc|llama2|baseline | 75.67 | 75.47 | +0.20 | [-1.06, +1.46] | 1.0000 |
| tc|llama2|cimafda_e2 | tc|llama2|baseline | 75.37 | 75.47 | -0.10 | [-1.42, +1.26] | 1.0000 |
| tc|llama3|cima_e1 | tc|llama3|baseline | 74.30 | 74.83 | -0.53 | [-2.18, +1.23] | 1.0000 |
| tc|llama3|cima_e2 | tc|llama3|baseline | 73.59 | 74.83 | -1.24 | [-3.13, +0.78] | 1.0000 |
| tc|llama3|fda_e1 | tc|llama3|baseline | 73.54 | 74.83 | -1.29 | [-3.09, +0.51] | 1.0000 |
| tc|llama3|fda_e2 | tc|llama3|baseline | 72.83 | 74.83 | -2.00 | [-3.78, -0.14] | 0.8760 |
| tc|llama3|cimafda_e1 | tc|llama3|baseline | 74.80 | 74.83 | -0.03 | [-1.83, +1.89] | 1.0000 |
| tc|llama3|cimafda_e2 | tc|llama3|baseline | 74.17 | 74.83 | -0.66 | [-2.45, +1.21] | 1.0000 |
| tc|llama3_1|cima_e1 | tc|llama3_1|baseline | 75.20 | 75.19 | +0.01 | [-1.43, +1.29] | 1.0000 |
| tc|llama3_1|cima_e2 | tc|llama3_1|baseline | 74.07 | 75.19 | -1.13 | [-2.55, +0.24] | 1.0000 |
| tc|llama3_1|fda_e1 | tc|llama3_1|baseline | 74.13 | 75.19 | -1.07 | [-2.70, +0.45] | 1.0000 |
| tc|llama3_1|fda_e2 | tc|llama3_1|baseline | 73.93 | 75.19 | -1.26 | [-2.57, +0.01] | 1.0000 |
| tc|llama3_1|cimafda_e1 | tc|llama3_1|baseline | 74.07 | 75.19 | -1.12 | [-2.45, +0.19] | 1.0000 |
| tc|llama3_1|cimafda_e2 | tc|llama3_1|baseline | 74.05 | 75.19 | -1.14 | [-2.48, +0.13] | 1.0000 |
| tc|llama3_2|cima_e1 | tc|llama3_2|baseline | 72.96 | 72.63 | +0.33 | [-1.31, +2.05] | 1.0000 |
| tc|llama3_2|cima_e2 | tc|llama3_2|baseline | 72.81 | 72.63 | +0.18 | [-1.59, +1.98] | 1.0000 |
| tc|llama3_2|fda_e1 | tc|llama3_2|baseline | 72.69 | 72.63 | +0.06 | [-1.93, +2.04] | 1.0000 |
| tc|llama3_2|fda_e2 | tc|llama3_2|baseline | 72.04 | 72.63 | -0.59 | [-2.48, +1.37] | 1.0000 |
| tc|llama3_2|cimafda_e1 | tc|llama3_2|baseline | 72.50 | 72.63 | -0.13 | [-1.71, +1.57] | 1.0000 |
| tc|llama3_2|cimafda_e2 | tc|llama3_2|baseline | 72.17 | 72.63 | -0.46 | [-1.97, +1.23] | 1.0000 |

## C1: controls

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|instruct30 | gen|llama2|base_control | 35.24 | 9.35 | +25.89 | [+17.41, +35.07] | 0.0008 * |
| gen|llama2|instruct6 | gen|llama2|instruct30 | 23.41 | 35.24 | -11.83 | [-23.57, -2.08] | 0.0596 |
| gen|llama3|instruct30 | gen|llama3|base_control | 66.77 | 67.37 | -0.60 | [-4.11, +2.53] | 1.0000 |
| gen|llama3|instruct6 | gen|llama3|instruct30 | 48.99 | 66.77 | -17.79 | [-22.20, -13.50] | 0.0008 * |
| gen|llama3_1|instruct30 | gen|llama3_1|base_control | 70.27 | 70.20 | +0.07 | [-2.82, +3.13] | 1.0000 |
| gen|llama3_1|instruct6 | gen|llama3_1|instruct30 | 59.74 | 70.27 | -10.53 | [-17.46, -3.72] | 0.0045 * |
| gen|llama3_2|instruct30 | gen|llama3_2|base_control | 65.56 | 65.23 | +0.33 | [-1.97, +2.63] | 1.0000 |
| gen|llama3_2|instruct6 | gen|llama3_2|instruct30 | 58.92 | 65.56 | -6.64 | [-11.09, -2.90] | 0.0018 * |

## P1: paradigm, no CPT

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|baseline | gen|llama2|base_control | 75.47 | 9.35 | +66.12 | [+58.20, +73.39] | 0.0006 * |
| tc|llama3|baseline | gen|llama3|base_control | 74.83 | 67.37 | +7.46 | [+2.10, +13.22] | 0.0106 * |
| tc|llama3_1|baseline | gen|llama3_1|base_control | 75.19 | 70.20 | +4.99 | [-0.42, +10.77] | 0.0715 |
| tc|llama3_2|baseline | gen|llama3_2|base_control | 72.63 | 65.23 | +7.40 | [+2.63, +12.51] | 0.0057 * |
| tc|qwen3_8b|baseline | gen|qwen3_8b|base_control | 75.74 | 62.71 | +13.03 | [+6.53, +19.56] | 0.0006 * |
| tc|salamandra_7b|baseline | gen|salamandra_7b|base_control | 80.70 | 0.36 | +80.34 | [+78.13, +82.46] | 0.0006 * |

## N1: backbones vs Llama 3.1 and encoder

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|salamandra_7b|baseline | tc|llama3_1|baseline | 80.70 | 75.19 | +5.51 | [+3.69, +7.37] | 0.0005 * |
| tc|qwen3_8b|baseline | tc|llama3_1|baseline | 75.74 | 75.19 | +0.55 | [-0.79, +1.89] | 0.4171 |
| gen|qwen3_8b|base_control | gen|llama3_1|base_control | 62.71 | 70.20 | -7.49 | [-12.45, -2.92] | 0.0030 * |
| tc|encoder|roberta_bio_clin | tc|llama3_1|baseline | 91.48 | 75.19 | +16.28 | [+14.10, +18.57] | 0.0005 * |
| tc|encoder|roberta_bio_clin | tc|salamandra_7b|baseline | 91.48 | 80.70 | +10.77 | [+8.81, +12.82] | 0.0005 * |


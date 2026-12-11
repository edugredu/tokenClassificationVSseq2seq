# Bootstrap report_clean_noUNCLEAR_commongold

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
| tc|llama2|cima_e1 | tc|llama2|baseline | 74.62 | 74.57 | +0.05 | [-1.30, +1.37] | 1.0000 |
| tc|llama2|cima_e2 | tc|llama2|baseline | 74.65 | 74.57 | +0.09 | [-1.46, +1.64] | 1.0000 |
| tc|llama2|fda_e1 | tc|llama2|baseline | 74.48 | 74.57 | -0.09 | [-1.33, +1.20] | 1.0000 |
| tc|llama2|fda_e2 | tc|llama2|baseline | 74.49 | 74.57 | -0.07 | [-1.44, +1.29] | 1.0000 |
| tc|llama2|cimafda_e1 | tc|llama2|baseline | 74.78 | 74.57 | +0.21 | [-1.03, +1.46] | 1.0000 |
| tc|llama2|cimafda_e2 | tc|llama2|baseline | 74.48 | 74.57 | -0.09 | [-1.39, +1.24] | 1.0000 |
| tc|llama3|cima_e1 | tc|llama3|baseline | 73.40 | 73.93 | -0.53 | [-2.15, +1.21] | 1.0000 |
| tc|llama3|cima_e2 | tc|llama3|baseline | 72.70 | 73.93 | -1.23 | [-3.10, +0.77] | 1.0000 |
| tc|llama3|fda_e1 | tc|llama3|baseline | 72.66 | 73.93 | -1.27 | [-3.06, +0.51] | 1.0000 |
| tc|llama3|fda_e2 | tc|llama3|baseline | 71.95 | 73.93 | -1.98 | [-3.73, -0.14] | 0.8760 |
| tc|llama3|cimafda_e1 | tc|llama3|baseline | 73.90 | 73.93 | -0.03 | [-1.81, +1.87] | 1.0000 |
| tc|llama3|cimafda_e2 | tc|llama3|baseline | 73.28 | 73.93 | -0.65 | [-2.41, +1.20] | 1.0000 |
| tc|llama3_1|cima_e1 | tc|llama3_1|baseline | 74.30 | 74.30 | +0.01 | [-1.42, +1.27] | 1.0000 |
| tc|llama3_1|cima_e2 | tc|llama3_1|baseline | 73.18 | 74.30 | -1.11 | [-2.51, +0.24] | 1.0000 |
| tc|llama3_1|fda_e1 | tc|llama3_1|baseline | 73.24 | 74.30 | -1.05 | [-2.67, +0.45] | 1.0000 |
| tc|llama3_1|fda_e2 | tc|llama3_1|baseline | 73.04 | 74.30 | -1.26 | [-2.54, -0.00] | 1.0000 |
| tc|llama3_1|cimafda_e1 | tc|llama3_1|baseline | 73.19 | 74.30 | -1.11 | [-2.42, +0.19] | 1.0000 |
| tc|llama3_1|cimafda_e2 | tc|llama3_1|baseline | 73.17 | 74.30 | -1.13 | [-2.44, +0.12] | 1.0000 |
| tc|llama3_2|cima_e1 | tc|llama3_2|baseline | 72.08 | 71.75 | +0.33 | [-1.28, +2.03] | 1.0000 |
| tc|llama3_2|cima_e2 | tc|llama3_2|baseline | 71.93 | 71.75 | +0.18 | [-1.57, +1.96] | 1.0000 |
| tc|llama3_2|fda_e1 | tc|llama3_2|baseline | 71.82 | 71.75 | +0.07 | [-1.91, +2.02] | 1.0000 |
| tc|llama3_2|fda_e2 | tc|llama3_2|baseline | 71.17 | 71.75 | -0.58 | [-2.45, +1.35] | 1.0000 |
| tc|llama3_2|cimafda_e1 | tc|llama3_2|baseline | 71.63 | 71.75 | -0.13 | [-1.69, +1.56] | 1.0000 |
| tc|llama3_2|cimafda_e2 | tc|llama3_2|baseline | 71.30 | 71.75 | -0.46 | [-1.95, +1.21] | 1.0000 |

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
| tc|llama2|baseline | gen|llama2|base_control | 74.57 | 9.35 | +65.22 | [+57.40, +72.50] | 0.0006 * |
| tc|llama3|baseline | gen|llama3|base_control | 73.93 | 67.37 | +6.56 | [+1.48, +12.02] | 0.0186 * |
| tc|llama3_1|baseline | gen|llama3_1|base_control | 74.30 | 70.20 | +4.10 | [-0.94, +9.59] | 0.1237 |
| tc|llama3_2|baseline | gen|llama3_2|base_control | 71.75 | 65.23 | +6.53 | [+2.12, +11.21] | 0.0081 * |
| tc|qwen3_8b|baseline | gen|qwen3_8b|base_control | 74.85 | 62.71 | +12.14 | [+5.92, +18.37] | 0.0006 * |
| tc|salamandra_7b|baseline | gen|salamandra_7b|base_control | 79.77 | 0.36 | +79.41 | [+77.18, +81.61] | 0.0006 * |

## N1: backbones vs Llama 3.1 and encoder

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|salamandra_7b|baseline | tc|llama3_1|baseline | 79.77 | 74.30 | +5.47 | [+3.67, +7.32] | 0.0005 * |
| tc|qwen3_8b|baseline | tc|llama3_1|baseline | 74.85 | 74.30 | +0.55 | [-0.78, +1.87] | 0.4091 |
| gen|qwen3_8b|base_control | gen|llama3_1|base_control | 62.71 | 70.20 | -7.49 | [-12.45, -2.92] | 0.0030 * |
| tc|encoder|roberta_bio_clin | tc|llama3_1|baseline | 90.43 | 74.30 | +16.14 | [+13.94, +18.43] | 0.0005 * |
| tc|encoder|roberta_bio_clin | tc|salamandra_7b|baseline | 90.43 | 79.77 | +10.66 | [+8.68, +12.72] | 0.0005 * |


# Bootstrap report_clean

B = 10000; hierarchical (250 documents x 3 seeds); paired documents; Holm within family. UNCLEAR included (4-class scoring).

## G1: generative CPT vs base control

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|cima_e1 | gen|llama2|base_control | 0.92 | 9.17 | -8.25 | [-15.95, -1.46] | 0.1674 |
| gen|llama2|cima_e2 | gen|llama2|base_control | 2.34 | 9.17 | -6.83 | [-14.53, +0.11] | 0.8265 |
| gen|llama2|fda_e1 | gen|llama2|base_control | 2.58 | 9.17 | -6.59 | [-15.00, +1.29] | 1.0000 |
| gen|llama2|fda_e2 | gen|llama2|base_control | 0.57 | 9.17 | -8.60 | [-16.10, -1.95] | 0.0620 |
| gen|llama2|cimafda_e1 | gen|llama2|base_control | 4.60 | 9.17 | -4.57 | [-12.89, +3.31] | 1.0000 |
| gen|llama2|cimafda_e2 | gen|llama2|base_control | 0.04 | 9.17 | -9.13 | [-16.59, -2.49] | 0.0024 * |
| gen|llama3|cima_e1 | gen|llama3|base_control | 61.42 | 64.94 | -3.52 | [-7.81, +0.48] | 1.0000 |
| gen|llama3|cima_e2 | gen|llama3|base_control | 55.02 | 64.94 | -9.92 | [-15.65, -4.99] | 0.0024 * |
| gen|llama3|fda_e1 | gen|llama3|base_control | 62.01 | 64.94 | -2.93 | [-5.80, -0.08] | 0.7056 |
| gen|llama3|fda_e2 | gen|llama3|base_control | 58.92 | 64.94 | -6.02 | [-10.84, -1.75] | 0.0817 |
| gen|llama3|cimafda_e1 | gen|llama3|base_control | 59.77 | 64.94 | -5.16 | [-8.20, -2.15] | 0.0231 * |
| gen|llama3|cimafda_e2 | gen|llama3|base_control | 57.70 | 64.94 | -7.24 | [-12.02, -3.32] | 0.0066 * |
| gen|llama3_1|cima_e1 | gen|llama3_1|base_control | 65.84 | 68.59 | -2.75 | [-6.39, +0.55] | 1.0000 |
| gen|llama3_1|cima_e2 | gen|llama3_1|base_control | 66.22 | 68.59 | -2.37 | [-5.98, +1.00] | 1.0000 |
| gen|llama3_1|fda_e1 | gen|llama3_1|base_control | 65.55 | 68.59 | -3.03 | [-6.92, +0.66] | 1.0000 |
| gen|llama3_1|fda_e2 | gen|llama3_1|base_control | 66.12 | 68.59 | -2.47 | [-5.28, +0.64] | 1.0000 |
| gen|llama3_1|cimafda_e1 | gen|llama3_1|base_control | 64.02 | 68.59 | -4.57 | [-8.45, -0.96] | 0.2465 |
| gen|llama3_1|cimafda_e2 | gen|llama3_1|base_control | 65.78 | 68.59 | -2.81 | [-5.94, +0.31] | 1.0000 |
| gen|llama3_2|cima_e1 | gen|llama3_2|base_control | 61.34 | 63.27 | -1.92 | [-5.22, +1.30] | 1.0000 |
| gen|llama3_2|cima_e2 | gen|llama3_2|base_control | 61.19 | 63.27 | -2.08 | [-4.79, +0.48] | 1.0000 |
| gen|llama3_2|fda_e1 | gen|llama3_2|base_control | 60.60 | 63.27 | -2.67 | [-6.97, +1.04] | 1.0000 |
| gen|llama3_2|fda_e2 | gen|llama3_2|base_control | 64.26 | 63.27 | +0.99 | [-2.88, +5.15] | 1.0000 |
| gen|llama3_2|cimafda_e1 | gen|llama3_2|base_control | 63.94 | 63.27 | +0.67 | [-1.87, +2.90] | 1.0000 |
| gen|llama3_2|cimafda_e2 | gen|llama3_2|base_control | 62.64 | 63.27 | -0.62 | [-3.88, +2.09] | 1.0000 |

## T1: token-cls CPT vs matched baseline

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|cima_e1 | tc|llama2|baseline | 75.28 | 75.21 | +0.07 | [-1.26, +1.35] | 1.0000 |
| tc|llama2|cima_e2 | tc|llama2|baseline | 75.36 | 75.21 | +0.15 | [-1.39, +1.67] | 1.0000 |
| tc|llama2|fda_e1 | tc|llama2|baseline | 75.15 | 75.21 | -0.06 | [-1.30, +1.21] | 1.0000 |
| tc|llama2|fda_e2 | tc|llama2|baseline | 75.16 | 75.21 | -0.05 | [-1.39, +1.28] | 1.0000 |
| tc|llama2|cimafda_e1 | tc|llama2|baseline | 75.52 | 75.21 | +0.31 | [-0.95, +1.55] | 1.0000 |
| tc|llama2|cimafda_e2 | tc|llama2|baseline | 75.26 | 75.21 | +0.05 | [-1.25, +1.38] | 1.0000 |
| tc|llama3|cima_e1 | tc|llama3|baseline | 73.96 | 74.47 | -0.51 | [-2.19, +1.27] | 1.0000 |
| tc|llama3|cima_e2 | tc|llama3|baseline | 73.21 | 74.47 | -1.26 | [-3.15, +0.73] | 1.0000 |
| tc|llama3|fda_e1 | tc|llama3|baseline | 73.19 | 74.47 | -1.28 | [-3.10, +0.55] | 1.0000 |
| tc|llama3|fda_e2 | tc|llama3|baseline | 72.57 | 74.47 | -1.90 | [-3.68, -0.05] | 1.0000 |
| tc|llama3|cimafda_e1 | tc|llama3|baseline | 74.51 | 74.47 | +0.04 | [-1.77, +1.93] | 1.0000 |
| tc|llama3|cimafda_e2 | tc|llama3|baseline | 73.85 | 74.47 | -0.62 | [-2.41, +1.24] | 1.0000 |
| tc|llama3_1|cima_e1 | tc|llama3_1|baseline | 74.99 | 74.81 | +0.18 | [-1.29, +1.49] | 1.0000 |
| tc|llama3_1|cima_e2 | tc|llama3_1|baseline | 73.81 | 74.81 | -1.00 | [-2.43, +0.39] | 1.0000 |
| tc|llama3_1|fda_e1 | tc|llama3_1|baseline | 73.78 | 74.81 | -1.03 | [-2.69, +0.52] | 1.0000 |
| tc|llama3_1|fda_e2 | tc|llama3_1|baseline | 73.67 | 74.81 | -1.14 | [-2.48, +0.19] | 1.0000 |
| tc|llama3_1|cimafda_e1 | tc|llama3_1|baseline | 73.84 | 74.81 | -0.97 | [-2.39, +0.42] | 1.0000 |
| tc|llama3_1|cimafda_e2 | tc|llama3_1|baseline | 73.87 | 74.81 | -0.94 | [-2.32, +0.37] | 1.0000 |
| tc|llama3_2|cima_e1 | tc|llama3_2|baseline | 72.60 | 72.25 | +0.35 | [-1.34, +2.12] | 1.0000 |
| tc|llama3_2|cima_e2 | tc|llama3_2|baseline | 72.41 | 72.25 | +0.16 | [-1.66, +1.98] | 1.0000 |
| tc|llama3_2|fda_e1 | tc|llama3_2|baseline | 72.31 | 72.25 | +0.06 | [-2.01, +2.11] | 1.0000 |
| tc|llama3_2|fda_e2 | tc|llama3_2|baseline | 71.67 | 72.25 | -0.57 | [-2.56, +1.46] | 1.0000 |
| tc|llama3_2|cimafda_e1 | tc|llama3_2|baseline | 72.14 | 72.25 | -0.11 | [-1.76, +1.66] | 1.0000 |
| tc|llama3_2|cimafda_e2 | tc|llama3_2|baseline | 71.83 | 72.25 | -0.41 | [-1.98, +1.30] | 1.0000 |

## C1: controls

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| gen|llama2|instruct30 | gen|llama2|base_control | 34.70 | 9.17 | +25.53 | [+17.30, +34.56] | 0.0008 * |
| gen|llama2|instruct6 | gen|llama2|instruct30 | 23.05 | 34.70 | -11.65 | [-23.24, -2.02] | 0.0572 |
| gen|llama3|instruct30 | gen|llama3|base_control | 64.37 | 64.94 | -0.57 | [-4.26, +2.76] | 1.0000 |
| gen|llama3|instruct6 | gen|llama3|instruct30 | 48.45 | 64.37 | -15.91 | [-20.38, -11.47] | 0.0008 * |
| gen|llama3_1|instruct30 | gen|llama3_1|base_control | 68.71 | 68.59 | +0.12 | [-2.82, +3.39] | 1.0000 |
| gen|llama3_1|instruct6 | gen|llama3_1|instruct30 | 58.88 | 68.71 | -9.83 | [-16.41, -3.29] | 0.0045 * |
| gen|llama3_2|instruct30 | gen|llama3_2|base_control | 64.71 | 63.27 | +1.44 | [-0.93, +3.88] | 0.6465 |
| gen|llama3_2|instruct6 | gen|llama3_2|instruct30 | 57.77 | 64.71 | -6.94 | [-11.31, -3.21] | 0.0018 * |

## P1: paradigm, no CPT

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|llama2|baseline | gen|llama2|base_control | 75.21 | 9.17 | +66.04 | [+58.30, +73.15] | 0.0006 * |
| tc|llama3|baseline | gen|llama3|base_control | 74.47 | 64.94 | +9.53 | [+4.30, +15.15] | 0.0006 * |
| tc|llama3_1|baseline | gen|llama3_1|base_control | 74.81 | 68.59 | +6.22 | [+0.88, +11.98] | 0.0179 * |
| tc|llama3_2|baseline | gen|llama3_2|base_control | 72.25 | 63.27 | +8.98 | [+4.29, +14.05] | 0.0014 * |
| tc|qwen3_8b|baseline | gen|qwen3_8b|base_control | 75.55 | 62.28 | +13.26 | [+6.83, +19.74] | 0.0006 * |
| tc|salamandra_7b|baseline | gen|salamandra_7b|base_control | 80.39 | 0.35 | +80.04 | [+77.82, +82.15] | 0.0006 * |

## N1: backbones vs Llama 3.1 and encoder

| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| tc|salamandra_7b|baseline | tc|llama3_1|baseline | 80.39 | 74.81 | +5.58 | [+3.75, +7.46] | 0.0005 * |
| tc|qwen3_8b|baseline | tc|llama3_1|baseline | 75.55 | 74.81 | +0.73 | [-0.66, +2.12] | 0.2949 |
| gen|qwen3_8b|base_control | gen|llama3_1|base_control | 62.28 | 68.59 | -6.31 | [-11.31, -1.62] | 0.0170 * |
| tc|encoder|roberta_bio_clin | tc|llama3_1|baseline | 91.29 | 74.81 | +16.48 | [+14.28, +18.80] | 0.0005 * |
| tc|encoder|roberta_bio_clin | tc|salamandra_7b|baseline | 91.29 | 80.39 | +10.90 | [+8.92, +12.97] | 0.0005 * |


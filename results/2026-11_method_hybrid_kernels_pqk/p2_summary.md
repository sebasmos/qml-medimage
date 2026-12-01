# Follow-up C6: projected kernels from two-local observables

Nearest-neighbour Pauli correlators (9 per bond) added to the one-qubit Pauli expectations; BSP circuit, exact statevectors, q = 4, 8, 12, insurance label. Contrasts are per-seed means over the q cells, 90 percent bootstrap CI, exact sign-flip.

p is the exact paired sign-flip p-value (smallest possible 1.9e-06 with 20 seeds); p_holm is Holm-adjusted over the 54 contrasts of this table.

| a | b | metric | encoder | seeds | mean delta | 90% CI | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| pqk2_rule_med | pqk1_rule_med | f1 | medsiglip-448-v2 | 20 | +0.0027 | [-0.0018, +0.0074] | 10/20 | 0.3623 | 1.0000 |
| pqk2_rule_med | pqk1_rule_med | auc | medsiglip-448-v2 | 20 | +0.0055 | [+0.0022, +0.0086] | 16/20 | 0.0143 | 0.5737 |
| pqk2_rule_med | pqk1_rule_med | f1_cvthr | medsiglip-448-v2 | 20 | +0.0007 | [-0.0047, +0.0062] | 10/20 | 0.8394 | 1.0000 |
| pqk2_b1_med | pqk1_b1_med | f1 | medsiglip-448-v2 | 20 | -0.0013 | [-0.0045, +0.0020] | 8/20 | 0.5254 | 1.0000 |
| pqk2_b1_med | pqk1_b1_med | auc | medsiglip-448-v2 | 20 | +0.0026 | [+0.0001, +0.0050] | 14/20 | 0.1024 | 1.0000 |
| pqk2_b1_med | pqk1_b1_med | f1_cvthr | medsiglip-448-v2 | 20 | -0.0017 | [-0.0052, +0.0014] | 9/20 | 0.4255 | 1.0000 |
| pqk2_rule_cv | pqk1_rule_cv | f1 | medsiglip-448-v2 | 20 | +0.0052 | [+0.0003, +0.0101] | 12/20 | 0.1109 | 1.0000 |
| pqk2_rule_cv | pqk1_rule_cv | auc | medsiglip-448-v2 | 20 | +0.0049 | [+0.0015, +0.0081] | 13/20 | 0.0297 | 1.0000 |
| pqk2_rule_cv | pqk1_rule_cv | f1_cvthr | medsiglip-448-v2 | 20 | +0.0016 | [-0.0030, +0.0060] | 14/20 | 0.5761 | 1.0000 |
| pqk2_cvgrid | pqk1_cvgrid | f1 | medsiglip-448-v2 | 20 | +0.0041 | [+0.0007, +0.0072] | 14/20 | 0.0613 | 1.0000 |
| pqk2_cvgrid | pqk1_cvgrid | auc | medsiglip-448-v2 | 20 | +0.0029 | [+0.0008, +0.0049] | 11/20 | 0.0366 | 1.0000 |
| pqk2_cvgrid | pqk1_cvgrid | f1_cvthr | medsiglip-448-v2 | 20 | +0.0032 | [-0.0003, +0.0068] | 12/20 | 0.1568 | 1.0000 |
| pqk2_cvgrid | rbf_cv | f1 | medsiglip-448-v2 | 20 | -0.0001 | [-0.0021, +0.0019] | 9/20 | 0.9471 | 1.0000 |
| pqk2_cvgrid | rbf_cv | auc | medsiglip-448-v2 | 20 | -0.0006 | [-0.0016, +0.0004] | 8/20 | 0.3486 | 1.0000 |
| pqk2_cvgrid | rbf_cv | f1_cvthr | medsiglip-448-v2 | 20 | +0.0001 | [-0.0030, +0.0034] | 11/20 | 0.9495 | 1.0000 |
| pqk1_cvgrid | rbf_cv | f1 | medsiglip-448-v2 | 20 | -0.0041 | [-0.0073, -0.0008] | 6/20 | 0.0595 | 1.0000 |
| pqk1_cvgrid | rbf_cv | auc | medsiglip-448-v2 | 20 | -0.0035 | [-0.0061, -0.0008] | 8/20 | 0.0534 | 1.0000 |
| pqk1_cvgrid | rbf_cv | f1_cvthr | medsiglip-448-v2 | 20 | -0.0031 | [-0.0075, +0.0012] | 9/20 | 0.2505 | 1.0000 |
| pqk2_rule_cv | rbf_cv | f1 | medsiglip-448-v2 | 20 | -0.0092 | [-0.0155, -0.0029] | 6/20 | 0.0318 | 1.0000 |
| pqk2_rule_cv | rbf_cv | auc | medsiglip-448-v2 | 20 | -0.0134 | [-0.0188, -0.0076] | 4/20 | 0.0020 | 0.0908 |
| pqk2_rule_cv | rbf_cv | f1_cvthr | medsiglip-448-v2 | 20 | -0.0074 | [-0.0138, -0.0010] | 7/20 | 0.0747 | 1.0000 |
| pqk2_rule_med | rbf_cv | f1 | medsiglip-448-v2 | 20 | -0.0107 | [-0.0166, -0.0045] | 5/20 | 0.0128 | 0.5254 |
| pqk2_rule_med | rbf_cv | auc | medsiglip-448-v2 | 20 | -0.0137 | [-0.0195, -0.0077] | 3/20 | 0.0018 | 0.0840 |
| pqk2_rule_med | rbf_cv | f1_cvthr | medsiglip-448-v2 | 20 | -0.0096 | [-0.0164, -0.0027] | 7/20 | 0.0359 | 1.0000 |
| pqk1_rule_cv | rbf_cv | f1 | medsiglip-448-v2 | 20 | -0.0145 | [-0.0211, -0.0076] | 4/20 | 0.0030 | 0.1320 |
| pqk1_rule_cv | rbf_cv | auc | medsiglip-448-v2 | 20 | -0.0182 | [-0.0245, -0.0118] | 3/20 | 0.0004 | 0.0175 |
| pqk1_rule_cv | rbf_cv | f1_cvthr | medsiglip-448-v2 | 20 | -0.0090 | [-0.0169, -0.0010] | 7/20 | 0.0792 | 1.0000 |
| pqk2_rule_med | pqk1_rule_med | f1 | rad-dino | 20 | +0.0035 | [-0.0025, +0.0100] | 12/20 | 0.3944 | 1.0000 |
| pqk2_rule_med | pqk1_rule_med | auc | rad-dino | 20 | +0.0025 | [-0.0010, +0.0059] | 12/20 | 0.2766 | 1.0000 |
| pqk2_rule_med | pqk1_rule_med | f1_cvthr | rad-dino | 20 | +0.0053 | [+0.0007, +0.0097] | 12/20 | 0.0760 | 1.0000 |
| pqk2_b1_med | pqk1_b1_med | f1 | rad-dino | 20 | +0.0017 | [-0.0029, +0.0062] | 11/20 | 0.5454 | 1.0000 |
| pqk2_b1_med | pqk1_b1_med | auc | rad-dino | 20 | +0.0005 | [-0.0011, +0.0023] | 9/20 | 0.6472 | 1.0000 |
| pqk2_b1_med | pqk1_b1_med | f1_cvthr | rad-dino | 20 | +0.0021 | [-0.0025, +0.0069] | 11/20 | 0.4836 | 1.0000 |
| pqk2_rule_cv | pqk1_rule_cv | f1 | rad-dino | 20 | +0.0040 | [-0.0014, +0.0097] | 13/20 | 0.2593 | 1.0000 |
| pqk2_rule_cv | pqk1_rule_cv | auc | rad-dino | 20 | +0.0036 | [-0.0004, +0.0074] | 14/20 | 0.1549 | 1.0000 |
| pqk2_rule_cv | pqk1_rule_cv | f1_cvthr | rad-dino | 20 | +0.0047 | [-0.0010, +0.0102] | 13/20 | 0.2017 | 1.0000 |
| pqk2_cvgrid | pqk1_cvgrid | f1 | rad-dino | 20 | +0.0023 | [-0.0007, +0.0053] | 13/20 | 0.2414 | 1.0000 |
| pqk2_cvgrid | pqk1_cvgrid | auc | rad-dino | 20 | +0.0008 | [-0.0009, +0.0024] | 13/20 | 0.4383 | 1.0000 |
| pqk2_cvgrid | pqk1_cvgrid | f1_cvthr | rad-dino | 20 | -0.0008 | [-0.0040, +0.0024] | 9/20 | 0.6729 | 1.0000 |
| pqk2_cvgrid | rbf_cv | f1 | rad-dino | 20 | -0.0019 | [-0.0046, +0.0007] | 9/20 | 0.2778 | 1.0000 |
| pqk2_cvgrid | rbf_cv | auc | rad-dino | 20 | -0.0011 | [-0.0025, +0.0003] | 8/20 | 0.2432 | 1.0000 |
| pqk2_cvgrid | rbf_cv | f1_cvthr | rad-dino | 20 | -0.0030 | [-0.0050, -0.0010] | 8/20 | 0.0322 | 1.0000 |
| pqk1_cvgrid | rbf_cv | f1 | rad-dino | 20 | -0.0042 | [-0.0083, -0.0001] | 8/20 | 0.1233 | 1.0000 |
| pqk1_cvgrid | rbf_cv | auc | rad-dino | 20 | -0.0019 | [-0.0039, +0.0001] | 7/20 | 0.1466 | 1.0000 |
| pqk1_cvgrid | rbf_cv | f1_cvthr | rad-dino | 20 | -0.0022 | [-0.0056, +0.0012] | 9/20 | 0.3156 | 1.0000 |
| pqk2_rule_cv | rbf_cv | f1 | rad-dino | 20 | -0.0128 | [-0.0176, -0.0083] | 4/20 | 0.0002 | 0.0086 |
| pqk2_rule_cv | rbf_cv | auc | rad-dino | 20 | -0.0123 | [-0.0148, -0.0099] | 1/20 | 0.0000 | 0.0002 |
| pqk2_rule_cv | rbf_cv | f1_cvthr | rad-dino | 20 | -0.0093 | [-0.0140, -0.0047] | 3/20 | 0.0040 | 0.1727 |
| pqk2_rule_med | rbf_cv | f1 | rad-dino | 20 | -0.0111 | [-0.0158, -0.0059] | 4/20 | 0.0029 | 0.1312 |
| pqk2_rule_med | rbf_cv | auc | rad-dino | 20 | -0.0121 | [-0.0152, -0.0092] | 1/20 | 0.0000 | 0.0002 |
| pqk2_rule_med | rbf_cv | f1_cvthr | rad-dino | 20 | -0.0074 | [-0.0116, -0.0033] | 5/20 | 0.0089 | 0.3718 |
| pqk1_rule_cv | rbf_cv | f1 | rad-dino | 20 | -0.0168 | [-0.0242, -0.0101] | 4/20 | 0.0010 | 0.0474 |
| pqk1_rule_cv | rbf_cv | auc | rad-dino | 20 | -0.0159 | [-0.0205, -0.0116] | 1/20 | 0.0000 | 0.0009 |
| pqk1_rule_cv | rbf_cv | f1_cvthr | rad-dino | 20 | -0.0139 | [-0.0196, -0.0080] | 3/20 | 0.0013 | 0.0622 |

## Mean metrics per cell

| encoder | q | method | F1 | AUC | F1 at CV threshold |
|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | pqk1_b1_cv | 0.5028 | 0.6717 | 0.5040 |
| medsiglip-448-v2 | 4 | pqk1_b1_med | 0.5023 | 0.6695 | 0.5085 |
| medsiglip-448-v2 | 4 | pqk1_cvgrid | 0.5041 | 0.6726 | 0.5015 |
| medsiglip-448-v2 | 4 | pqk1_rule_cv | 0.4876 | 0.6509 | 0.4938 |
| medsiglip-448-v2 | 4 | pqk1_rule_med | 0.4868 | 0.6518 | 0.4897 |
| medsiglip-448-v2 | 4 | pqk2_b1_cv | 0.5072 | 0.6747 | 0.5067 |
| medsiglip-448-v2 | 4 | pqk2_b1_med | 0.4997 | 0.6699 | 0.5062 |
| medsiglip-448-v2 | 4 | pqk2_cvgrid | 0.5089 | 0.6776 | 0.5076 |
| medsiglip-448-v2 | 4 | pqk2_rule_cv | 0.4949 | 0.6540 | 0.4866 |
| medsiglip-448-v2 | 4 | pqk2_rule_med | 0.4924 | 0.6551 | 0.4886 |
| medsiglip-448-v2 | 4 | rbf_cv | 0.5121 | 0.6793 | 0.5055 |
| medsiglip-448-v2 | 4 | rbf_scale | 0.5046 | 0.6671 | 0.5051 |
| medsiglip-448-v2 | 8 | pqk1_b1_cv | 0.5355 | 0.7118 | 0.5358 |
| medsiglip-448-v2 | 8 | pqk1_b1_med | 0.5383 | 0.7066 | 0.5343 |
| medsiglip-448-v2 | 8 | pqk1_cvgrid | 0.5350 | 0.7151 | 0.5377 |
| medsiglip-448-v2 | 8 | pqk1_rule_cv | 0.5255 | 0.7023 | 0.5290 |
| medsiglip-448-v2 | 8 | pqk1_rule_med | 0.5300 | 0.7008 | 0.5273 |
| medsiglip-448-v2 | 8 | pqk2_b1_cv | 0.5368 | 0.7149 | 0.5415 |
| medsiglip-448-v2 | 8 | pqk2_b1_med | 0.5335 | 0.7098 | 0.5358 |
| medsiglip-448-v2 | 8 | pqk2_cvgrid | 0.5392 | 0.7172 | 0.5385 |
| medsiglip-448-v2 | 8 | pqk2_rule_cv | 0.5340 | 0.7088 | 0.5379 |
| medsiglip-448-v2 | 8 | pqk2_rule_med | 0.5307 | 0.7077 | 0.5329 |
| medsiglip-448-v2 | 8 | rbf_cv | 0.5380 | 0.7166 | 0.5411 |
| medsiglip-448-v2 | 8 | rbf_scale | 0.5334 | 0.7054 | 0.5351 |
| medsiglip-448-v2 | 12 | pqk1_b1_cv | 0.5664 | 0.7399 | 0.5603 |
| medsiglip-448-v2 | 12 | pqk1_b1_med | 0.5622 | 0.7371 | 0.5665 |
| medsiglip-448-v2 | 12 | pqk1_cvgrid | 0.5706 | 0.7458 | 0.5650 |
| medsiglip-448-v2 | 12 | pqk1_rule_cv | 0.5657 | 0.7360 | 0.5638 |
| medsiglip-448-v2 | 12 | pqk1_rule_med | 0.5652 | 0.7334 | 0.5656 |
| medsiglip-448-v2 | 12 | pqk2_b1_cv | 0.5672 | 0.7437 | 0.5650 |
| medsiglip-448-v2 | 12 | pqk2_b1_med | 0.5657 | 0.7413 | 0.5621 |
| medsiglip-448-v2 | 12 | pqk2_cvgrid | 0.5737 | 0.7474 | 0.5679 |
| medsiglip-448-v2 | 12 | pqk2_rule_cv | 0.5655 | 0.7409 | 0.5669 |
| medsiglip-448-v2 | 12 | pqk2_rule_med | 0.5669 | 0.7399 | 0.5631 |
| medsiglip-448-v2 | 12 | rbf_cv | 0.5721 | 0.7480 | 0.5669 |
| medsiglip-448-v2 | 12 | rbf_scale | 0.5706 | 0.7388 | 0.5668 |
| rad-dino | 4 | pqk1_b1_cv | 0.5143 | 0.6902 | 0.5234 |
| rad-dino | 4 | pqk1_b1_med | 0.5174 | 0.6873 | 0.5254 |
| rad-dino | 4 | pqk1_cvgrid | 0.5206 | 0.6920 | 0.5265 |
| rad-dino | 4 | pqk1_rule_cv | 0.4980 | 0.6651 | 0.5036 |
| rad-dino | 4 | pqk1_rule_med | 0.5002 | 0.6667 | 0.5047 |
| rad-dino | 4 | pqk2_b1_cv | 0.5188 | 0.6907 | 0.5274 |
| rad-dino | 4 | pqk2_b1_med | 0.5170 | 0.6875 | 0.5298 |
| rad-dino | 4 | pqk2_cvgrid | 0.5208 | 0.6928 | 0.5238 |
| rad-dino | 4 | pqk2_rule_cv | 0.5077 | 0.6711 | 0.5124 |
| rad-dino | 4 | pqk2_rule_med | 0.5092 | 0.6711 | 0.5158 |
| rad-dino | 4 | rbf_cv | 0.5211 | 0.6943 | 0.5267 |
| rad-dino | 4 | rbf_scale | 0.5228 | 0.6879 | 0.5336 |
| rad-dino | 8 | pqk1_b1_cv | 0.5285 | 0.7047 | 0.5371 |
| rad-dino | 8 | pqk1_b1_med | 0.5325 | 0.7036 | 0.5371 |
| rad-dino | 8 | pqk1_cvgrid | 0.5334 | 0.7096 | 0.5466 |
| rad-dino | 8 | pqk1_rule_cv | 0.5281 | 0.6989 | 0.5353 |
| rad-dino | 8 | pqk1_rule_med | 0.5289 | 0.6987 | 0.5383 |
| rad-dino | 8 | pqk2_b1_cv | 0.5285 | 0.7055 | 0.5471 |
| rad-dino | 8 | pqk2_b1_med | 0.5345 | 0.7041 | 0.5382 |
| rad-dino | 8 | pqk2_cvgrid | 0.5366 | 0.7090 | 0.5446 |
| rad-dino | 8 | pqk2_rule_cv | 0.5267 | 0.7012 | 0.5390 |
| rad-dino | 8 | pqk2_rule_med | 0.5282 | 0.7013 | 0.5415 |
| rad-dino | 8 | rbf_cv | 0.5402 | 0.7112 | 0.5456 |
| rad-dino | 8 | rbf_scale | 0.5395 | 0.7051 | 0.5461 |
| rad-dino | 12 | pqk1_b1_cv | 0.5414 | 0.7171 | 0.5486 |
| rad-dino | 12 | pqk1_b1_med | 0.5429 | 0.7185 | 0.5485 |
| rad-dino | 12 | pqk1_cvgrid | 0.5480 | 0.7192 | 0.5460 |
| rad-dino | 12 | pqk1_rule_cv | 0.5381 | 0.7147 | 0.5449 |
| rad-dino | 12 | pqk1_rule_med | 0.5419 | 0.7172 | 0.5446 |
| rad-dino | 12 | pqk2_b1_cv | 0.5416 | 0.7190 | 0.5481 |
| rad-dino | 12 | pqk2_b1_med | 0.5464 | 0.7195 | 0.5492 |
| rad-dino | 12 | pqk2_cvgrid | 0.5515 | 0.7214 | 0.5482 |
| rad-dino | 12 | pqk2_rule_cv | 0.5417 | 0.7172 | 0.5465 |
| rad-dino | 12 | pqk2_rule_med | 0.5440 | 0.7178 | 0.5462 |
| rad-dino | 12 | rbf_cv | 0.5533 | 0.7211 | 0.5534 |
| rad-dino | 12 | rbf_scale | 0.5487 | 0.7198 | 0.5500 |
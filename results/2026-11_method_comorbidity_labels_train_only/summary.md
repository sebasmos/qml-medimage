# N3 train-only summary: three composite CheXpert comorbidity labels

| qsvm           | baseline       |   cells |   sig_to |   sig_t |   delta_to |   delta_t |
|:---------------|:---------------|--------:|---------:|--------:|-----------:|----------:|
| qsvm_bal       | svm_linear_bal |      27 |        1 |       1 |     0      |    0.0003 |
| qsvm_bal       | svm_rbf_bal    |      27 |        0 |       0 |    -0.0019 |   -0.0018 |
| qsvm_bal       | svm_rbf_cv     |      27 |        0 |       1 |    -0.0029 |   -0.003  |
| qsvm_bal_b0.25 | svm_linear_bal |      27 |        0 |       0 |     0.0004 |    0.0004 |
| qsvm_bal_b0.25 | svm_rbf_bal    |      27 |        0 |       0 |    -0.0015 |   -0.0016 |
| qsvm_bal_b0.25 | svm_rbf_cv     |      27 |        0 |       0 |    -0.0025 |   -0.0028 |

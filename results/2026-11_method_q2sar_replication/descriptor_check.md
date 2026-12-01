# Descriptor version check: stored descriptors against a fresh curation (RDKit 2026.09.1), 40 splits, regime n354_p35, 4 qubits

| contrast (test AUC, mean over 40 splits) | stored descriptors | fresh descriptors | change |
|---|---|---|---|
| H_cka minus gb | +0.0486 | +0.0486 | +0.0000 |
| C_cka minus gb | +0.0458 | +0.0457 | -0.0000 |
| H_cka minus C_cka | +0.0028 | +0.0028 | +0.0000 |

Largest change in the mean AUC of any method: 0.0015 (svm_rbf_cv). Largest change of one method on one split: 0.0617.
Reading (1) |change of H_cka minus gb| = 0.0000 (threshold 0.005): met. Reading (2) largest change in a method mean = 0.0015 (threshold 0.01): met.
**Verdict: the replicated result is insensitive to the RDKit version of the 3D shape descriptors.**

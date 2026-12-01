# tests/

The `test_*.py` files are the test suite:

```bash
python -m pytest tests -q   # CPU; GPU-only tests skip without a GPU
```

The other folders hold the stored outputs of exploratory kernel and SVM runs on the 20 seed subsets. The pipeline-pitfall analysis in `results/2026-11_audit/` reads some of them.

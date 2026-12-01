# F1 readings (computed from the CSVs by f1_report.py; thresholds as in RUNBOOK_F1.md)

## F1a (top_component, control AP, portable, sex, race)

* rad-dino: not supported (min point 0.299, min lower bound 0.280, cells with point >= 0.3: 3/6, with bound >= 0.3: 0/6)
* medsiglip: supported (min point 0.386, min lower bound 0.368, cells with point >= 0.3: 6/6, with bound >= 0.3: 6/6)

## F1b (decision_quantum, control AP, portable, sex, race)

* rad-dino: supported (min point 0.523, min lower bound 0.508, cells with point >= 0.3: 6/6, with bound >= 0.3: 6/6)
* medsiglip: supported (min point 0.630, min lower bound 0.618, cells with point >= 0.3: 6/6, with bound >= 0.3: 6/6)

## F1c (age largest partial R2 and >= 0.10, full model with sex, race, view, portable; quantum decision, age linear)

* rad-dino: supported (6/6 cells pass; age partial R2 0.249 to 0.397, min lower bound 0.235; next largest group per cell: view, view, view, view, view, view)
* medsiglip: supported (6/6 cells pass; age partial R2 0.395 to 0.527, min lower bound 0.380; next largest group per cell: view, view, view, view, view, view)

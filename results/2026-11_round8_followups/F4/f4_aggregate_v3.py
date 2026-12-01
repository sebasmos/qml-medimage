#!/usr/bin/env python
"""F4 aggregation for the v3b run: f4_aggregate.py unchanged, with the v3b locations (grids_v3.json, per-row scores under /orcd/pool/005/sebasmos/f4_scale).
Writes aggregates only.  python f4_aggregate_v3.py"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_aggregate as A        # imports f4_run (old locations)
import f4_run_v3b               # then the v3b locations replace them
A.main()

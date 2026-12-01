#!/usr/bin/env python
"""
assemble_readme_v3.py -- builds README.md from the generated text.

  python fill_readme.py readme_v3_template.md > /tmp/filled.md     (fills every number and verdict from the result files; fails with a list of unresolved macros if a result is missing)
  python assemble_readme_v3.py /tmp/filled.md                      (writes README.md.new: the part of README.md before the version 3 section, then the filled text)
  python assemble_readme_v3.py /tmp/filled.md --write              (replaces README.md)

The part of README.md before the version 3 section (the stages of 2 Nov) is kept as it is. No em dash may be in the generated text.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
filled = open(sys.argv[1], encoding='utf-8').read().rstrip('\n') + '\n'
readme = open(os.path.join(HERE, 'README.md'), encoding='utf-8').read()
H = '## Follow-ups B, C1, C2, C3, C5, C6 and C4, version 3 (3 Nov 2026)'
assert readme.count(H) == 1, 'section marker not found exactly once'
assert chr(0x2014) not in filled, 'em dash in the generated text'
assert 'XXX' not in filled, 'unresolved macro in the generated text'
out = readme[:readme.index(H)] + filled
dst = os.path.join(HERE, 'README.md' if '--write' in sys.argv else 'README.md.new')
open(dst, 'w', encoding='utf-8').write(out)
print('wrote', dst, len(out.splitlines()), 'lines')

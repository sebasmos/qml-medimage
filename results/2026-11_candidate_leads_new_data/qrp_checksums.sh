#!/bin/bash
# checksums.md5 of every tracked file of this folder except itself; run after `git add` of the new files.
cd "$(dirname "$0")" || exit 1
git ls-files . | grep -v '^checksums.md5$' | LC_ALL=C sort | xargs md5sum > checksums.md5 || exit 1
md5sum -c --quiet checksums.md5 && echo "checksums.md5: $(wc -l < checksums.md5) files, all match"

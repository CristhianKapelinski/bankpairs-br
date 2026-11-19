#!/bin/sh
# Rule check of the assembled pairs: check_rules.py (duplicate within a side, overlap with reference files, langdetect)
# and then exclude_by_rules.py, which writes excluded.json for the analysis.
# Usage: check_rules.sh <workdir> [NAME=PATH ...]   (<workdir>/pairs.jsonl already there, written by build_pairs.py;
# each NAME=PATH is a JSON Lines reference file with the text in the field "text")
# Environment: PYTHON (default python3; langdetect is optional).
set -e
WORK=${1:?workdir}
shift
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}
REFS=""
for spec in "$@"; do
  REFS="$REFS --reference $spec"
done
cd "$WORK"
# shellcheck disable=SC2086
"$PYTHON" -I "$HERE/check_rules.py" pairs.jsonl check_summary.json check_marks.jsonl $REFS
"$PYTHON" -I "$HERE/exclude_by_rules.py" check_marks.jsonl pairs.jsonl excluded.json
echo RULES-DONE

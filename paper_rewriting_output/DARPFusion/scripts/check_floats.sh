#!/usr/bin/env bash
# check_floats.sh — fail if any table or figure is defined but never referenced.
#
# LaTeX emits no warning for an orphan float: a \begin{table} whose \label is
# never \ref'd typesets, floats to some page, and ships.  The reverse error (a
# \ref with no \label) *is* caught by LaTeX, but only as a warning that is easy
# to lose in a long log, so it is checked here too.
#
# Usage:  scripts/check_floats.sh [path/to/main.tex ...]
# Default target: ../final_paper/main.tex relative to the repository root.
# Exit status: 0 = every float referenced and every reference resolved.
#              1 = at least one orphan float or dangling reference.
#              2 = usage / missing-file error.

set -u

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/.." && pwd)"

strict=0
args=()
for a in "$@"; do
  case "$a" in
    --strict) strict=1 ;;
    *) args+=("$a") ;;
  esac
done

if [ "${#args[@]}" -gt 0 ]; then
  files=("${args[@]}")
else
  files=("$repo/../final_paper/main.tex")
fi

status=0

for f in "${files[@]}"; do
  if [ ! -f "$f" ]; then
    printf 'check_floats: no such file: %s\n' "$f" >&2
    exit 2
  fi

  printf '== %s\n' "$f"

  # Strip full-line comments so that a label or ref sitting inside a commented
  # block is not counted.  (A trailing comment after real code is left alone;
  # stripping it would corrupt lines that legitimately end in a % escape.)
  body="$(grep -v '^[[:space:]]*%' "$f")"

  labels="$(printf '%s\n' "$body" \
    | grep -o '\\label{\(tab\|fig\):[^}]*}' \
    | sed -e 's/^\\label{//' -e 's/}$//' \
    | sort -u)"

  refs="$(printf '%s\n' "$body" \
    | grep -o '\\\(ref\|autoref\|eqref\|cref\|Cref\){\(tab\|fig\):[^}]*}' \
    | sed -e 's/^.*{//' -e 's/}$//' \
    | sort -u)"

  n_lab=$(printf '%s' "$labels" | grep -c . || true)
  n_ref=$(printf '%s' "$refs"   | grep -c . || true)
  printf '   %s float labels, %s distinct float references\n' "$n_lab" "$n_ref"

  orphans="$(comm -23 <(printf '%s\n' "$labels") <(printf '%s\n' "$refs"))"
  dangling="$(comm -13 <(printf '%s\n' "$labels") <(printf '%s\n' "$refs"))"

  if [ -n "$orphans" ]; then
    status=1
    printf '   FAIL orphan float(s) — labelled but never referenced from the text:\n'
    printf '%s\n' "$orphans" | sed 's/^/        /'
  fi

  if [ -n "$dangling" ]; then
    status=1
    printf '   FAIL dangling reference(s) — referenced but no matching \\label:\n'
    printf '%s\n' "$dangling" | sed 's/^/        /'
  fi

  if [ -z "$orphans" ] && [ -z "$dangling" ]; then
    printf '   OK every float is referenced and every reference resolves\n'
  fi

  # Draft-scaffolding markers.  Reported, and fatal only under --strict, which
  # is what a submission build should run: their presence is the expected state
  # until the experiments are filled in, but shipping with them is not.
  n_slot="$(printf '%s\n' "$body" | grep -c '\[SLOT' || true)"
  n_todo="$(grep -c '% TODO' "$f" || true)"
  n_dash="$(printf '%s\n' "$body" | grep -o -- '--\.--' | grep -c . || true)"
  printf '   note: %s [SLOT ...] marker line(s), %s "%% TODO" comment(s), %s "--.--" cell(s) remain\n' \
    "$n_slot" "$n_todo" "$n_dash"

  if [ "$strict" -eq 1 ] && { [ "$n_slot" -gt 0 ] || [ "$n_dash" -gt 0 ]; }; then
    status=1
    printf '   FAIL strict: unfilled placeholders remain — not submittable\n'
  fi
done

exit "$status"

#!/usr/bin/env bash
# Build the paper locally. Mirrors how Overleaf compiles it: pdfLaTeX, run twice
# so \ref/\cite resolve. The bibliography is a thebibliography block in
# references.tex, so no BibTeX pass is needed.
#
# Usage:
#   ./build.sh            # compile main.tex -> main.pdf
#   ./build.sh clean      # remove build artifacts (keeps main.pdf)
#   ./build.sh realclean  # also remove main.pdf
set -euo pipefail

cd "$(dirname "$0")"
MAIN=main
AUX=(aux log out toc lof lot fls fdb_latexmk synctex.gz bbl blg nav snm vrb)

clean() { for e in "${AUX[@]}"; do rm -f "$MAIN.$e"; done; }

case "${1:-build}" in
  clean)     clean; echo "cleaned build artifacts"; exit 0 ;;
  realclean) clean; rm -f "$MAIN.pdf"; echo "cleaned artifacts and $MAIN.pdf"; exit 0 ;;
  build)     ;;
  *) echo "usage: $0 [build|clean|realclean]" >&2; exit 2 ;;
esac

command -v pdflatex >/dev/null || { echo "error: pdflatex not found (install a TeX distribution)"; exit 1; }

LOG=$(mktemp)
trap 'rm -f "$LOG"' EXIT

for pass in 1 2; do
  echo ">> pdflatex pass $pass/2"
  if ! pdflatex -interaction=nonstopmode -halt-on-error "$MAIN.tex" >"$LOG" 2>&1; then
    echo "!! compile failed on pass $pass -- errors:"
    grep -nE '^!|^l\.[0-9]' "$LOG" | head -20
    exit 1
  fi
done

# report undefined refs/citations (warnings, not fatal)
WARN='Reference .* undefined|Citation .* undefined|Rerun to get|Label\(s\) may have changed'
if grep -qE "$WARN" "$LOG"; then
  echo "-- warnings:"
  grep -E "$WARN" "$LOG" | sort -u | head
fi

pages=$(pdfinfo "$MAIN.pdf" 2>/dev/null | awk '/Pages/{print $2}' || echo '?')
echo ">> done: $MAIN.pdf ($pages pages)"

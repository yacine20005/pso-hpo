#!/usr/bin/env bash
# Build report/rapport.pdf (French) and report/report_en.pdf (English),
# each from its Markdown report + AI annex.
# Requires pandoc and Google Chrome (or Chromium) for headless printing.
set -euo pipefail

cd "$(dirname "$0")/../report"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
command -v "$CHROME" >/dev/null 2>&1 || CHROME="$(command -v chromium || command -v google-chrome)"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/style.css" <<'CSS'
@page { size: A4; margin: 16mm 17mm; }
body { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45;
       color: #1d1d1f; max-width: none; margin: 0; hyphens: auto; }
h1 { font-size: 19pt; margin: 0 0 6pt; color: #0b3d91; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; color: #0b3d91; border-bottom: 1px solid #d0d7e2; padding-bottom: 2pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; }
h2, h3 { break-after: avoid; }
h1 ~ h1 { break-before: page; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 8pt 0; break-inside: avoid; }
th, td { border: 1px solid #d0d7e2; padding: 3pt 5pt; }
th { background: #eef2f8; }
img { max-width: 100%; display: block; margin: 6pt auto; break-inside: avoid; }
code { font-family: Menlo, monospace; font-size: 9pt; background: #f3f4f6; padding: 0 2pt; }
pre { background: #f3f4f6; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
blockquote { border-left: 3px solid #0b3d91; margin: 6pt 0; padding: 2pt 10pt; color: #374151; }
math[display="block"] { margin: 6pt 0; }
CSS

build() {  # build <report.md> <annex.md> <output.pdf> <lang> <title>
  { cat "$1"; printf '\n\n'; cat "$2"; } > "$tmp/$4.md"
  pandoc "$tmp/$4.md" --from markdown --to html5 --standalone --math-method=mathml \
    --embed-resources --resource-path=. --css "$tmp/style.css" \
    --metadata lang="$4" --metadata pagetitle="$5" -o "$tmp/$4.html"
  "$CHROME" --headless --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$PWD/$3" "file://$tmp/$4.html" 2>/dev/null
  echo "Wrote $PWD/$3"
}

build rapport.md annexe_ia.md rapport.pdf fr "Rapport pso-hpo"
build report_en.md ai_annex_en.md report_en.pdf en "pso-hpo report"

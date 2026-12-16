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
@page {
  size: A4;
  margin: 16mm 17mm 19mm 17mm;
  @bottom-right {
    content: counter(page) " / " counter(pages);
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8.5pt;
    color: #596b78;
  }
}
body { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 10pt; line-height: 1.39;
       color: #1d1d1f; max-width: none; margin: 0; hyphens: auto; }
h1 { font-size: 18pt; margin: 0 0 6pt; color: #0b3d91; hyphens: none; }
h2 { font-size: 13pt; margin: 13pt 0 5pt; color: #0b3d91; border-bottom: 1px solid #d0d7e2; padding-bottom: 2pt; hyphens: none; }
h3 { font-size: 11pt; margin: 9pt 0 4pt; hyphens: none; }
h2, h3, h4 { break-after: avoid; }
h1 ~ h1 { break-before: page; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; margin: 7pt 0; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border: 1px solid #d0d7e2; padding: 2.5pt 4.5pt; hyphens: none; }
th { background: #eef2f8; }
figure { margin: 8pt auto; text-align: center; break-inside: avoid; }
img { max-width: 100%; display: block; margin: 0 auto; break-inside: avoid; }
figcaption { font-size: 8.8pt; font-style: italic; color: #4b5563; margin-top: 3pt; }
code { font-family: Menlo, monospace; font-size: 8.8pt; background: #f3f4f6; padding: 0 2pt; hyphens: none; white-space: nowrap; }
pre { background: #f3f4f6; padding: 6pt; font-size: 8.3pt; white-space: pre-wrap; hyphens: none; break-inside: avoid; }
pre code { white-space: pre-wrap; background: transparent; padding: 0; }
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

# Overleaf project — Paper 1

Upload to Overleaf: **New Project -> Upload Project -> zip this folder**
(or `paper1_overleaf.zip`). Set the main document to `main.tex`.

Layout:
- `main.tex`          preamble + \input of each section (USENIX template)
- `references.tex`    bibliography (thebibliography; no BibTeX needed)
- `usenix2019_v3.sty` USENIX Security style
- `sections/`         one .tex per section (abstract, introduction, ...)
- `figures/`          all figures (.pdf); resolved via \graphicspath

Build on Overleaf: compiler = pdfLaTeX, main document = main.tex.

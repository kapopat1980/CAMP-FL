# Manuscript generation
Run from the repository root after `analyze.py`, `figs.py` and `dp_analysis.py`:
```
PYTHONPATH=.:paper python paper/narrative.py      # numbers -> paper/narrative.json
python paper/build_paper.py                         # -> paper/paper_spec.json
npm install docx && node paper/render.js paper/paper_spec.json manuscript.docx
```

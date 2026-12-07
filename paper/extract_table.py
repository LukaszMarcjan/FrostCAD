"""Print one table of a LaTeX file written by gen_tables.py, selected by its label.

    python paper/extract_table.py out/tables.tex tab:routing
"""
import re
import sys

path, label = sys.argv[1], sys.argv[2]
text = open(path, encoding="utf-8").read()
for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", text, re.S):
    if "\\label{%s}" % label in m.group(0):
        print(m.group(0))
        break
else:
    raise SystemExit(f"{label} not found in {path}")

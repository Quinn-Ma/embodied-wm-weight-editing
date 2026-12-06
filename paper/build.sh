#!/bin/bash
# build the draft (TeX Live / TinyTeX with latexmk)
cd "$(dirname "$0")"
export PATH=$HOME/.local/bin:$PATH
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1
rc=$?
grep -E "^!|undefined|Error" build.log | sort | uniq -c | head -30
echo "rc=$rc"

#!/bin/bash
# 编译论文：main.pdf 为提交用完整版（读取本地 author.tex），paper.pdf 为仓库公开版（只含姓名）
set -e
cd "$(dirname "$0")"
latexmk -silent main.tex
xelatex -interaction=nonstopmode -jobname=paper '\def\PublicVersion{}\input{main}' >/dev/null
bibtex paper >/dev/null
for i in 1 2; do xelatex -interaction=nonstopmode -jobname=paper '\def\PublicVersion{}\input{main}' >/dev/null; done
rm -f paper.aux paper.bbl paper.blg paper.log paper.out
echo "main.pdf（提交用）与 paper.pdf（公开版）已更新"

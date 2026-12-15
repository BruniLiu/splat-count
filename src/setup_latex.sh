#!/bin/bash
# 中文论文编译环境（Ubuntu，需 root）。容器重建后重新运行即可；编译：cd paper && latexmk
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends texlive-xetex texlive-lang-chinese texlive-latex-extra \
  texlive-science texlive-bibtex-extra latexmk poppler-utils fonts-noto-cjk \
  fonts-texgyre fonts-texgyre-math tex-gyre

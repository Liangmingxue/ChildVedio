#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
component_tree="$(pwd)/components//"
export TEXINPUTS="$component_tree:${TEXINPUTS-}"
export TFMFONTS="$component_tree:${TFMFONTS-}"
export VFFONTS="$component_tree:${VFFONTS-}"
export T1FONTS="$component_tree:${T1FONTS-}"
export ENCFONTS="$component_tree:${ENCFONTS-}"
export TEXFONTMAPS="$component_tree:${TEXFONTMAPS-}"
pdflatex -interaction=nonstopmode -halt-on-error DEPC_SAM2_Anonymous.tex
pdflatex -interaction=nonstopmode -halt-on-error DEPC_SAM2_Anonymous.tex
pdflatex -interaction=nonstopmode -halt-on-error DEPC_SAM2_Anonymous.tex

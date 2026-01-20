# Makefile for DeepSense ICML Paper
# Author: Ali Khalilli

PAPER = icml2025_deepsense
FIGURES = $(wildcard figures/*.tex)

.PHONY: all paper figures clean

all: paper

paper: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex references.bib icml2024.sty
	pdflatex $(PAPER)
	bibtex $(PAPER)
	pdflatex $(PAPER)
	pdflatex $(PAPER)

figures: $(FIGURES:.tex=.pdf)

figures/%.pdf: figures/%.tex
	cd figures && pdflatex $(notdir $<)

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot
	rm -f *.fls *.fdb_latexmk *.synctex.gz
	rm -f figures/*.aux figures/*.log

distclean: clean
	rm -f $(PAPER).pdf
	rm -f figures/*.pdf

# View PDF (macOS)
view: $(PAPER).pdf
	open $(PAPER).pdf

# Quick compile (single pass)
quick:
	pdflatex $(PAPER)

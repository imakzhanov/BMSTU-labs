TEXINPUTS := ../.vendor/bmstu//:
export TEXINPUTS

# Резерв памяти pdfTeX для многостраничных листингов.
export extra_mem_top ?= 5000000
export extra_mem_bot ?= 5000000

.PHONY: all clean

all: report.pdf

report.pdf: report.tex sources_bmstu.bib $(wildcard tex/*.tex inc/images/* inc/listings/* inc/listings/versions/* figures/* ../.vendor/bmstu/* ../.vendor/*.tex)
	pdflatex -interaction=nonstopmode -halt-on-error report.tex
	biber report
	pdflatex -interaction=nonstopmode -halt-on-error report.tex
	pdflatex -interaction=nonstopmode -halt-on-error report.tex

clean:
	rm -f *.aux *.log *.out *.toc *.bcf *.bbl *.blg *.run.xml *.synctex.gz

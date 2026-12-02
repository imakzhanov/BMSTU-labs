TEXINPUTS := ../.vendor/bmstu//:
export TEXINPUTS

.PHONY: all clean

all: report.pdf

report.pdf: report.tex sources_bmstu.bib $(wildcard tex/*.tex inc/images/* inc/listings/* figures/* ../.vendor/bmstu/* ../.vendor/*.tex ../code/*.py)
	pdflatex -interaction=nonstopmode -halt-on-error report.tex
	biber report
	pdflatex -interaction=nonstopmode -halt-on-error report.tex
	pdflatex -interaction=nonstopmode -halt-on-error report.tex

clean:
	rm -f *.aux *.log *.out *.toc *.bcf *.bbl *.blg *.run.xml *.synctex.gz

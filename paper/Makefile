main.pdf: main.tex refs.bib tables/*.tex figures/*.pdf
	pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
clean:
	rm -f *.aux *.log *.bbl *.blg *.out
.PHONY: clean

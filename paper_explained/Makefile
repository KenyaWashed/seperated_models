main.pdf: main.tex sections/*.tex refs.bib figures/*.pdf
	pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
clean:
	rm -f *.aux *.log *.bbl *.blg *.out *.toc sections/*.aux
.PHONY: clean

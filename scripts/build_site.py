"""Build the public GitHub Pages copy of the project page: docs/site/index.html (artifact source, no skeleton)
-> docs/index.html (served at the Pages root) with a document skeleton. Live numbers on the web copy come from docs/live.json."""
import pathlib
R = pathlib.Path(__file__).resolve().parents[1]
body = (R / "docs/site/index.html").read_text()
head = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        '<style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>\n')
(R / "docs/index.html").write_text(head + body + "\n</body></html>\n")
print("wrote docs/index.html")

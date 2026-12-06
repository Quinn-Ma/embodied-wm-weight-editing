"""Build the static project page into site/_dist (deploy that folder to Cloudflare Pages).
Fills template.html from content.json (written by make_content.py), copies figures, videos and the paper,
and renders paper thumbnails (page1-4.png) and the social preview image (og.png) with PyMuPDF.
Usage: python site/make_content.py && python site/build_site.py"""
import json, os, shutil, html

S = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(S)
OUT = os.path.join(S, "_dist")
A = os.path.join(OUT, "assets")
c = json.load(open(os.path.join(S, "content.json"), encoding="utf-8"))
tpl = open(os.path.join(S, "template.html"), encoding="utf-8").read()
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(A)
shutil.copy(os.path.join(S, "style.css"), os.path.join(OUT, "style.css"))
for src, dst in c.get("copy", []):
    p = os.path.join(R, src)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(A, dst))
    else:
        print("missing (skipped):", src)

pdf = os.path.join(A, "paper.pdf")
if os.path.exists(pdf):
    import fitz  # PyMuPDF
    doc = fitz.open(pdf)
    for i in range(min(4, len(doc))):
        doc[i].get_pixmap(dpi=80).save(os.path.join(A, f"page{i + 1}.png"))
    doc.close()
og = os.path.join(R, "paper", "figs", "spectrum.png")
if os.path.exists(og):
    shutil.copy(og, os.path.join(A, "og.png"))

out = (tpl.replace("__BODY__", c["body"]).replace("__TITLE_SHORT__", html.escape(c["title_short"]))
       .replace("__TITLE__", html.escape(c["title"])).replace("__TLDR__", html.escape(c["tldr"]))
       .replace("__REPO__", c["repo"]).replace("__SITE__", c["site"]).replace("__DATE__", c["date"]))
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(out)
print("built", os.path.join(OUT, "index.html"), len(out), "bytes;", len(os.listdir(A)), "assets")

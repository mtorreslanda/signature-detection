"""A folder of PDFs -> which ones carry a handwritten signature or initials, with the crops that prove it."""
from __future__ import annotations

import os
import time

import pandas as pd
from PIL import ImageDraw

from . import models, report

# Thresholds set on a held-out set of real scanned pages at 98 % recall: recall comes first (a missed signed
# document is worse than a false alarm that a person dismisses in a second).
THRESHOLDS = {"detector": 0.3103, "classifier": 0.2227, "vlm": 0.7966, "geo": 0.1564}
MODES = {"detector": "solo el detector", "classifier": "detector + clasificador de recortes",
         "vlm": "detector + modelo de visión local (VLM)", "geo": "detector + clasificador + VLM"}


def _overlap(a, b):
    """Intersection over the smaller box."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])), 1e-6)


def _group(found, link=0.2):
    """The detector often puts several boxes on one signature (the whole of it, part of it, it with the name below).
    Boxes on the same page that overlap at least `link` of the smaller one, directly or through a chain, form one
    area: shown once, as the union of its boxes, with the best score. found: [(score, page, image, box)]."""
    parent = list(range(len(found)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            if found[i][1] == found[j][1] and _overlap(found[i][3], found[j][3]) >= link:
                parent[root(i)] = root(j)
    areas = {}
    for i, (s, pg, im, b) in enumerate(found):
        r = root(i)
        if r not in areas:
            areas[r] = [s, pg, im, list(b)]
        else:
            a = areas[r]
            a[0] = max(a[0], s)
            a[3] = [min(a[3][0], b[0]), min(a[3][1], b[1]), max(a[3][2], b[2]), max(a[3][3], b[3])]
    return [(s, pg, im, tuple(b)) for s, pg, im, b in areas.values()]


def list_pdfs(folder, recursive=True, skip=None):
    out = []
    for root, _, files in os.walk(folder):
        if skip and os.path.abspath(root).startswith(os.path.abspath(skip)):
            continue
        out += [os.path.join(root, f) for f in files if f.lower().endswith(".pdf")]
        if not recursive:
            break
    return sorted(out)


def render_pages(path, start, stop, dpi=110):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    pages = []
    for i in range(start, min(stop, len(pdf))):
        p = pdf[i]
        pages.append(models.normalise_page(p.render(scale=dpi / 72).to_pil()))
        p.close()
    pdf.close()
    return pages


def page_count(path):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    n = len(pdf)
    pdf.close()
    return n


def scan(folder, mode, model_paths, device="auto", vlm=None, out_dir=None, threshold=None, max_pages=None,
         recursive=True, progress=True):
    """Scans every PDF in `folder`. Writes <folder>/_firmas/{resultados.csv, informe.html, recortes/}.
    Returns a DataFrame with one row per document."""
    if mode not in THRESHOLDS:
        raise ValueError(f"Modo desconocido: {mode!r}. Usa uno de {list(THRESHOLDS)}.")
    threshold = THRESHOLDS[mode] if threshold is None else threshold
    out_dir = out_dir or os.path.join(folder, "_firmas")
    crops_dir = os.path.join(out_dir, "recortes")
    os.makedirs(crops_dir, exist_ok=True)
    for f in os.listdir(crops_dir):                          # crops from a previous run (only files this tool writes)
        if f.endswith(".png") or f.endswith("_pagina.jpg"):
            os.remove(os.path.join(crops_dir, f))
    device = models.pick_device(device)
    det = models.Detector(model_paths["detector"], device)
    cls = models.Classifier(model_paths["classifier"], device) if mode in ("classifier", "geo") else None
    pdfs = list_pdfs(folder, recursive, skip=out_dir)
    bar = None
    if progress:
        try:
            import importlib.util
            if importlib.util.find_spec("ipywidgets") and importlib.util.find_spec("IPython"):
                from tqdm.notebook import tqdm           # a graphical bar in Jupyter
            else:
                from tqdm import tqdm                    # a text bar, without the ipywidgets warning
            bar = tqdm(total=len(pdfs), unit="pdf")
        except ImportError:
            pass

    def run():
        rows, t0 = [], time.time()
        for k, path in enumerate(pdfs):
            row = {"archivo": os.path.relpath(path, folder), "firma": False, "puntuacion": 0.0, "pagina": None,
                   "paginas": 0, "recortes": [], "error": ""}
            try:
                n = page_count(path)
                n = min(n, max_pages) if max_pages else n
                row["paginas"] = n
                found = []                                     # (score, page, page image, box)
                for start in range(0, n, 8):
                    pages = render_pages(path, start, min(n, start + 8))
                    for j, dets in enumerate(det.detect(pages)):
                        cands = models.nms(dets)
                        if not cands:
                            continue
                        boxes = [b for _, b in cands]
                        d = [s for s, _ in cands]
                        if mode == "detector":
                            sc = d
                        else:
                            a = cls.score([models.classifier_crop(pages[j], b) for b in boxes]) if cls else None
                            v = vlm.score([models.vlm_crop(pages[j], b) for b in boxes]) if mode in ("vlm", "geo") else None
                            sc = list(a) if mode == "classifier" else list(v) if mode == "vlm" else [float((x * y) ** .5) for x, y in zip(a, v)]
                        for s, b in zip(sc, boxes):
                            if s >= threshold:
                                found.append((float(s), start + j + 1, pages[j], b))
                            row["puntuacion"] = max(row["puntuacion"], round(float(s), 4))
                if found:
                    found.sort(key=lambda t: -t[0])
                    row["firma"], row["pagina"] = True, found[0][1]
                    base = os.path.splitext(os.path.basename(path))[0][:60]
                    shown = sorted(_group(found), key=lambda t: -t[0])[:4]   # one crop per signature area
                    for i, (s, pg, im, b) in enumerate(shown):
                        crop = im.crop((max(0, b[0] - 30), max(0, b[1] - 30), min(im.width, b[2] + 30), min(im.height, b[3] + 30)))
                        name = f"{k:04d}_{base}_p{pg}_{i + 1}.png"
                        crop.save(os.path.join(crops_dir, name))
                        thumb = im.copy()
                        ImageDraw.Draw(thumb).rectangle(b, outline=(220, 30, 30), width=6)
                        thumb.thumbnail((360, 480))
                        thumb_name = name.replace(".png", "_pagina.jpg")
                        thumb.save(os.path.join(crops_dir, thumb_name), quality=82)
                        row["recortes"].append({"recorte": name, "pagina_img": thumb_name, "pagina": pg, "puntuacion": round(s, 3)})
            except Exception as e:                              # a broken PDF does not stop the batch
                row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            if bar is not None:
                bar.update(1)
        return rows, time.time() - t0

    if mode in ("vlm", "geo"):
        with vlm:
            rows, secs = run()
    else:
        rows, secs = run()
    if bar is not None:
        bar.close()
    df = pd.DataFrame(rows)
    df["pagina"] = df["pagina"].astype("Int64")
    df.drop(columns=["recortes"]).to_csv(os.path.join(out_dir, "resultados.csv"), index=False, lineterminator="\n")
    report.write(os.path.join(out_dir, "informe.html"), df, folder, MODES[mode], threshold, secs, device)
    df.attrs.update(out_dir=out_dir, seconds=secs, mode=mode, threshold=threshold, device=device, folder=folder)
    return df

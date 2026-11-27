"""The results, as an HTML report saved next to the PDFs and as a view inside the notebook."""
from __future__ import annotations

import base64
import html
import os

CSS = """
.sf{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;color:#1a1a1a;max-width:1100px}
.sf h1{font-size:22px;margin:0 0 4px}.sf .sum{color:#555;margin:0 0 14px;font-size:14px}
.sf .kpis{display:flex;gap:12px;margin:10px 0 18px}.sf .kpi{border:1px solid #ddd;border-radius:8px;padding:8px 14px;background:#fff}
.sf .kpi b{display:block;font-size:22px}.sf .kpi span{font-size:12px;color:#666}
.sf .doc{background:#fff;border:1px solid #ddd;border-left:4px solid #2e7d4f;border-radius:8px;padding:10px 12px;margin:10px 0}
.sf .doc h3{margin:0 0 4px;font-size:14px;word-break:break-all}.sf .meta{font-size:12px;color:#666;margin-bottom:8px}
.sf .crops{display:flex;flex-wrap:wrap;gap:12px}.sf .crop{font-size:12px;color:#555;text-align:center}
.sf .crop .pair{display:flex;gap:6px;align-items:flex-start}.sf .crop img{border:1px solid #ccc;background:#fafafa}
.sf .crop .sig{max-width:320px;max-height:160px}.sf .crop .pg{max-width:90px}
.sf .bar{height:6px;background:#eee;border-radius:3px;margin-top:4px}.sf .bar i{display:block;height:6px;border-radius:3px;background:#2e7d4f}
.sf details{margin-top:18px;font-size:13px}.sf summary{cursor:pointer;font-weight:600}
.sf table{border-collapse:collapse;margin-top:8px}.sf td,.sf th{border-bottom:1px solid #eee;padding:4px 10px;text-align:left}
.sf .err{color:#b23a3a}
"""


def _img(src, cls, alt):
    return f"<img class='{cls}' src='{src}' alt='{html.escape(alt)}' loading='lazy'>"


def _body(df, folder, mode, threshold, secs, device, src):
    signed = df[df.firma]
    unsigned = df[~df.firma & (df.error == "")]
    errors = df[df.error != ""]
    pages = int(df.paginas.sum())
    p = [f"<div class='sf'><h1>Documentos con firma</h1>",
         f"<p class='sum'>Carpeta <b>{html.escape(str(folder))}</b> · {html.escape(mode)} · umbral {threshold:g} · "
         f"{device.upper()} · {secs:.0f} s</p>",
         "<div class='kpis'>"
         f"<div class='kpi'><b>{len(signed)}</b><span>con firma</span></div>"
         f"<div class='kpi'><b>{len(unsigned)}</b><span>sin firma</span></div>"
         f"<div class='kpi'><b>{len(df)}</b><span>PDF · {pages} páginas</span></div>"
         + (f"<div class='kpi'><b>{len(errors)}</b><span>no se pudieron leer</span></div>" if len(errors) else "") + "</div>"]
    if len(signed):
        p.append("<p class='sum'>Ordenados de más dudoso a más seguro: revisa primero los de arriba.</p>")
    for _, r in signed.sort_values("puntuacion").iterrows():
        p.append(f"<div class='doc'><h3>{html.escape(r.archivo)}</h3><div class='meta'>firma en la página {r.pagina} de {r.paginas}"
                 f" · puntuación {r.puntuacion:.2f}</div><div class='crops'>")
        for c in r.recortes:
            p.append(f"<div class='crop'><div class='pair'>{_img(src(c['recorte']), 'sig', 'firma')}"
                     f"{_img(src(c['pagina_img']), 'pg', 'página')}</div>pág. {c['pagina']} · {c['puntuacion']:.2f}"
                     f"<div class='bar'><i style='width:{min(100, c['puntuacion'] * 100):.0f}%'></i></div></div>")
        p.append("</div></div>")
    if len(unsigned):
        p.append(f"<details><summary>{len(unsigned)} documentos sin firma</summary><table><tr><th>Archivo</th><th>Páginas</th>"
                 "<th>Puntuación máxima</th></tr>" + "".join(
                     f"<tr><td>{html.escape(r.archivo)}</td><td>{r.paginas}</td><td>{r.puntuacion:.2f}</td></tr>"
                     for _, r in unsigned.sort_values("puntuacion", ascending=False).iterrows()) + "</table></details>")
    if len(errors):
        p.append("<details open><summary class='err'>No se pudieron leer</summary><table>" + "".join(
            f"<tr><td>{html.escape(r.archivo)}</td><td class='err'>{html.escape(r.error)}</td></tr>" for _, r in errors.iterrows())
            + "</table></details>")
    p.append("</div>")
    return "".join(p)


def write(path, df, folder, mode, threshold, secs, device):
    body = _body(df, folder, mode, threshold, secs, device, lambda name: "recortes/" + name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><html lang='es'><meta charset='utf-8'><title>Documentos con firma</title>"
                f"<style>body{{margin:24px;background:#f6f6f4}}{CSS}</style>{body}</html>")


def show(df):
    """Displays the report inside the notebook (images embedded, so it works wherever the notebook is)."""
    from IPython.display import HTML, display
    crops = os.path.join(df.attrs["out_dir"], "recortes")

    def src(name):
        mime = "image/png" if name.endswith(".png") else "image/jpeg"
        with open(os.path.join(crops, name), "rb") as f:
            return f"data:{mime};base64," + base64.b64encode(f.read()).decode()
    display(HTML(f"<style>{CSS}</style>" + _body(df, df.attrs.get("folder", ""), scan_mode_label(df), df.attrs["threshold"],
                                                 df.attrs["seconds"], df.attrs["device"], src)))


def scan_mode_label(df):
    from .scan import MODES
    return MODES.get(df.attrs.get("mode"), "")

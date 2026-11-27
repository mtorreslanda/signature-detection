"""Models: the signature detector (YOLOS), the crop classifier (DINOv2) and the optional local VLM."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
import time
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageDraw

PAGE_HEIGHT = 1250          # pages are scaled to this height before detection (≈110 dpi), as when thresholds were set


def pick_device(prefer: str = "auto") -> str:
    """'cuda' for NVIDIA or AMD (ROCm) GPUs, 'mps' on Apple silicon, else 'cpu'."""
    if prefer != "auto":
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalise_page(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    f = PAGE_HEIGHT / im.height
    return im if abs(f - 1) < 0.02 else im.resize((max(1, round(im.width * f)), PAGE_HEIGHT), Image.BILINEAR)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


def nms(dets, thr=0.5, k=8):
    """dets: [(score, box)]. Drops overlaps and keeps the k best."""
    out = []
    for s, b in sorted(dets, key=lambda t: -t[0]):
        if all(_iou(b, o[1]) < thr for o in out):
            out.append((s, b))
        if len(out) >= k:
            break
    return out


class Detector:
    """Fine-tuned YOLOS signature detector. detect(pages) -> per page, [(score, (x0, y0, x1, y1))]."""

    def __init__(self, path: str, device: str, side: int = 640):
        from transformers import AutoImageProcessor, YolosForObjectDetection
        self.device = device
        self.proc = AutoImageProcessor.from_pretrained(path, use_fast=False)
        self.proc.size = {"height": side, "width": side}
        self.model = YolosForObjectDetection.from_pretrained(path, use_safetensors=True).to(device).eval()

    @torch.no_grad()
    def detect(self, pages, min_score=0.01, batch=8):
        res = []
        for a in range(0, len(pages), batch):
            chunk = pages[a:a + batch]
            pv = self.proc(images=chunk, return_tensors="pt")["pixel_values"].to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                out = self.model(pixel_values=pv)
            out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
            sizes = torch.tensor([[p.height, p.width] for p in chunk], device=self.device)
            for p in self.proc.post_process_object_detection(out, threshold=min_score, target_sizes=sizes):
                res.append([(float(s), tuple(b)) for s, b in zip(p["scores"].tolist(), p["boxes"].tolist())])
        return res


def classifier_crop(im: Image.Image, box, margin=0.25, minimum=24, side=224) -> Image.Image:
    """The box widened 25 % per side (at least 24 px), squared with white padding, at 224 x 224."""
    x0, y0, x1, y1 = box
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    mx, my = max(w * margin, minimum), max(h * margin, minimum)
    c = im.crop((int(x0 - mx), int(y0 - my), int(x1 + mx), int(y1 + my)))
    s = max(c.size)
    canvas = Image.new("RGB", (s, s), "white")
    canvas.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return canvas.resize((side, side), Image.BILINEAR)


class Classifier:
    """DINOv2-small crop classifier: P(the crop is a handwritten signature or initials)."""

    def __init__(self, path: str, device: str):
        from safetensors.torch import load_file
        from transformers import Dinov2Model
        self.device = device
        self.net = Dinov2Model.from_pretrained(path, use_safetensors=True).to(device).eval()
        self.head = torch.nn.Linear(2 * self.net.config.hidden_size, 1).to(device)
        self.head.load_state_dict(load_file(os.path.join(path, "head.safetensors"), device=device))
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def score(self, crops, batch=64):
        out = []
        for a in range(0, len(crops), batch):
            x = torch.from_numpy(np.stack([np.asarray(c, dtype=np.uint8) for c in crops[a:a + batch]])).to(self.device)
            x = (x.permute(0, 3, 1, 2).float().div(255) - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                h = self.net(pixel_values=x).last_hidden_state
                f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            out.append(self.head(f.float()).squeeze(1).sigmoid().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


# ---------------------------------------------------------------- optional: a local vision-language model (llama.cpp)
VLM_QUESTION = ("This is a crop from a scanned document (it may be in English or Spanish). Inside the RED box, is there "
                "a HANDWRITTEN signature or handwritten initials (a signature mark, 'rúbrica')? Printed text, typed "
                "names, logos, stamps, printed script fonts, handwritten numbers or dates and other handwritten notes do "
                "NOT count. Answer with exactly one word: yes or no.")


def vlm_crop(im: Image.Image, box, margin=0.6, minimum=80, side=512) -> Image.Image:
    x0, y0, x1, y1 = box
    mx, my = max((x1 - x0) * margin, minimum), max((y1 - y0) * margin, minimum)
    a = (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(im.width, int(x1 + mx)), min(im.height, int(y1 + my)))
    c = im.crop(a).convert("RGB")
    ImageDraw.Draw(c).rectangle((x0 - a[0], y0 - a[1], x1 - a[0], y1 - a[1]), outline=(255, 0, 0), width=3)
    c.thumbnail((side, side))
    return c


class VLM:
    """A local llama.cpp server with a vision model. If none is running at `url`, it starts `server` with
    `model` + `mmproj` on 127.0.0.1 and stops it at the end. score(crops) -> P(yes) for each crop."""

    def __init__(self, url="http://127.0.0.1:8091", server=None, model=None, mmproj=None, wait=300):
        self.url, self.server, self.model, self.mmproj, self.wait = url.rstrip("/"), server, model, mmproj, wait
        self.proc = None

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def can_run(self) -> bool:
        return self.alive() or all(p and os.path.exists(p) for p in (self.server, self.model, self.mmproj))

    def __enter__(self):
        if self.alive():
            return self
        if not self.can_run():
            raise RuntimeError("No hay un servidor VLM en marcha ni rutas válidas para arrancarlo.")
        port = self.url.rsplit(":", 1)[-1]
        self.proc = subprocess.Popen([self.server, "-m", self.model, "--mmproj", self.mmproj, "-ngl", "99", "-c", "8192",
                                      "--host", "127.0.0.1", "--port", port, "--no-webui"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        t0 = time.time()
        while not self.alive():
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server se cerró al arrancar (código {self.proc.returncode}).")
            if time.time() - t0 > self.wait:
                self.__exit__()
                raise RuntimeError(f"llama-server no respondió en {self.wait} s.")
            time.sleep(2)
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
        return False

    def score_one(self, img: Image.Image) -> float:
        b = io.BytesIO()
        img.save(b, "PNG")
        body = {"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}},
                    {"type": "text", "text": VLM_QUESTION}]}],
                "max_tokens": 3, "temperature": 0, "logprobs": True, "top_logprobs": 10,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            tops = json.load(r)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        py = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().lower() in ("yes", "sí", "si"))
        pn = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().lower() == "no")
        return py / (py + pn) if py + pn > 0 else 0.0

    def score(self, crops):
        return np.array([self.score_one(c) for c in crops])

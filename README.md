# Signature detection in documents

**Point it at a folder of PDFs; it tells you which ones carry a handwritten signature or initials, and shows you each signature it found.**

Reviewing which of hundreds of scanned contracts are actually signed is slow, and a missed signature costs more than a false alarm. This tool reads every PDF in a folder, finds handwritten signatures and initials (*rúbricas*) on every page, and returns the list of signed documents with a crop of each signature and the page it is on. It is tuned for recall: a person reviews what it flags, so it is built not to let a signed document through.

Everything runs locally, on a GPU if there is one. No document leaves the machine.

![The report: signed documents with each signature cropped and its page marked](media/report.png)

<sub>The report on ten PDFs built from public scanned document datasets: the signed documents, from the most doubtful to the most certain, each signature cropped next to its page with the box in red. The first one is a handwritten mark, flagged for review as intended.</sub>

| | |
|---|---|
| Signatures found on real scanned pages | **96.6 %** with the detector alone |
| Ranking quality (AUC) | **0.943** detector · **0.978** with the local vision model · **0.984** with classifier + vision model |
| False alarms at 95 % recall | **28 %** detector · **6 %** with the vision model |
| Speed | about 13 pages per second on one desktop GPU (classifier mode) · ~0.2 s per candidate for the vision model |

---

## Run it

1. Install the requirements (a CUDA or ROCm build of PyTorch if you have an NVIDIA or AMD GPU):

   ```
   pip install -r requirements.txt
   ```
2. Open [`buscar_firmas.ipynb`](buscar_firmas.ipynb), set the folder in the first cell and run the four cells in order. The first run downloads the models (about 600 MB) from this repository's release and checks their SHA-256.
3. The results appear in the notebook and are saved in a `_firmas` subfolder of your folder: `informe.html` (the report), `resultados.csv` and the signature crops. The PDFs are never modified.

![The notebook: configure, prepare and scan](media/notebook.png)

<sub>The notebook picks the GPU, downloads and verifies the models, chooses the mode and scans the folder with a progress bar: 10 PDFs in 3 seconds.</sub>

The notebook is in Spanish.

### Modes

| Mode | What it uses | Needs | Recall · false alarms* |
|---|---|---|---|
| `detector` | the signature detector | — | 95 % · 30 % |
| `classifier` | detector + a crop classifier that re-checks each candidate | — | 90 % · 9 % |
| `vlm` | detector + a local vision-language model that re-checks each candidate | llama.cpp + Qwen3.5-9B | 90 % · 3 % |
| `geo` | detector + classifier + vision model, combined | llama.cpp + Qwen3.5-9B | 94 % · 9 % |
| `auto` | `geo` if the vision model is available, otherwise `classifier` | — | — |

\* On real scanned pages that were not used to set the thresholds: share of signed pages found, and share of unsigned pages flagged. Every threshold was fixed beforehand at 98 % recall on a separate set of real pages.

The vision model is optional. To use it, point the notebook to [`llama-server`](https://github.com/ggml-org/llama.cpp/releases) and to `Qwen3.5-9B-Q6_K.gguf` + `mmproj-F16.gguf` from [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF); the notebook starts the server on 127.0.0.1 and stops it at the end.

---

## How it works

1. **Pages.** Each PDF is rendered page by page with PDFium at about 110 dpi, in batches, so memory does not grow with the length of the document.
2. **Detector.** A YOLOS transformer object detector, fine-tuned for signatures and initials on public document datasets and synthetic signed documents, proposes candidate boxes on every page. Overlapping boxes are merged and the eight best per page are kept.
3. **Second opinion (optional).**
   - **Crop classifier:** a DINOv2-small backbone with a linear head looks at each candidate with some context around it and scores whether it is a handwritten signature.
   - **Vision-language model:** each candidate, with the box drawn in red, goes to Qwen3.5-9B running locally through llama.cpp, with a fixed question; the score is the probability of *yes* from the model's log-probabilities. It removes most false alarms: logos, stamps, printed script fonts, typed names.
   - **Combined:** the geometric mean of the two.

   ![Candidates kept and dropped by the classifier](media/classifier.png)

   <sub>Real candidates from the same pages. The detector is confident about a "Copy" stamp and a line of a form (0.96 and 0.85); the classifier gives them 0.00 and keeps only the signatures.</sub>
4. **Decision.** A document is flagged when any candidate on any page scores above the mode's threshold. The report lists the flagged documents from the most doubtful to the most certain, with up to four crops each and the page with the box marked.

## What mattered

- **Recall first.** Thresholds are set at 98 % recall on a held-out set of real pages, never on the pages used to report results.
- **Unlabelled is not negative.** In public document datasets, about one in five of the hard "no signature" examples actually contained one; training on them as negatives hurt. Clean negatives fixed it.
- **A second opinion is cheaper than a better detector.** At the same recall, the vision model cuts false alarms on real scans from 28 % to 6 %.
- **Safe by construction.** Weights are loaded only from `safetensors`, downloads are checked by SHA-256, no remote code is executed, and the tool can only write inside its own output folder.

---

## Repository

| | |
|---|---|
| [`buscar_firmas.ipynb`](buscar_firmas.ipynb) | The notebook: configure, prepare, scan, results |
| [`sigfind/`](sigfind) | The code: models, folder scan, report, model download |
| [`requirements.txt`](requirements.txt) | Python dependencies |

**Stack:** Python · PyTorch · Hugging Face Transformers (YOLOS, DINOv2) · PDFium · llama.cpp · Qwen3.5-9B (vision) · AMD ROCm / NVIDIA CUDA / CPU.

© 2026 Miguel A. Castro · [mtorreslanda.com](https://mtorreslanda.com)

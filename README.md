---
title: Smart Resume Matcher
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
---

# Smart Resume Matcher

Upload several resumes (PDF, DOCX, or scanned images) plus one job description. The app **ranks the resumes by fit and explains why**.
It combines **OCR + NLP + Deep Learning** (Tesseract, spaCy, sentence-transformers).

## Pipeline

```
 Resume files (PDF / DOCX / PNG / JPG)           Job description (text or file)
        |                                                   |
        v                                                   v
 [1] extract.py   pdfplumber | python-docx | Tesseract OCR (auto-fallback for scanned pages)
        |
        v
 [2] preprocess.py   remove junk characters, fix spacing
        |
        v
 [3] nlp.py   spaCy + regex + PhraseMatcher(skills.csv)
        |      -> name, email, phone, skills, education, years of experience
        v
 [4] matcher.py
        |   semantic   = cosine(MiniLM embeddings)        (default weight 0.50)
        |   skill      = % of job skills found in resume   (default weight 0.35)
        |   experience = resume years / required years     (default weight 0.15)
        v
 final score -> ranking + matched/missing skills + plain-English reason  -> Streamlit UI / CSV
```

## Setup

Requires Python 3.10+ and two external programs:

**Tesseract OCR**
- Windows: install from <https://github.com/UB-Mannheim/tesseract/wiki> (default path `C:\Program Files\Tesseract-OCR\tesseract.exe`)
- macOS: `brew install tesseract`
- Linux: `sudo apt install tesseract-ocr`

**Poppler** (renders scanned PDF pages for OCR)
- Windows: `winget install oschwartz10612.Poppler`
- macOS: `brew install poppler`
- Linux: `sudo apt install poppler-utils`

On Windows, the paths to both programs are set at the top of [src/extract.py](src/extract.py) (`TESSERACT_PATH`, `POPPLER_PATH`) — edit them if yours differ. On Mac/Linux nothing needs changing.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run

```bash
streamlit run app.py              # web app
python -m pytest                  # tests
python -m src.evaluate            # evaluation (also refreshes the table below)
```

## Evaluation results

12 fake resumes x 2 job descriptions with graded relevance labels (0-3) in `data/samples/`.
Precision@3 counts labels >= 2 as relevant.

<!-- RESULTS:START -->
| Method | Precision@3 | nDCG@5 |
|---|---|---|
| TF-IDF baseline | 1.0 | 0.997 |
| Sentence-Transformer | 1.0 | 0.992 |
| Hybrid (full score) | 1.0 | 0.997 |
<!-- RESULTS:END -->

Note: the sample set is tiny and synthetic, so use it as a sanity check, not a benchmark.

## Screenshots

_Add screenshots here: `docs/ranking.png`, `docs/details.png`._

## Project structure

```
app.py                Streamlit UI
src/extract.py        text extraction + OCR
src/preprocess.py     cleaning
src/nlp.py            information extraction
src/matcher.py        scoring + explanations
src/evaluate.py       TF-IDF vs transformer evaluation
data/skills.csv       skills + aliases (edit to add your own)
data/samples/         fake resumes, job descriptions, labels
tests/                pytest tests
```

## Future improvements

- Fine-tune the embedding model on real hiring data
- Section-aware parsing (separate experience / projects / education embeddings)
- Skill weighting (must-have vs nice-to-have) and skill-gap suggestions
- Multi-language resumes, better layout handling for two-column PDFs
- Bias checks (mask names / gender / age cues before scoring)
- Export a PDF report and persist past rankings

## Deploy as a website

**Hugging Face Spaces (free, Docker):**
1. Create an account at <https://huggingface.co>, then *New Space* -> SDK **Docker** -> blank.
2. Push this folder to the Space's git repo (`git remote add space https://huggingface.co/spaces/<you>/<space>` then `git push space main`).
3. The `Dockerfile` installs Tesseract, Poppler, spaCy and the embedding model. The build takes a few minutes, then the site is live at `https://<you>-<space>.hf.space`.

**Streamlit Community Cloud:** push to GitHub, then at <https://share.streamlit.io> click *New app*, pick the repo, main file `app.py`, and under *Advanced settings* choose Python 3.11. `packages.txt` installs Tesseract/Poppler and `requirements.txt` already includes the spaCy model.

On Linux hosts the Windows paths in `src/extract.py` are ignored automatically; the apt-installed tools are used.

**Docker anywhere:** `docker build -t resume-matcher . && docker run -p 8501:8501 resume-matcher`

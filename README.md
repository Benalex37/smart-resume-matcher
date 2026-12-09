# Smart Resume Matcher

**Live demo: https://smart-resume-matcher-tajiybvkfeamna5boluddy.streamlit.app/**

Upload several resumes (PDF, DOCX or scanned images) plus one job description. The app **ranks the candidates by how well they fit the job and explains why**, in plain English.

It combines three areas of AI in one pipeline: **OCR** (reading scanned documents), **NLP** (understanding text and pulling out facts) and **Deep Learning** (sentence embeddings that capture meaning).

> The demo is public. Please use sample or fake resumes, not real personal data. Sample files are in `data/samples/`.

## The problem it solves

Recruiters often get dozens or hundreds of resumes for one role. Reading them all is slow, inconsistent and easy to get wrong. Simple keyword search misses good candidates who use different words ("ML" vs "machine learning"), and it can't read scanned PDFs or photos at all.

Smart Resume Matcher helps by:
- **Reading any format**: text PDFs, scanned PDFs, photos of resumes, and Word files.
- **Understanding meaning, not just keywords**: a resume about "building language models" still matches a job asking for "NLP".
- **Showing its work**: every rank comes with matched skills, missing skills and a short written reason, so the result isn't a black box.
- **Letting you decide what matters**: sliders change how much meaning, skills or experience count.

## How it works

```
 Resume files (PDF / DOCX / PNG / JPG)              Job description (text or file)
        |                                                      |
        v                                                      v
 1. EXTRACTION   pdfplumber | python-docx | Tesseract OCR (auto-fallback for scanned pages)
        |
        v
 2. CLEANING     remove junk characters, fix spacing
        |
        v
 3. INFORMATION EXTRACTION   spaCy + regex + skill matcher
        |        -> name, email, phone, skills, education, years of experience
        v
 4. SCORING
        |   semantic   = how close the meaning is          (default weight 50%)
        |   skills     = share of required skills found     (default weight 35%)
        |   experience = candidate years vs required years  (default weight 15%)
        v
 5. RANKING + EXPLANATION -> ranked table, chart, matched/missing skills, written reason, CSV export
```

### Step by step

1. **Text extraction.** Text PDFs are read directly with `pdfplumber`. If a page has almost no text (a scan), the app renders it as an image and runs Tesseract OCR on it automatically. Images use OCR directly, and Word files are read with `python-docx`. Empty, corrupt or unsupported files produce a clear message instead of crashing.
2. **Cleaning.** Strange symbols, bullets and uneven spacing are normalised so later steps see consistent text.
3. **Information extraction.** `spaCy` and regular expressions find the candidate's name, email, phone number, education and years of experience (either stated, like "5 years of experience", or calculated from date ranges like "2019 - Present"). Skills are found with spaCy's `PhraseMatcher` against a list of about 200 skills in `data/skills.csv`, including aliases ("ML", "sklearn", "Postgres").
4. **Scoring.** Three scores are combined into one final score (see below).
5. **Explanation.** Each candidate gets the skills they match, the required skills they lack, and a sentence explaining their rank.

## Core concepts

**Sentence embeddings (deep learning).** The `all-MiniLM-L6-v2` model from `sentence-transformers` turns a whole text into a list of 384 numbers (a vector) that represents its meaning. Texts with similar meaning end up with similar vectors, even if they share few words.

**Cosine similarity.** To compare a resume with the job, the app measures the angle between their two vectors. A score near 1 means very similar meaning, near 0 means unrelated. This is the *semantic score*.

**Skill matching (NLP).** The *skill score* is the percentage of the job's required skills that appear in the resume. Matching uses a dictionary with aliases, and very short names like "C", "R" and "Go" are matched only with exact capitalisation to avoid false hits on ordinary words.

**Experience score.** Candidate years divided by required years, capped at 100%. If the job states no requirement, everyone gets full marks.

**Final score.**
```
final = 0.50 x semantic + 0.35 x skills + 0.15 x experience
```
The weights can be changed live in the sidebar and are normalised to add up to 100%.

**Why combine them?** Meaning alone can rank a related but unqualified person too high. Skills alone miss synonyms and context. Together they are more reliable, and the split makes the explanation easy to understand.

## Features

- Upload several resumes at once (PDF, DOCX, PNG, JPG), with OCR for scans
- Job description by pasting text or uploading a file
- Ranked table with score bars and a plotly chart of the results
- Candidate detail view: extracted contact details, education, experience, skill chips and written explanation
- Adjustable score weights
- Download results as CSV
- Graceful error handling for bad files; upload limits of 10 resumes and 5 MB per file
- Embedding model is cached so the app stays responsive

## Evaluation

The method was tested on 12 fake resumes against 2 job descriptions, with hand-labelled relevance scores (0 to 3) in `data/samples/`. **Precision@3** is the share of the top 3 results that are truly relevant (label 2 or higher). **nDCG@5** measures how well the ranking order matches the labels.

<!-- RESULTS:START -->
| Method | Precision@3 | nDCG@5 |
|---|---|---|
| TF-IDF baseline | 1.0 | 0.997 |
| Sentence-Transformer | 1.0 | 0.992 |
| Hybrid (full score) | 1.0 | 0.997 |
<!-- RESULTS:END -->

**Honest reading of this table:** the sample set is small and the irrelevant resumes come from unrelated fields (nursing, accounting), so even a simple TF-IDF baseline ranks it almost perfectly. It confirms the pipeline works, but it is not a benchmark. The semantic approach is expected to matter more on real resumes where candidates describe the same skills in different words.

## Tech stack

| Area | Tools |
|---|---|
| Interface | Streamlit, plotly, pandas |
| OCR | Tesseract, pytesseract, pdf2image (Poppler), Pillow |
| File reading | pdfplumber, python-docx |
| NLP | spaCy (`en_core_web_sm`), regex, PhraseMatcher |
| Deep learning | sentence-transformers (`all-MiniLM-L6-v2`), PyTorch |
| Evaluation | scikit-learn (TF-IDF baseline), custom Precision@k and nDCG |
| Testing | pytest |

## Project structure

```
app.py                Streamlit web interface
src/extract.py        text extraction + OCR fallback
src/preprocess.py     text cleaning
src/nlp.py            name, email, phone, skills, education, experience
src/matcher.py        scoring, ranking and explanations
src/evaluate.py       TF-IDF vs transformer evaluation
data/skills.csv       ~200 skills with aliases (easy to extend)
data/samples/         fake resumes, job descriptions, relevance labels
tests/                tests for extraction, skill matching and scoring
```

## Limitations

- Name, education and experience extraction use simple rules and can miss unusual resume layouts (for example heavily designed two-column PDFs).
- Skills are limited to the ones in `skills.csv`.
- Scoring is a decision aid, not a hiring decision. It can reflect biases in the text it reads, so a person should always review the results.
- OCR quality depends on scan quality.

## Future improvements

- Fine-tune the embedding model on real hiring data
- Section-aware parsing (separate experience, projects and education)
- Must-have versus nice-to-have skills, and skill-gap suggestions
- Multi-language resume support
- Bias checks, such as hiding names and other personal details before scoring
- PDF report export and saved ranking history

## Screenshots

_Add screenshots here._

"""Basic tests for extraction, skill matching and scoring."""
import io
import sys
from pathlib import Path

import pytest
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extract import ExtractionError, extract_text  # noqa: E402
from src.matcher import combine, experience_score, skill_score  # noqa: E402
from src.nlp import extract_email, extract_skills, extract_years_experience  # noqa: E402
from src.preprocess import clean_text  # noqa: E402


def test_extract_txt_and_docx():
    assert "hello" in extract_text(io.BytesIO(b"hello world"), "a.txt")
    buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph("Python developer")
    doc.save(buf)
    assert "Python developer" in extract_text(io.BytesIO(buf.getvalue()), "cv.docx")


def test_extract_errors():
    with pytest.raises(ExtractionError):
        extract_text(io.BytesIO(b""), "empty.pdf")
    with pytest.raises(ExtractionError):
        extract_text(io.BytesIO(b"not a pdf"), "bad.pdf")
    with pytest.raises(ExtractionError):
        extract_text(io.BytesIO(b"x"), "file.xyz")


def test_clean_text():
    assert clean_text("Hello   \u2022 world\x00!!") .startswith("Hello - world")


def test_skills_and_aliases():
    skills = extract_skills("Experienced in ML, NLP and Postgres; wrote Python and C++ code.")
    for s in ("machine learning", "natural language processing", "postgresql", "python", "c++"):
        assert s in skills
    assert "go" not in extract_skills("I want to go home")


def test_regex_extractors():
    assert extract_email("mail me: a.b@test.com") == "a.b@test.com"
    assert extract_years_experience("Over 5 years of experience in data") == 5.0
    assert extract_years_experience("Engineer 2020 - 2023") == 3.0


def test_scoring():
    assert skill_score(["python", "sql"], ["python", "sql", "aws", "docker"]) == 0.5
    assert skill_score([], []) == 0.0
    assert experience_score(2, 4) == 0.5
    assert experience_score(10, 4) == 1.0
    assert experience_score(0, 0) == 1.0
    w = {"semantic": 0.5, "skill": 0.35, "experience": 0.15}
    assert combine(1, 1, 1, w) == pytest.approx(1.0)
    assert combine(0.5, 0.5, 0.5, {"semantic": 2, "skill": 1, "experience": 1}) == pytest.approx(0.5)

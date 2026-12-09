"""Step 3 - Information extraction with spaCy + regex.

Pulls out: name, email, phone, skills, education and years of experience.
Skills come from ``data/skills.csv`` and are matched with spaCy's
``PhraseMatcher`` (aliases such as "ML" -> "machine learning" are supported).
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

import spacy
from spacy.matcher import PhraseMatcher

SKILLS_CSV = Path(__file__).resolve().parent.parent / "data" / "skills.csv"

# Very short skill names ("C", "R", "Go") are also normal words/letters, so they
# are only accepted when written with this exact capitalisation.
CASE_SENSITIVE = {"go": "Go", "r": "R", "c": "C", "ros": "ROS", "sas": "SAS", "hive": "Hive"}

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)")
YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+[\w-]+){0,3}?\s+experience", re.I)
YEARS_RE2 = re.compile(r"experience\s*(?:of|:)?\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.I)
RANGE_RE = re.compile(
    r"\b((?:19|20)\d{2})\s*[-–to]+\s*((?:19|20)\d{2}|present|current|now)\b", re.I
)
DEGREE_RE = re.compile(
    r"\b(ph\.?d\.?|doctorate|master'?s?|m\.?sc?\.?|m\.?tech|mba|m\.?eng|"
    r"bachelor'?s?|b\.?sc?\.?|b\.?tech|b\.?e\.?|b\.?a\.?|associate'?s?|diploma)\b",
    re.I,
)
SECTION_WORDS = {
    "resume", "curriculum", "vitae", "summary", "experience", "education", "skills",
    "profile", "objective", "contact", "projects", "engineer", "developer", "scientist",
    "analyst", "manager", "intern",
}


@dataclass
class ResumeInfo:
    """Structured information pulled from one resume."""

    name: str = "Unknown"
    email: str = ""
    phone: str = ""
    skills: list[str] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    years_experience: float = 0.0


@lru_cache(maxsize=1)
def get_nlp() -> spacy.language.Language:
    """Load the spaCy model once (downloads nothing; see README setup)."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:  # model missing -> blank pipeline still allows skill matching
        return spacy.blank("en")


@lru_cache(maxsize=1)
def load_skill_table() -> dict[str, list[str]]:
    """Read skills.csv -> {canonical skill: [aliases]}."""
    table: dict[str, list[str]] = {}
    with open(SKILLS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            aliases = [a.strip() for a in (row.get("aliases") or "").split("|") if a.strip()]
            table[row["skill"].strip().lower()] = aliases
    return table


@lru_cache(maxsize=1)
def _build_matchers() -> tuple[PhraseMatcher, PhraseMatcher, dict[str, str]]:
    """Create the case-insensitive and case-sensitive PhraseMatchers."""
    nlp = get_nlp()
    lower = PhraseMatcher(nlp.vocab, attr="LOWER")
    exact = PhraseMatcher(nlp.vocab, attr="ORTH")
    label_to_skill: dict[str, str] = {}
    for skill, aliases in load_skill_table().items():
        label_to_skill[skill] = skill
        if skill in CASE_SENSITIVE:
            exact.add(skill, [nlp.make_doc(CASE_SENSITIVE[skill])])
        else:
            lower.add(skill, [nlp.make_doc(skill)])
        for alias in aliases:
            key = f"{skill}::{alias}"
            label_to_skill[key] = skill
            lower.add(key, [nlp.make_doc(alias)])
    return lower, exact, label_to_skill


def extract_skills(text: str) -> list[str]:
    """Return the sorted canonical skills mentioned in ``text``."""
    if not text:
        return []
    nlp = get_nlp()
    lower, exact, label_to_skill = _build_matchers()
    doc = nlp.make_doc(text)  # tokenizer only: fast and all we need here
    found: set[str] = set()
    for matcher in (lower, exact):
        for match_id, _s, _e in matcher(doc):
            found.add(label_to_skill[nlp.vocab.strings[match_id]])
    return sorted(found)


def extract_email(text: str) -> str:
    """First email address found, or empty string."""
    m = EMAIL_RE.search(text)
    return m.group(0) if m else ""


def extract_phone(text: str) -> str:
    """First phone-number-like string found, or empty string."""
    m = PHONE_RE.search(text)
    return m.group(0).strip() if m else ""


def extract_name(text: str) -> str:
    """Guess the candidate name: a short, letters-only line near the top,
    otherwise the first PERSON entity spaCy finds."""
    for line in text.strip().splitlines()[:6]:
        line = line.strip()
        words = line.split()
        if (
            2 <= len(words) <= 4
            and re.fullmatch(r"[A-Za-z.'\- ]+", line)
            and not SECTION_WORDS & {w.lower() for w in words}
        ):
            return line.title() if line.isupper() else line
    nlp = get_nlp()
    if nlp.has_pipe("ner"):
        for ent in nlp(text[:400]).ents:
            if ent.label_ == "PERSON":
                return ent.text.strip()
    return "Unknown"


def extract_education(text: str) -> list[str]:
    """Lines that mention a degree (deduplicated, max 4)."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip(" -")
        if line and len(line) < 160 and DEGREE_RE.search(line) and line not in out:
            out.append(line)
    return out[:4]


def extract_years_experience(text: str) -> float:
    """Years of experience: an explicit "X years of experience" statement wins,
    otherwise sum the (merged) date ranges such as "2019 - Present"."""
    explicit = [int(x) for x in YEARS_RE.findall(text) + YEARS_RE2.findall(text)]
    if explicit:
        return float(max(explicit))
    this_year = date.today().year
    spans: list[tuple[int, int]] = []
    for start, end in RANGE_RE.findall(text):
        s = int(start)
        e = this_year if not end.isdigit() else int(end)
        if 0 <= e - s <= 40:
            spans.append((s, e))
    if not spans:
        return 0.0
    spans.sort()
    total, (cur_s, cur_e) = 0, spans[0]
    for s, e in spans[1:]:  # merge overlapping ranges
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return float(total + cur_e - cur_s)


def extract_resume_info(text: str) -> ResumeInfo:
    """Run every extractor on a (cleaned) resume text."""
    return ResumeInfo(
        name=extract_name(text),
        email=extract_email(text),
        phone=extract_phone(text),
        skills=extract_skills(text),
        education=extract_education(text),
        years_experience=extract_years_experience(text),
    )


def extract_required_years(job_text: str) -> float:
    """Years of experience a job description asks for (0 if not stated)."""
    nums = [int(x) for x in YEARS_RE.findall(job_text) + YEARS_RE2.findall(job_text)]
    nums += [int(x) for x in re.findall(r"(\d{1,2})\s*\+\s*years?", job_text, re.I)]
    return float(min(nums)) if nums else 0.0

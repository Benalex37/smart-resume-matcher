"""Step 4 + 5 - Scoring resumes against a job description, plus explanations.

final = w_sem * semantic + w_skill * skill + w_exp * experience
(default weights 0.50 / 0.35 / 0.15, always normalised to sum to 1)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .nlp import ResumeInfo, extract_required_years, extract_resume_info, extract_skills
from .preprocess import clean_text

MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_WEIGHTS = {"semantic": 0.50, "skill": 0.35, "experience": 0.15}


@dataclass
class MatchResult:
    """Scores, extracted details and explanation for one resume."""

    filename: str
    info: ResumeInfo
    semantic: float
    skill: float
    experience: float
    final: float = 0.0
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    explanation: str = ""
    rank: int = 0


@lru_cache(maxsize=1)
def get_model():
    """Load the sentence-transformer once and reuse it (cached)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed(texts: list[str], model=None) -> np.ndarray:
    """Return L2-normalised embeddings, one row per text."""
    model = model or get_model()
    return np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False))


def semantic_scores(resume_texts: list[str], job_text: str, model=None) -> list[float]:
    """Cosine similarity between each resume and the job description (0-1)."""
    vecs = embed(resume_texts + [job_text], model)
    sims = vecs[:-1] @ vecs[-1]  # vectors are normalised -> dot product = cosine
    return [float(np.clip(s, 0.0, 1.0)) for s in sims]


def skill_score(resume_skills: list[str], job_skills: list[str]) -> float:
    """Share of the job's required skills that appear in the resume (0-1)."""
    if not job_skills:
        return 0.0
    return len(set(resume_skills) & set(job_skills)) / len(set(job_skills))


def experience_score(resume_years: float, required_years: float) -> float:
    """1.0 when the resume meets the requirement, proportional below it.
    If the job states no requirement every candidate gets 1.0."""
    if required_years <= 0:
        return 1.0
    return float(min(1.0, max(resume_years, 0.0) / required_years))


def combine(semantic: float, skill: float, experience: float,
            weights: dict[str, float] | None = None) -> float:
    """Weighted sum of the three scores (weights are normalised)."""
    w = weights or DEFAULT_WEIGHTS
    total = sum(w.values()) or 1.0
    return (w["semantic"] * semantic + w["skill"] * skill + w["experience"] * experience) / total


def explain(r: MatchResult, required_years: float, job_skill_count: int) -> str:
    """Short plain-English reason for a candidate's rank."""
    parts = [f"Ranked #{r.rank} with an overall score of {r.final:.0%}."]
    if r.semantic >= 0.6:
        parts.append("Their resume is very close in meaning to the job description.")
    elif r.semantic >= 0.4:
        parts.append("Their resume is moderately related to the job description.")
    else:
        parts.append("Their resume has little in common with the job description.")
    if job_skill_count:
        parts.append(f"They match {len(r.matched_skills)} of {job_skill_count} required skills"
                     + (f" but lack {', '.join(r.missing_skills[:5])}." if r.missing_skills else "."))
    yrs = r.info.years_experience
    if required_years > 0:
        parts.append(f"They show about {yrs:g} years of experience versus {required_years:g} required"
                     + (" (requirement met)." if yrs >= required_years else " (below the requirement)."))
    return " ".join(parts)


def rank_resumes(resumes: list[tuple[str, str]], job_text: str,
                 weights: dict[str, float] | None = None, model=None) -> list[MatchResult]:
    """Score and rank resumes.

    Args:
        resumes: list of ``(filename, raw_text)`` pairs.
        job_text: the job description text.
        weights: optional custom weights (keys: semantic, skill, experience).
    Returns:
        ``MatchResult`` objects sorted best-first with ``rank`` filled in.
    """
    if not resumes:
        return []
    job_text = clean_text(job_text)
    cleaned = [clean_text(t) for _, t in resumes]
    job_skills = extract_skills(job_text)
    required_years = extract_required_years(job_text)
    sems = semantic_scores(cleaned, job_text, model)

    results: list[MatchResult] = []
    for (fname, _), text, sem in zip(resumes, cleaned, sems):
        info = extract_resume_info(text)
        r = MatchResult(
            filename=fname, info=info, semantic=sem,
            skill=skill_score(info.skills, job_skills),
            experience=experience_score(info.years_experience, required_years),
            matched_skills=sorted(set(info.skills) & set(job_skills)),
            missing_skills=sorted(set(job_skills) - set(info.skills)),
        )
        r.final = combine(r.semantic, r.skill, r.experience, weights)
        results.append(r)

    results.sort(key=lambda r: r.final, reverse=True)
    for i, r in enumerate(results, 1):
        r.rank = i
        r.explanation = explain(r, required_years, len(job_skills))
    return results

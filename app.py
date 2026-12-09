"""Smart Resume Matcher - Streamlit UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.extract import ExtractionError, extract_text
from src.matcher import DEFAULT_WEIGHTS, get_model, rank_resumes

st.set_page_config(page_title="Smart Resume Matcher", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def load_model():
    """Cache the sentence-transformer so it is loaded once per server."""
    return get_model()


@st.cache_data(show_spinner=False)
def read_file(name: str, data: bytes) -> tuple[str, str]:
    """Extract text from an uploaded file -> (text, error message)."""
    import io
    try:
        return extract_text(io.BytesIO(data), filename=name), ""
    except ExtractionError as exc:
        return "", str(exc)
    except Exception as exc:  # never crash the UI on one bad file
        return "", f"Unexpected error: {exc}"


def chips(skills: list[str], color: str) -> str:
    """Render skills as small coloured HTML chips."""
    if not skills:
        return "<i>none</i>"
    style = (f"background:{color};border-radius:12px;padding:2px 10px;margin:2px;"
             "display:inline-block;font-size:0.85em;color:#111")
    return "".join(f"<span style='{style}'>{s}</span>" for s in skills)


# ---------------------------------------------------------------- sidebar ----
st.sidebar.header("Score weights")
w_sem = st.sidebar.slider("Semantic similarity", 0.0, 1.0, DEFAULT_WEIGHTS["semantic"], 0.05)
w_skill = st.sidebar.slider("Skill match", 0.0, 1.0, DEFAULT_WEIGHTS["skill"], 0.05)
w_exp = st.sidebar.slider("Experience", 0.0, 1.0, DEFAULT_WEIGHTS["experience"], 0.05)
weights = {"semantic": w_sem, "skill": w_skill, "experience": w_exp}
if sum(weights.values()) == 0:
    st.sidebar.error("At least one weight must be above 0.")
else:
    st.sidebar.caption("Weights are normalised so they always add up to 100%.")

# ------------------------------------------------------------------ inputs ---
st.title("📄 Smart Resume Matcher")
st.write("Upload resumes and a job description. Candidates are ranked by fit, with an explanation.")
st.caption("🔒 Privacy: files are processed in memory and not stored, but this is a public demo. "
           "Please use sample or fake resumes, not real personal data.")

MAX_RESUMES = 10     # keeps memory use low on free hosting
MAX_FILE_MB = 5

left, right = st.columns(2)
with left:
    st.subheader("1. Resumes")
    uploads = st.file_uploader("PDF, DOCX, PNG or JPG (scanned files use OCR)",
                               type=["pdf", "docx", "png", "jpg", "jpeg", "txt"],
                               accept_multiple_files=True)
with right:
    st.subheader("2. Job description")
    mode = st.radio("Input", ["Paste text", "Upload file"], horizontal=True, label_visibility="collapsed")
    job_text = ""
    if mode == "Paste text":
        job_text = st.text_area("Job description", height=180)
    else:
        jf = st.file_uploader("Job description file", type=["pdf", "docx", "png", "jpg", "jpeg", "txt"], key="job")
        if jf:
            job_text, err = read_file(jf.name, jf.getvalue())
            if err:
                st.error(f"{jf.name}: {err}")

run = st.button("Rank resumes", type="primary", disabled=sum(weights.values()) == 0)

if run:
    if not uploads:
        st.warning("Please upload at least one resume.")
    elif len(uploads) > MAX_RESUMES:
        st.warning(f"Please upload at most {MAX_RESUMES} resumes at a time.")
    elif any(f.size > MAX_FILE_MB * 1024 * 1024 for f in uploads):
        st.warning(f"Each file must be smaller than {MAX_FILE_MB} MB.")
    elif not job_text.strip():
        st.warning("Please provide a job description.")
    else:
        resumes: list[tuple[str, str]] = []
        for f in uploads:
            text, err = read_file(f.name, f.getvalue())
            if err:
                st.error(f"⚠️ {f.name}: {err}")
            else:
                resumes.append((f.name, text))
        if resumes:
            with st.spinner("Scoring..."):
                st.session_state["results"] = rank_resumes(resumes, job_text, weights, load_model())

# ----------------------------------------------------------------- results ---
results = st.session_state.get("results")
if results:
    st.divider()
    st.subheader("Ranking")
    df = pd.DataFrame([{
        "Rank": r.rank, "Candidate": r.info.name, "File": r.filename,
        "Score": round(r.final * 100, 1),
        "Semantic": round(r.semantic * 100, 1), "Skills": round(r.skill * 100, 1),
        "Experience": round(r.experience * 100, 1),
        "Years": r.info.years_experience,
        "Matched skills": ", ".join(r.matched_skills),
        "Missing skills": ", ".join(r.missing_skills),
        "Reason": r.explanation,
    } for r in results])

    st.dataframe(
        df[["Rank", "Candidate", "Score", "Semantic", "Skills", "Experience", "Matched skills"]],
        hide_index=True, width="stretch",
        column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
            "Semantic": st.column_config.ProgressColumn("Semantic", min_value=0, max_value=100, format="%.0f"),
            "Skills": st.column_config.ProgressColumn("Skills", min_value=0, max_value=100, format="%.0f"),
            "Experience": st.column_config.ProgressColumn("Experience", min_value=0, max_value=100, format="%.0f"),
        },
    )

    fig = px.bar(df.sort_values("Score"), x="Score", y="Candidate", orientation="h",
                 text="Score", range_x=[0, 100], title="Final match score")
    fig.update_layout(height=max(250, 50 * len(df)), yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

    st.download_button("⬇️ Download results as CSV", df.to_csv(index=False).encode("utf-8"),
                       "resume_ranking.csv", "text/csv")

    st.subheader("Candidate details")
    pick = st.selectbox("Select a candidate", [f"#{r.rank} - {r.info.name} ({r.filename})" for r in results])
    r = results[int(pick.split("-")[0].strip("# "))-1]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f"**Name:** {r.info.name}")
        st.markdown(f"**Email:** {r.info.email or '—'}")
        st.markdown(f"**Phone:** {r.info.phone or '—'}")
        st.markdown(f"**Experience:** {r.info.years_experience:g} years")
        st.markdown("**Education:**")
        for e in r.info.education or ["—"]:
            st.markdown(f"- {e}")
    with c2:
        st.info(r.explanation)
        st.markdown("**Matched skills**", help="Required by the job and found in the resume")
        st.markdown(chips(r.matched_skills, "#b7e4c7"), unsafe_allow_html=True)
        st.markdown("**Missing skills**")
        st.markdown(chips(r.missing_skills, "#ffccd5"), unsafe_allow_html=True)
        st.markdown("**All skills found**")
        st.markdown(chips(r.info.skills, "#dde5ff"), unsafe_allow_html=True)

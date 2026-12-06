"""
HireIQ — Recruiter-First Resume Screening & Explainable NLP Platform.
Modular entrypoint wiring setup panel, 5-view navigation, caching, and Anonymous Mode.
"""

import os
import streamlit as st

from src.matching.ats_scorer import ATSScorer, DEFAULT_WEIGHTS
from src.matching.feature_engine import FeatureEngine
from src.matching.ranker import CandidateRanker
from src.parser import parse_document_detailed
from ui.data_loader import (
    load_core_engines,
    load_default_corpus_cache,
    load_latest_evaluation_results,
    process_uploaded_csv_cached,
    process_uploaded_files_cached,
    process_uploaded_zip_cached,
)
from ui.theme import inject_theme_css, render_top_bar
from ui.views_candidate import render_candidate_view
from ui.views_shortlist import render_compare_view, render_shortlist_view
from ui.views_technical import render_evaluation_view, render_under_the_hood_view

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="HireIQ — Candidate Screening & Evaluation",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme_css()

if "active_view" not in st.session_state:
    st.session_state["active_view"] = "Shortlist"
if "pending_view" in st.session_state:
    st.session_state["active_view"] = st.session_state.pop("pending_view")
if "selected_candidate_id" not in st.session_state:
    st.session_state["selected_candidate_id"] = None

skill_extractor, word2vec_model, custom_tfidf, resumes_df, learned_cfg = load_core_engines(BASE_DIR)
feature_engine = FeatureEngine(skill_extractor, custom_tfidf, word2vec_model)
eval_data = load_latest_evaluation_results(BASE_DIR)

# ---------------------------------------------------------
# Collapsible 3-Step Left Setup Panel: 1 Role -> 2 Candidates -> 3 Priorities
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### Setup")
    anonymous_mode = st.toggle(
        "Anonymous mode",
        value=False,
        help="Hides candidate names, emails, locations, and universities to reduce proxy bias.",
    )
    if not anonymous_mode:
        st.caption("Proxy note: resumes may contain university or location terms. Toggle Anonymous mode for blind review.")

    # Step 1: Role & Must-Have Skills
    with st.expander("1. Role & Required Skills", expanded=True):
        jd_options = {
            "Full Stack Developer": os.path.join(BASE_DIR, "data", "job_descriptions", "jd_fullstack_developer.txt"),
            "Machine Learning Engineer": os.path.join(BASE_DIR, "data", "job_descriptions", "jd_machine_learning_engineer.txt"),
            "DevOps Cloud Engineer": os.path.join(BASE_DIR, "data", "job_descriptions", "jd_devops_cloud_engineer.txt"),
        }
        jd_choice = st.selectbox("Target Role", list(jd_options.keys()) + ["Custom Job Description"])

        if jd_choice == "Custom Job Description":
            uploaded_jd = st.file_uploader("Upload JD (PDF / DOCX / TXT)", type=["pdf", "docx", "txt"])
            if uploaded_jd is not None:
                parsed_jd = parse_document_detailed(uploaded_jd.getvalue(), filename=uploaded_jd.name)
                if parsed_jd["ok"]:
                    active_jd_text = parsed_jd["text"]
                    active_jd_title = uploaded_jd.name
                else:
                    st.error(parsed_jd.get("warning") or parsed_jd.get("error"))
                    active_jd_text = ""
                    active_jd_title = uploaded_jd.name
            else:
                active_jd_text = st.text_area("Or paste JD text", height=120)
                active_jd_title = "Custom Role"
        else:
            with open(jd_options[jd_choice], "r", encoding="utf-8") as f:
                active_jd_text = f.read()
            active_jd_title = jd_choice

        jd_extracted_skills = skill_extractor.extract_skills(active_jd_text)["skills"] if active_jd_text.strip() else []
        must_have_skills = st.multiselect(
            "Must-have skills (caps tier if missing)",
            options=jd_extracted_skills,
            default=[],
            help="Candidates missing any selected must-have skill are capped at Under Review.",
        )

    # Step 2: Candidates
    with st.expander("2. Candidates", expanded=False):
        pool_choice = st.radio(
            "Resume source",
            [
                "Sample Corpus (450 Resumes)",
                "Bulk ZIP (.zip)",
                "Spreadsheet (.csv)",
                "Upload Files (PDF/DOCX/TXT)",
            ],
        )

        active_candidates = []
        parse_failures = []

        if pool_choice == "Sample Corpus (450 Resumes)":
            with st.spinner("Loading cached candidate pool..."):
                active_candidates = load_default_corpus_cache(BASE_DIR)

        elif pool_choice == "Bulk ZIP (.zip)":
            up_zip = st.file_uploader("Upload ZIP archive", type=["zip"])
            if up_zip is not None:
                with st.spinner("Reading ZIP resumes (cached by file hash)..."):
                    active_candidates, parse_failures = process_uploaded_zip_cached(
                        BASE_DIR, up_zip.name, up_zip.getvalue()
                    )

        elif pool_choice == "Spreadsheet (.csv)":
            up_csv = st.file_uploader("Upload CSV", type=["csv"])
            if up_csv is not None:
                with st.spinner("Processing CSV records..."):
                    active_candidates, parse_failures = process_uploaded_csv_cached(BASE_DIR, up_csv.getvalue())

        elif pool_choice == "Upload Files (PDF/DOCX/TXT)":
            up_files = st.file_uploader(
                "Select resumes",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
            )
            if up_files:
                payload = [(f.name, f.getvalue()) for f in up_files]
                with st.spinner("Parsing uploaded files (cached by hash)..."):
                    active_candidates, parse_failures = process_uploaded_files_cached(BASE_DIR, payload)

        if parse_failures:
            st.warning(f"{len(parse_failures)} file(s) could not be parsed:")
            for fail in parse_failures[:5]:
                st.caption(f"- `{fail['filename']}`: {fail['error']}")

    # Step 3: Priorities & Cutoff
    with st.expander("3. Priorities & Cutoff", expanded=False):
        priority_preset = st.selectbox(
            "Priority preset",
            ["Calibrated (Learned)", "Balanced", "Skills-first", "Experience-first", "Recruiter override"],
        )

        learned_w = (learned_cfg or {}).get("weights", DEFAULT_WEIGHTS)
        presets = {
            "Calibrated (Learned)": learned_w,
            "Balanced": {
                "skill_match": 0.25, "semantic_similarity": 0.20, "tfidf_similarity": 0.15,
                "experience": 0.15, "education": 0.05, "role_match": 0.05,
                "projects": 0.05, "certifications": 0.05, "tools_keywords": 0.05,
            },
            "Skills-first": {
                "skill_match": 0.45, "tools_keywords": 0.15, "semantic_similarity": 0.15,
                "tfidf_similarity": 0.10, "experience": 0.05, "projects": 0.05,
                "certifications": 0.05, "education": 0.00, "role_match": 0.00,
            },
            "Experience-first": {
                "experience": 0.35, "skill_match": 0.25, "semantic_similarity": 0.15,
                "tfidf_similarity": 0.10, "projects": 0.05, "certifications": 0.05,
                "tools_keywords": 0.05, "education": 0.00, "role_match": 0.00,
            },
        }

        use_platt = priority_preset == "Calibrated (Learned)" and learned_cfg is not None
        if priority_preset != "Recruiter override":
            active_weights = dict(presets[priority_preset])
        else:
            active_weights = {}
            with st.container():
                active_weights["skill_match"] = st.slider("Skill match", 0.0, 1.0, 0.30, 0.05)
                active_weights["semantic_similarity"] = st.slider("Semantic fit", 0.0, 1.0, 0.20, 0.05)
                active_weights["tfidf_similarity"] = st.slider("Keyword match", 0.0, 1.0, 0.15, 0.05)
                active_weights["experience"] = st.slider("Experience", 0.0, 1.0, 0.15, 0.05)
                active_weights["tools_keywords"] = st.slider("Relevant tools", 0.0, 1.0, 0.05, 0.05)
                active_weights["projects"] = st.slider("Project evidence", 0.0, 1.0, 0.05, 0.05)
                active_weights["certifications"] = st.slider("Certifications", 0.0, 1.0, 0.05, 0.05)
                active_weights["education"] = st.slider("Education", 0.0, 1.0, 0.05, 0.05)
                active_weights["role_match"] = st.slider("Role alignment", 0.0, 1.0, 0.00, 0.05)

        raw_total = sum(active_weights.values())
        st.caption(f"Live weight total: **{raw_total:.2f}**" + (" (auto-normalized to 1.00)" if abs(raw_total - 1.0) > 1e-3 else ""))

        shortlist_mode = st.radio("Shortlist rule", ["Top-K Candidates", "Score Cutoff Threshold"], horizontal=True)
        if shortlist_mode == "Top-K Candidates":
            shortlist_top_k = st.slider("Top-K", 5, 100, 20, 5)
            shortlist_cutoff = 65.0
        else:
            shortlist_cutoff = st.slider("Minimum Score (%)", 20.0, 95.0, 65.0, 5.0)
            shortlist_top_k = 20

# ---------------------------------------------------------
# Compact Top Bar & Navigation
# ---------------------------------------------------------
render_top_bar(
    active_jd_title,
    len(active_candidates),
    anonymous_mode,
    hero_text="Screen and rank resumes against your job description with clear skill and score breakdowns.",
)

VIEWS = ["Shortlist", "Candidate", "Compare", "Under the hood", "Evaluation"]
selected_view = st.segmented_control(
    "View",
    VIEWS,
    key="active_view",
    label_visibility="collapsed",
)
if selected_view is None:
    selected_view = "Shortlist"

# ---------------------------------------------------------
# Matching & Routing
# ---------------------------------------------------------
if selected_view == "Evaluation":
    render_evaluation_view(eval_data)
elif not active_jd_text.strip():
    st.info("Select a role or paste/upload a Job Description in Step 1 to begin screening.")
elif not active_candidates:
    st.info("Select a candidate source or upload resumes in Step 2 to evaluate candidates.")
else:
    jd_ctx = feature_engine.prepare_jd_context(active_jd_text, must_have_skills=must_have_skills)
    if use_platt:
        ats_scorer = ATSScorer(
            weights=active_weights,
            platt_a=learned_cfg.get("platt_a"),
            platt_b=learned_cfg.get("platt_b"),
            skill_importance=skill_extractor.skill_importance,
        )
    else:
        ats_scorer = ATSScorer(
            weights=active_weights,
            skill_importance=skill_extractor.skill_importance,
        )

    with st.spinner("Scoring and ranking candidates..."):
        ranker = CandidateRanker(ats_scorer, normalization="minmax")
        evaluations = [
            {
                "candidate_id": c["candidate_id"],
                "candidate_name": c["candidate_id"],
                "category": c["category"],
                "features": feature_engine.match_candidate_fast(c, jd_ctx),
                "cv_text": c["resume_text"],
            }
            for c in active_candidates
        ]
        ranked_results = ranker.rank_candidates(evaluations)
        rule_key = "Top-K" if shortlist_mode == "Top-K Candidates" else "Score Cutoff"
        shortlisted = CandidateRanker.filter_shortlist(
            ranked_results,
            rule_type=rule_key,
            top_k=shortlist_top_k,
            min_score=shortlist_cutoff,
        )

    if selected_view == "Shortlist":
        render_shortlist_view(
            ranked_results=ranked_results,
            shortlisted_candidates=shortlisted,
            active_jd_title=active_jd_title,
            jd_ctx=jd_ctx,
            shortlist_mode=shortlist_mode,
            shortlist_top_k=shortlist_top_k,
            shortlist_cutoff=shortlist_cutoff,
            anonymous_mode=anonymous_mode,
        )
    elif selected_view == "Candidate":
        render_candidate_view(
            ranked_results=ranked_results,
            active_jd_title=active_jd_title,
            anonymous_mode=anonymous_mode,
        )
    elif selected_view == "Compare":
        render_compare_view(
            ranked_results=ranked_results,
            jd_ctx=jd_ctx,
            anonymous_mode=anonymous_mode,
        )
    elif selected_view == "Under the hood":
        render_under_the_hood_view(
            ranked_results=ranked_results,
            active_jd_text=active_jd_text,
            active_jd_title=active_jd_title,
            skill_extractor=skill_extractor,
            custom_tfidf=custom_tfidf,
            word2vec_model=word2vec_model,
            feature_engine=feature_engine,
            ats_scorer=ats_scorer,
            anonymous_mode=anonymous_mode,
        )

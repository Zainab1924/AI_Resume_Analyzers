# AI Resume Analyzer - Deploy-ready Edition
# Includes: pdfplumber extractor (preferred), spaCy optional loading (fallback), SQLite DB, Streamlit UI (pink-purple theme)
import re, io, datetime, os, subprocess, sys
import pandas as pd
import streamlit as st

# PDF extractor - use pdfplumber for cloud stability
try:
    import pdfplumber
except Exception as e:
    pdfplumber = None
    st.warning("pdfplumber not installed. PDF upload may not work until dependencies are installed.")

# DB
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# NLP & ML
try:
    import spacy
except Exception:
    spacy = None
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG -----------------
st.set_page_config(page_title="AI Resume Analyzer 💼", page_icon="🧠", layout="wide")

# ---------------- STYLE (Pink-Purple Elegant) -----------------
st.markdown(\"\"\"
<style>
/* Elegant Polygon Gradient Theme */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #fbc2eb 0%, #a6c1ee 100%);
    background-attachment: fixed;
    color: #333;
    font-family: 'Poppins', sans-serif;
}
.main-title { text-align: center; font-size: 48px; font-weight: 800; color: #4a148c; margin-bottom: 10px; text-shadow: 0px 1px 3px rgba(0,0,0,0.15); }
.subtitle { text-align: center; font-size: 22px; color: #555; margin-bottom: 24px; }
/* Card (Glass look) */
.card { background: rgba(255, 255, 255, 0.92); border-radius: 22px; padding: 20px 28px; box-shadow: 0 6px 20px rgba(0,0,0,0.12); backdrop-filter: blur(6px); border: 1px solid rgba(255,255,255,0.4); margin-bottom: 16px; }
/* Job card */
.job-card { background: rgba(255,255,255,0.95); border-left: 6px solid #ab47bc; border-radius: 12px; padding: 12px 16px; margin: 8px 0; box-shadow: 0 3px 10px rgba(0,0,0,0.08); }
.job-title { color: #512da8; font-weight: 700; font-size: 18px; }
.job-company { color: #e91e63; font-weight: 500; }
/* Inputs */
.stTextInput > div > input, .stTextArea > div > textarea { background-color: rgba(255,255,255,0.95) !important; border: 1px solid #ccc !important; border-radius: 10px !important; color: #333 !important; font-size: 16px !important; padding: 10px 14px !important; }
label { color: #6a1b9a !important; font-weight: 600 !important; }
/* Buttons */
.stButton>button { border: none; border-radius: 10px; padding: 10px 22px; font-size: 16px; font-weight: 600; cursor: pointer; transition: 0.35s; box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
.stButton>button:first-child { background-color: #ff6b9f !important; color: white !important; }
.stButton>button:first-child:hover { background-color: #ff85b3 !important; transform: translateY(-3px); box-shadow: 0 8px 24px rgba(255,133,179,0.4); }
/* Add Job animated button (form) */
div.stForm button { background: linear-gradient(90deg, #6a11cb, #2575fc); color: white !important; border-radius: 12px !important; padding: 10px 22px !important; box-shadow: 0 0 10px rgba(37,117,252,0.4); transition: all 0.4s ease-in-out; }
div.stForm button:hover { background: linear-gradient(270deg, #2575fc, #6a11cb); transform: scale(1.06); box-shadow: 0 0 20px rgba(106,17,203,0.7); }
/* Labels bigger */
[data-testid="stFileUploader"] label div, [data-testid="stTextArea"] label div, [data-testid="stTextInput"] label div { font-size: 20px !important; font-weight: 600 !important; color: #1e1e1e !important; }
[data-testid="stSidebar"] { background: rgba(255,255,255,0.9); }
.footer { text-align: center; color: #4a148c; font-size: 14px; margin-top: 24px; }
</style>
\"\"\", unsafe_allow_html=True)

# ---------------- DATABASE SETUP -----------------
Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    user_id = Column(Integer, primary_key=True)
    name = Column(String)
    email = Column(String)
    password_hash = Column(String)

class Job(Base):
    __tablename__ = 'jobs'
    job_id = Column(Integer, primary_key=True)
    title = Column(String)
    company = Column(String)
    skills_required = Column(Text)
    description = Column(Text)

class AnalysisResult(Base):
    __tablename__ = 'analysis_results'
    result_id = Column(Integer, primary_key=True)
    user_name = Column(String)
    user_email = Column(String)
    job_id = Column(Integer)
    match_score = Column(Float)
    missing_skills = Column(Text)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

DB_PATH = os.path.join(os.getcwd(), "database.db")
ENGINE = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
Base.metadata.create_all(ENGINE)
Session = sessionmaker(bind=ENGINE)
session = Session()

# ---------------- NLP SETUP -----------------
nlp = None
if spacy is not None:
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        try:
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
            nlp = spacy.load("en_core_web_sm")
        except Exception:
            nlp = None

SKILL_KEYWORDS = [
    "python","sql","excel","tableau","powerbi","django","tensorflow",
    "pytorch","machine learning","deep learning","rest api","docker","mysql","pandas","numpy","nlp","keras","scikit-learn"
]
SKILL_PATTERN = re.compile(r'\\b(' + r'|'.join([re.escape(s) for s in SKILL_KEYWORDS]) + r')\\b', flags=re.I)

# ---------------- UTIL FUNCTIONS -----------------
def extract_text_from_pdf(file):
    text = ""
    if 'pdfplumber' in globals() and pdfplumber is not None:
        try:
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\\n"
        except Exception:
            try:
                file.seek(0)
                import tempfile
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                tmp.write(file.read())
                tmp.flush()
                tmp.close()
                with pdfplumber.open(tmp.name) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\\n"
                os.unlink(tmp.name)
            except Exception:
                pass
    return text

def extract_skills(text):
    if nlp is not None:
        doc = nlp(text.lower())
        found = []
        for token in doc:
            w = token.text.lower()
            if w in SKILL_KEYWORDS and w not in found:
                found.append(w)
        return found
    else:
        found = SKILL_PATTERN.findall(text)
        seen = []
        for f in found:
            s = f.lower()
            if s not in seen:
                seen.append(s)
        return seen

def match_resume_to_jobs(skills, jobs):
    resume_text = " ".join(skills) if skills else ""
    job_texts = [j.skills_required for j in jobs]
    if not job_texts:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf = vectorizer.fit_transform([resume_text] + job_texts)
        sim = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
        return sim
    except Exception:
        return [0.0]*len(job_texts)

# ---------------- SAMPLE JOBS -----------------
def ensure_sample_jobs():
    if session.query(Job).count() == 0:
        sample_jobs = [
            Job(title="Data Analyst", company="Google", skills_required="Python, SQL, Tableau, PowerBI, Excel", description="Analyze data and create reports."),
            Job(title="Machine Learning Engineer", company="Microsoft", skills_required="Python, Machine Learning, TensorFlow, PyTorch, Deep Learning", description="Build and deploy ML models."),
            Job(title="Backend Developer", company="Amazon", skills_required="Python, Django, REST API, MySQL, Docker", description="Develop scalable backend systems.")
        ]
        session.add_all(sample_jobs)
        session.commit()
ensure_sample_jobs()

# ---------------- STREAMLIT UI -----------------
st.markdown("<h1 class='main-title'>AI Resume Analyzer 💼</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Analyze your resume and find your dream job match using NLP & AI 🚀</p>", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1.2])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📤 Upload or Paste Resume")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    text_resume = st.text_area("Or paste your resume text", height=150)
    name = st.text_input("Your Name")
    email = st.text_input("Email Address")
    analyze_btn = st.button("🔍 Analyze Resume")
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("💼 Available Job Listings")
    jobs = session.query(Job).all()
    for j in jobs:
        st.markdown(f"<div class='job-card'><div class='job-title'>{j.title}</div><div class='job-company'>@ {j.company}</div><div><b>Skills:</b> {j.skills_required}</div></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- ANALYSIS -----------------
if analyze_btn:
    text = ""
    if uploaded_file is not None:
        text += extract_text_from_pdf(uploaded_file)
    if text_resume:
        text += text_resume + "\\n"
    if not text.strip():
        st.warning("Please upload or paste your resume content.")
    else:
        skills = extract_skills(text)
        similarities = match_resume_to_jobs(skills, jobs)
        if len(similarities)==0:
            st.info("No jobs available to match against yet.")
        else:
            best_idx = int(pd.Series(similarities).idxmax())
            best_job = jobs[best_idx]
            match_score = round(float(similarities[best_idx]) * 100, 2)
            job_skills = [s.strip().lower() for s in best_job.skills_required.split(",")]
            missing = [s for s in job_skills if s not in skills]
            missing_str = ", ".join(missing) if missing else "None"
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.success(f"🎯 Best Match: {best_job.title} @ {best_job.company}")
            st.write(f"✅ Match Score: {match_score}%")
            st.write(f"🔍 Missing Skills: {missing_str}")
            st.markdown("</div>", unsafe_allow_html=True)
            try:
                rec = AnalysisResult(user_name=name if name else "Anonymous", user_email=email if email else "", job_id=best_job.job_id, match_score=match_score, missing_skills=missing_str)
                session.add(rec); session.commit()
                st.info("Result saved to database.")
            except Exception:
                pass

# ---------------- Add Job -----------------
st.markdown("---")
st.markdown("<h3 style='text-align:center; color:#4a148c;'>➕ Add a New Job Listing</h3>", unsafe_allow_html=True)
with st.form("add_job_form"):
    new_title = st.text_input("Job Title")
    new_company = st.text_input("Company Name")
    new_skills = st.text_area("Required Skills (comma separated)")
    new_desc = st.text_area("Job Description")
    submit_btn = st.form_submit_button("💾 Add Job")
    if submit_btn:
        if new_title and new_company and new_skills and new_desc:
            new_job = Job(title=new_title, company=new_company, skills_required=new_skills, description=new_desc)
            session.add(new_job); session.commit()
            st.success(f"✅ Job '{new_title}' added successfully!")
        else:
            st.error("Please fill all fields.")

# ---------------- Sidebar -----------------
st.sidebar.markdown("<h2 style='color:#f06292;'>📜 Recent Analyses</h2>", unsafe_allow_html=True)
recents = session.query(AnalysisResult).order_by(AnalysisResult.created_at.desc()).limit(8).all()
if recents:
    df_recent = pd.DataFrame([{"Name": r.user_name, "Email": r.user_email, "Job ID": r.job_id, "Match (%)": f"{r.match_score:.2f}", "Date": r.created_at.strftime("%Y-%m-%d")} for r in recents])
    st.sidebar.dataframe(df_recent, use_container_width=True, hide_index=True)
else:
    st.sidebar.info("No recent analyses yet.")

st.markdown("<p class='footer'>Made with ❤️ by Zainab | AI Resume Analyzer</p>", unsafe_allow_html=True)

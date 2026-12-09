import os
import streamlit as st
from PyPDF2 import PdfReader
from google import genai
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def analyze_resume(resume_text, jd_text):
    prompt = f"""
    Act as an expert Technical Recruiter and ATS (Applicant Tracking System).
    Compare the following Resume against the Job Description.

    Provide a structured response with:
    1. **Match Percentage**: Give a clear score out of 100%.
    2. **Matching Skills**: Bullet points of key skills/tools found in both.
    3. **Missing Keywords**: Critical skills or qualifications from the JD missing in the resume.
    4. **Profile Summary**: 2-3 lines on how well the candidate fits this role.
    5. **Actionable Tips**: 3 specific edits to improve the resume for this exact JD.

    ---
    JOB DESCRIPTION:
    {jd_text}

    ---
    RESUME TEXT:
    {resume_text}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

# --- Streamlit UI ---
st.set_page_config(page_title="AI Resume & JD Matcher", page_icon="📄", layout="wide")
st.title("📄 AI Resume Analyzer & JD Matcher")
st.write("Upload your resume and paste a job description to get an instant ATS match report.")

col1, col2 = st.columns(2)

with col1:
    jd_input = st.text_area("1. Paste Job Description (JD)", height=300, placeholder="Paste the full job requirements here...")

with col2:
    uploaded_resume = st.file_uploader("2. Upload Resume (PDF only)", type=["pdf"])
    if uploaded_resume:
        st.success(f"Uploaded: {uploaded_resume.name}")

if st.button("Analyze Match", type="primary"):
    if not jd_input.strip() or not uploaded_resume:
        st.warning("Please provide both a Job Description and a PDF Resume.")
    else:
        with st.spinner("Analyzing resume against job description..."):
            resume_text = extract_pdf_text(uploaded_resume)
            if not resume_text.strip():
                st.error("Could not extract text from this PDF. Ensure it is not a scanned image.")
            else:
                result = analyze_resume(resume_text, jd_input)
                st.markdown("---")
                st.subheader("📊 Analysis Report")
                st.markdown(result)
import streamlit as st
import PyPDF2

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page Config
st.set_page_config(page_title="AI Resume Screening System", layout="centered")

# Title
st.title("AI Resume Screening System")

st.write("Upload your resume and compare it with the job description.")

# Upload Resume
uploaded_file = st.file_uploader("Upload Resume PDF", type="pdf")

# Job Description
job_description = st.text_area("Enter Job Description")

# Function to extract PDF text
def extract_text(pdf_file):

    pdf_reader = PyPDF2.PdfReader(pdf_file)

    text = ""

    for page in pdf_reader.pages:
        text += page.extract_text()

    return text

# Main Logic
if uploaded_file and job_description:

    # Extract Resume Text
    resume_text = extract_text(uploaded_file)

    # ATS Score
    text = [resume_text, job_description]

    cv = CountVectorizer()

    matrix = cv.fit_transform(text)

    similarity_score = cosine_similarity(matrix)[0][1]

    score = round(similarity_score * 100, 2)

    # ATS Score Display
    st.subheader("ATS Resume Match Score")

    st.progress(int(score))

    st.success(f"Your Resume Matches {score}% with Job Description")

    # Skills List
    skills = [
        "Python",
        "SQL",
        "Machine Learning",
        "NLP",
        "Streamlit",
        "GitHub",
        "Pandas",
        "NumPy",
        "Data Analysis"
    ]

    # Extracted Skills
    found_skills = []

    for skill in skills:

        if skill.lower() in resume_text.lower():

            found_skills.append(skill)

    # Missing Skills
    missing_skills = []

    for skill in skills:

        if skill.lower() not in resume_text.lower():

            missing_skills.append(skill)

    # Display Extracted Skills
    st.subheader("Extracted Skills")

    for skill in found_skills:
        st.success(skill)

    # Display Missing Skills
    st.subheader("Missing Skills Recommendation")

    for skill in missing_skills:
        st.warning(skill)
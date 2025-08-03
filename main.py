import streamlit as st
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
from docx import Document
import tempfile

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(uploaded_file):
    doc = Document(uploaded_file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

def extract_keywords(text):
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    stopwords = set([
        'the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'was', 'were',
        'will', 'you', 'your', 'our', 'but', 'can', 'have', 'has', 'they', 'them',
        'about', 'what', 'which', 'not', 'who', 'how', 'why', 'all', 'any', 'would',
        'should', 'could', 'their', 'there', 'then', 'than', 'also', 'get', 'got',
        'use', 'used', 'using', 'make', 'made', 'into', 'via', 'etc', 'on', 'in', 'at'
    ])
    keywords = [word for word in tokens if word not in stopwords and len(word) > 2]
    return list(set(keywords))

def match_score(resume_text, job_text):
    vectorizer = CountVectorizer().fit_transform([resume_text, job_text])
    vectors = vectorizer.toarray()
    score = cosine_similarity([vectors[0]], [vectors[1]])[0][0]
    percentage = round(score * 100, 2)
    return percentage

st.title("AI Resume vs Job Description Matcher")

resume_file = st.file_uploader("Upload your Resume (PDF or DOCX)", type=["pdf", "docx"])
job_description = st.text_area("Paste the Job Description")

if st.button("Analyze Match"):
    if resume_file and job_description:
        if resume_file.name.endswith(".pdf"):
            resume_text = extract_text_from_pdf(resume_file)
        elif resume_file.name.endswith(".docx"):
            resume_text = extract_text_from_docx(resume_file)
        else:
            st.error("Unsupported file format.")
            st.stop()

        resume_keywords = extract_keywords(resume_text)
        job_keywords = extract_keywords(job_description)

        score = match_score(" ".join(resume_keywords), " ".join(job_keywords))

        st.success(f"Your resume matches {score}% of the job description keywords.")

        missing_keywords = set(job_keywords) - set(resume_keywords)
        if missing_keywords:
            st.info("You might consider adding these keywords:")
            st.write(", ".join(missing_keywords))
        else:
            st.info("Great! Your resume covers all major keywords.")
    else:
        st.error("Please upload your resume and paste the job description.")

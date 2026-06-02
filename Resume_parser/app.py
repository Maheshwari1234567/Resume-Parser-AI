# ---------------- IMPORT LIBRARIES ----------------

import streamlit as st
import pandas as pd
import nltk
import string
import PyPDF2
import matplotlib.pyplot as plt

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- DOWNLOAD NLTK DATA ----------------

nltk.download('stopwords')

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Resume Parser AI",
    page_icon="📄",
    layout="centered"
)

# ---------------- TITLE ----------------

st.title("📄 Resume Parser AI")

st.write(
    "Upload Resume and Get Professional AI Analysis"
)

# ---------------- JOB DESCRIPTION ----------------

job_description = """
Python SQL Machine Learning Data Analysis
Deep Learning Pandas NumPy Scikit-learn
Communication Problem Solving
"""

st.subheader("💼 Preferred Skills")

st.info(job_description)

# ---------------- FILE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["txt", "pdf"]
)

# ---------------- PREPROCESS FUNCTION ----------------

def preprocess_text(text):

    # Lowercase
    text = text.lower()

    # Replace hyphen
    text = text.replace("-", " ")

    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # Tokenization
    words = text.split()

    # Remove stopwords
    stop_words = set(stopwords.words('english'))

    filtered_words = []

    for word in words:

        if word not in stop_words:

            filtered_words.append(word)

    cleaned_text = " ".join(filtered_words)

    return cleaned_text

# ---------------- ANALYZE BUTTON ----------------

if st.button("Analyze Resume"):

    # ---------------- CHECK FILE ----------------

    if uploaded_file is None:

        st.warning("Please Upload Resume File")

    else:

        try:

            resume_text = ""

            # ---------------- PDF FILE ----------------

            if uploaded_file.type == "application/pdf":

                pdf_reader = PyPDF2.PdfReader(uploaded_file)

                for page in pdf_reader.pages:

                    text = page.extract_text()

                    if text:

                        resume_text += text

            # ---------------- TXT FILE ----------------

            else:

                resume_text = uploaded_file.read().decode(
                    "latin-1"
                )

            # ---------------- EMPTY FILE ----------------

            if resume_text.strip() == "":

                st.warning("Resume File is Empty")

            else:

                # ---------------- SHOW CONTENT ----------------

                st.subheader("📄 Resume Preview")

                st.write(resume_text[:1200])

                # ---------------- CLEAN TEXT ----------------

                cleaned_resume = preprocess_text(
                    resume_text
                )

                cleaned_job = preprocess_text(
                    job_description
                )

                # ---------------- TF-IDF ----------------

                vectorizer = TfidfVectorizer()

                vectors = vectorizer.fit_transform(
                    [cleaned_resume, cleaned_job]
                )

                # ---------------- COSINE SIMILARITY ----------------

                similarity = cosine_similarity(
                    vectors[0],
                    vectors[1]
                )[0][0]

                # ---------------- SCORE ----------------

                percentage = round(
                    similarity * 100,
                    2
                )

                score = round(
                    similarity * 10,
                    2
                )

                # ---------------- SKILLS ----------------

                skills = [
                    "python",
                    "sql",
                    "machine learning",
                    "data analysis",
                    "deep learning",
                    "pandas",
                    "numpy",
                    "communication",
                    "problem solving"
                ]

                # ---------------- BETTER SKILL MATCHING ----------------

                found_skills = []

                resume_words = cleaned_resume.split()

                for skill in skills:

                    skill_words = skill.split()

                    matched = True

                    for word in skill_words:

                        if word not in resume_words:

                            matched = False

                    if matched:

                        found_skills.append(skill)

                # ---------------- MISSING SKILLS ----------------

                missing_skills = list(
                    set(skills) - set(found_skills)
                )

                # ---------------- REPORT ----------------

                st.subheader(
                    "📊 Resume Analysis Report"
                )

                st.write(
                    "Resume Match Percentage:",
                    percentage,
                    "%"
                )

                st.write(
                    "Resume Score:",
                    score,
                    "/10"
                )

                # ---------------- DETECTED SKILLS ----------------

                st.subheader("✅ Strong Skills")

                if found_skills:

                    for skill in found_skills:

                        st.success(
                            skill.title()
                        )

                else:

                    st.info(
                        "No major matching skills detected."
                    )

                # ---------------- SUGGESTED SKILLS ----------------

                st.subheader(
                    "🛠 Suggested Skills to Improve"
                )

                if missing_skills:

                    for skill in missing_skills:

                        st.info(
                            "Consider adding or improving: "
                            + skill.title()
                        )

                else:

                    st.success(
                        "Great! Your resume covers all major skills."
                    )

                # ---------------- RESUME STATUS ----------------

                st.subheader("📌 Resume Status")

                if percentage >= 80:

                    st.success(
                        "Excellent Resume Profile"
                    )

                elif percentage >= 60:

                    st.info(
                        "Good Resume with Strong Potential"
                    )

                else:

                    st.warning(
                        "Your resume has potential for improvement."
                    )

                # ---------------- FINAL RECOMMENDATION ----------------

                st.subheader(
                    "🎯 Final Recommendation"
                )

                if percentage >= 80:

                    st.success(
                        "Highly Suitable for This Role"
                    )

                elif percentage >= 60:

                    st.info(
                        "Suitable Candidate with Minor Improvements"
                    )

                else:

                    st.warning(
                        "Resume can be improved further for this role."
                    )

                # ---------------- SKILL ANALYSIS ----------------

                total_skills = len(skills)

                matched_skills = len(found_skills)

                missing_count = len(
                    missing_skills
                )

                skill_percentage = round(
                    (
                        matched_skills
                        / total_skills
                    ) * 100,
                    2
                )

                # ---------------- PROGRESS BAR ----------------

                st.subheader(
                    "📈 Resume Strength"
                )

                st.progress(
                    int(skill_percentage)
                )

                st.write(
                    "Skill Match Percentage:",
                    skill_percentage,
                    "%"
                )

                # ---------------- PIE CHART ----------------

                st.subheader(
                    "📊 Skills Distribution"
                )

                labels = [
                    "Matched Skills",
                    "Suggested Skills"
                ]

                sizes = [
                    matched_skills,
                    missing_count
                ]

                fig, ax = plt.subplots()

                ax.pie(
                    sizes,
                    labels=labels,
                    autopct='%1.1f%%'
                )

                ax.axis('equal')

                st.pyplot(fig)

                # ---------------- PERFORMANCE FEEDBACK ----------------

                st.subheader(
                    "💡 Resume Insights & Suggestions"
                )

                # Strong Resume
                if skill_percentage >= 90:

                    st.success(
                        """
Excellent Resume!

Your profile strongly aligns with the job requirements and demonstrates strong technical capability.

Suggestions:
✔ Keep projects updated
✔ Add certifications
✔ Include GitHub or portfolio links
✔ Highlight measurable achievements
                        """
                    )

                # Very Good Resume
                elif skill_percentage >= 75:

                    st.info(
                        """
Very Good Resume!

Your resume matches most required skills and shows strong potential.

Suggestions:
✔ Add more project details
✔ Improve technical summary
✔ Mention internships or experience
✔ Add measurable results
                        """
                    )

                # Average Resume
                elif skill_percentage >= 60:

                    st.warning(
                        """
Good Foundation with Improvement Opportunities.

Your resume includes some important skills but can be strengthened further.

Suggestions:
✔ Learn additional technologies
✔ Add more practical projects
✔ Improve formatting and structure
✔ Add certifications
                        """
                    )

                # Weak Resume
                elif skill_percentage >= 40:

                    st.warning(
                        """
Resume Needs Skill Enhancement.

Your profile can improve significantly by adding more relevant technical skills and projects.

Suggestions:
✔ Build mini projects
✔ Improve technical skills
✔ Add internship experience
✔ Improve resume presentation
                        """
                    )

                # Poor Resume
                else:

                    st.warning(
                        """
Resume Requires Major Improvement.

Your current profile does not closely match the job requirements, but improvement is possible with focused learning.

Suggestions:
✔ Learn core technologies
✔ Build hands-on projects
✔ Add technical skill section
✔ Improve resume formatting
✔ Create ATS-friendly resume
                        """
                    )

        # ---------------- ERROR HANDLING ----------------

        except Exception as e:

            st.warning(
                "Unable to analyze the uploaded resume."
            )

            st.write(e)
from flask import Flask, render_template, request
import os
import PyPDF2
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'resumes'

nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def clean_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

@app.route("/", methods=["GET", "POST"])
def index():
    results = []

    if request.method == "POST":
        job_desc = request.form["job_description"]
        job_desc_cleaned = clean_text(job_desc)

        resume_texts = []
        resume_names = []

        uploaded_files = request.files.getlist("resumes")

        for file in uploaded_files:
            path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(path)

            text = extract_text_from_pdf(path)
            resume_texts.append(clean_text(text))
            resume_names.append(file.filename)

        documents = [job_desc_cleaned] + resume_texts
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)

        scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

        results = sorted(zip(resume_names, scores), key=lambda x: x[1], reverse=True)

    return render_template("index.html", results=results)

if __name__ == "__main__":
    if not os.path.exists("resumes"):
        os.mkdir("resumes")
    app.run(debug=True)

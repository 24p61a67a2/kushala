"""
Study Mate - Streamlit app (single-file)
- Upload PDF, extract text with pdfplumber
- Do light retrieval with TF-IDF to pick top chunks
- Ask IBM Granite (Hugging Face Inference API) to answer using the retrieved context
- Optional: translate / localize answer using Google Gemini 2.5 Flash

Put API keys in .env and run: streamlit run app.py
"""

import os
import io
import json
import math
import requests
from dotenv import load_dotenv
import streamlit as st
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import sent_tokenize
from tqdm import tqdm
# Ensure NLTK punkt is available
nltk.download('punkt')

# Load environment
load_dotenv()
HUGGINGFACE_API_KEY = os.getenv('HUGGINGFACE_API_KEY') or os.getenv('HUGGINGFACE_API_KEY'.upper())
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', 2000))
CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', 200))

# Hugging Face Granite endpoint (inference API)
HF_API_URL_TEMPLATE = "https://api-inference.huggingface.co/models/ibm-granite/granite-3.2-2b-instruct"

# Google Generative API endpoint for Gemini 2.5 Flash (text generation / translation)
# This uses the "models:generateText" style endpoint. We append ?key=GOOGLE_API_KEY for simple key auth.
GOOGLE_GEN_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta2/models/gemini-2.5-flash:generateText"


def extract_text_from_pdf(file_bytes: bytes) -> str:
	text_pages = []
	with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
		for p in pdf.pages:
			page_text = p.extract_text()
			if page_text:
				text_pages.append(page_text)
	return "\n\n".join(text_pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
	sentences = sent_tokenize(text)
	chunks = []
	cur = []
	cur_len = 0
	for s in sentences:
		s_len = len(s)
		# ...existing chunking logic...

# --- Streamlit UI ---
st.title("Study Mate: PDF Q&A")
st.write("Upload a PDF, ask questions, and get answers powered by AI.")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
	pdf_bytes = uploaded_file.read()
	with st.spinner("Extracting text from PDF..."):
		text = extract_text_from_pdf(pdf_bytes)
	st.success("Text extracted!")
	st.text_area("Extracted Text", text, height=200)

	question = st.text_input("Ask a question about the PDF:")
	if question:
		st.info("Retrieving context and sending to IBM Granite...")
		# --- Chunk and retrieve top chunks ---
		chunks = chunk_text(text)
		# TF-IDF retrieval
		vectorizer = TfidfVectorizer().fit(chunks)
		question_vec = vectorizer.transform([question])
		chunk_vecs = vectorizer.transform(chunks)
		sims = cosine_similarity(question_vec, chunk_vecs)[0]
		top_indices = sims.argsort()[::-1][:3]
		context = "\n\n".join([chunks[i] for i in top_indices])

		# --- Call IBM Granite (Hugging Face Inference API) ---
		headers = {"Authorization": f"Bearer {HUGGINGFACE_API_KEY}", "Content-Type": "application/json"}
		payload = {
			"inputs": f"Context: {context}\n\nQuestion: {question}",
			"parameters": {"max_new_tokens": 256}
		}
		response = requests.post(HF_API_URL_TEMPLATE, headers=headers, data=json.dumps(payload))
		if response.status_code == 200:
			answer = response.json().get("generated_text", "No answer returned.")
			st.markdown(f"**Answer:** {answer}")
		else:
			st.error(f"Error from Granite API: {response.text}")
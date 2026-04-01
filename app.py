from flask import Flask, request, jsonify
from flask_cors import CORS
import PyPDF2
import os
import json
import re
import requests

app = Flask(__name__)
CORS(app)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "your_key")

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

def analyze_contract(text):
    prompt = f"""
You are a legal expert assistant. Analyze the following contract/document and return a JSON response with this exact structure:

{{
  "document_type": "Type of document",
  "summary": "2-3 sentence plain English summary",
  "key_points": [
    {{"title": "Point title", "detail": "Plain English explanation"}}
  ],
  "risky_clauses": [
    {{"clause": "The clause", "risk": "Why risky", "severity": "high/medium/low"}}
  ],
  "negotiate_these": [
    {{"item": "What to negotiate", "suggestion": "How to negotiate"}}
  ],
  "overall_risk": "low/medium/high",
  "overall_risk_reason": "One sentence why"
}}

Return ONLY valid JSON. No markdown. No explanation. Just JSON.

Document:
{text[:8000]}
"""
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        }
    )
    raw = response.json()["choices"][0]["message"]["content"].strip()
    raw = re.sub(r"^```json|^```|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        text = ""
        if "file" in request.files:
            file = request.files["file"]
            if file.filename.endswith(".pdf"):
                text = extract_text_from_pdf(file)
            else:
                text = file.read().decode("utf-8")
        elif request.json and "text" in request.json:
            text = request.json["text"]
        else:
            return jsonify({"error": "No file or text provided"}), 400

        if not text:
            return jsonify({"error": "Could not extract text"}), 400

        result = analyze_contract(text)
        return jsonify(result)
    except json.JSONDecodeError:
        return jsonify({"error": "AI response parsing failed. Try again."}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
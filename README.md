# Companio — Emotion-Aware Career Counselling Chatbot

**A Flask chatbot that reads the emotion in a student's message with a RoBERTa model, suggests careers from a TF-IDF and Random Forest classifier trained on a career-skills dataset, and attaches grade-level course links.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-000000?style=flat&logo=flask&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white) ![NLTK](https://img.shields.io/badge/NLTK-154F5B?style=flat)

## Overview

Students often have to pick subjects and careers without much guidance, and the way they feel about the choice (lost, excited, scared) affects what kind of advice helps. Companio is my first-generation attempt at a "student companion" that takes that into account: the user chats in a browser, the bot detects the emotion in each message, collects the student's grade level and interests, and then recommends careers and learning resources.

Status: a working single-file prototype. Everything lives in `advanced_companio_chatbot.py`. Two things to be straight about:

- The "LLM" in `LLMResponseGenerator` is not a language model. It builds replies from hand-written template sentences chosen by the detected emotion. The only neural model is the emotion classifier.
- Sessions are kept in a Python dict in memory, so they are lost when the server restarts.

A later, separate attempt at this idea with a React frontend is in `Companio_endToEnd`.

## Key Features

- **Emotion detection** — `EmotionRecognizer` loads `tae898/emoberta-base` through Hugging Face Transformers and returns softmax scores over seven emotions (neutral, joy, surprise, anger, sadness, disgust, fear). If the model fails to load it falls back to a generic sentiment-analysis pipeline.
- **Career recommendation model** — `CareerRecommendationML` trains a `TfidfVectorizer` (1000 features) and a `RandomForestClassifier` (100 trees) on the `Career` and `Skill` columns of `Career Dataset.xlsx`, and saves them as pickles in `models/`. A word-overlap similarity fallback is used if the model is not trained.
- **Profile extraction from chat** — `extract_user_info` pulls a grade level (elementary, middle, high, college) and interest areas (technology, healthcare, science, business, education, creative, engineering, data) from keyword lists.
- **Information gathering first** — for the first messages, the bot asks for whatever is missing (grade level, interests, goals) before it recommends anything.
- **Learning path with course links** — `PersonalizedLearningPath` returns grade-specific next steps and up to three courses per interest field, read from `course_links.json` (technology, healthcare and science, four grade levels each).
- **Emotion-aware replies and follow-ups** — reply openers and follow-up questions change with the detected emotion.
- **Three UI generations** — `templates/` holds `index.html`, `enhanced_index.html` and `advanced_index.html`; the server serves `advanced_index.html`.

## How It Works

1. The browser posts `{"message": ..., "session_id": ...}` to `/chat`.
2. `EnhancedCompanioBot.process_message` creates a session if needed and runs `EmotionRecognizer.predict_emotion` on the text.
3. `extract_user_info` updates the session profile. Emotions are appended to `emotional_patterns` with timestamps.
4. If grade level, interests or goals are still missing and fewer than 3 messages have been exchanged, the bot answers with `_generate_info_gathering_response` and returns no recommendations.
5. Otherwise it joins the interest labels with the message text, calls `CareerRecommendationML.predict_careers(top_k=5)`, builds a learning path and generates the reply text from templates.
6. The response includes the reply, the emotion and its confidence, all emotion scores, career recommendations with confidence, and the learning path.

On first start the career model is trained from the spreadsheet and saved to `models/`; later starts load the pickles. `POST /retrain_model` calls `train_model()` again, but because saved pickles are loaded first when they exist, it does not retrain unless the files in `models/` are deleted.

## Results / Highlights

`VALIDATION_PROOF.md` is a transcript of a run on 24 October 2025 that I kept in the repo. It reports 4,076 rows in the career dataset, PyTorch 2.4.1 and Transformers 4.46.3, and sample emotion scores such as 0.974 for joy on "I'm so excited about studying computer science!". Sample career confidences were low and spread out (for example 0.35, 0.30 and 0.16 for the top three on a programming interest). These are spot checks on four example sentences, not an evaluation: there is no held-out test set, no accuracy figure, and the classifier is trained and queried on the same data.

## Tech Stack

- **Language:** Python
- **Web:** Flask
- **NLP / ML:** PyTorch, Hugging Face Transformers (EmoBERTa), scikit-learn (TF-IDF, Random Forest, label encoding), NLTK, pandas, NumPy
- **Data:** an Excel career-skills dataset (`openpyxl`-style read through `pandas.read_excel`)
- **Frontend:** plain HTML, CSS and JavaScript templates calling `fetch('/chat')`

## Getting Started

### Prerequisites
- Python 3 with `pip` (a virtual environment is recommended)
- Internet access on first run to download the EmoBERTa weights and the NLTK `punkt` and `stopwords` data
- An Excel reader for pandas (`openpyxl`) installed in the environment

### Installation
```bash
git clone https://github.com/Danushika06/Companio.git
cd Companio
pip install -r requirements.txt
```
`requirements.txt` is a full `pip freeze` of an older environment (it includes Jupyter, black, flake8 and `torch==1.10.2`, `transformers==4.16.2`), and `VALIDATION_PROOF.md` shows the code running on newer PyTorch 2.4.1 and Transformers 4.46.3. If the pinned install fails, install the core packages directly: `flask transformers torch scikit-learn pandas openpyxl nltk numpy requests`.

### Running
```bash
python advanced_companio_chatbot.py
```
Options: `--host` (default `0.0.0.0`), `--port` (default `5000`), `--debug`. Open http://localhost:5000.

To smoke-test the components without the server: `python test_advanced_chatbot.py`.

## Usage

| Method | Route | Purpose |
| ------ | ----- | ------- |
| GET | `/` | Serves `templates/advanced_index.html` |
| POST | `/chat` | Body `{"message": str, "session_id": str (optional)}`; returns reply, emotion, career recommendations and learning path |
| GET | `/session/<session_id>/history` | Returns the stored session, or 404 |
| POST | `/retrain_model` | Calls `train_model()` on the career model |
| GET | `/health` | Reports status, model name and whether the career model is trained |

```bash
curl -X POST http://localhost:5000/chat -H "Content-Type: application/json" \
  -d '{"message": "I am in high school and I love programming but I feel lost"}'
```

## Project Structure

```
Companio/
├── advanced_companio_chatbot.py   # Flask app, emotion model, career model, learning paths, bot logic
├── test_advanced_chatbot.py       # prints emotion and career predictions for sample sentences
├── live_proof_demo.py             # script that checks files, dependencies and the running server
├── course_links.json              # course links by field and grade level
├── requirements.txt               # pip freeze of an older environment
├── models/                        # saved career_model.pkl, vectorizer.pkl, label_encoder.pkl
├── Student Career Dataset/        # Career Dataset.xlsx (Career, Skill columns)
├── templates/
│   ├── advanced_index.html        # UI served by the app
│   ├── enhanced_index.html        # earlier UI
│   ├── index.html                 # first UI
│   └── enhanced_advanced_index.html  # empty file
├── IMPLEMENTATION_REPORT.md       # my write-up of what was implemented
└── VALIDATION_PROOF.md            # transcript of a verification run
```

---

## Contact

<table>
  <tr><td><b>GitHub:</b> <a href="https://github.com/Danushika06">Danushika06</a></td><td><b>LinkedIn:</b> <a href="https://www.linkedin.com/in/danushika-n-323b4628b/">danushika-n</a></td></tr>
  <tr><td colspan="2" align="center"><b>Email:</b> <a href="mailto:danushikanagarajan@gmail.com">danushikanagarajan@gmail.com</a></td></tr>
</table>

Built by **Danushika N**

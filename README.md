# 🤖 CodeAlpha_FAQChatbot (v2 — Improved Accuracy)

**CodeAlpha Artificial Intelligence Internship — Task 2**

An FAQ chatbot that uses NLP preprocessing (NLTK) and TF-IDF + cosine
similarity to match a user's question to the closest FAQ and return its
answer, wrapped in a simple Streamlit chat UI.

---

## 🛠️ What changed from v1 (why this version is more accurate)

If you tried an earlier version of this project, you may have noticed it
sometimes gave the **wrong** answer — for example, asking "what are the
types of NLP" returned the "tokenization" answer instead of a proper one.
Two root causes were fixed:

1. **Dataset was too small and missing key questions.** v1 only had 15
   FAQs and did not include core questions like "What is NLP?" or "What
   are the types of NLP?", so the bot was forced to guess the closest
   (but wrong) FAQ. **Fix:** v2 has 30 FAQs covering NLP fundamentals in
   much greater depth, including exactly these core questions.
2. **The matcher was too eager and used single-word matching only.**
   With only single words considered, questions like "what is NLP" and
   "types of NLP" looked deceptively similar (they share the word "nlp"),
   so the bot could confidently give a wrong answer.
   **Fix (v2):**
   - The TF-IDF vectorizer now also considers **two-word phrases**
     (`ngram_range=(1, 2)`), so phrases like "type nlp" and "nlp basic"
     are treated as distinct signals, not just overlapping single words.
   - The confidence threshold was raised (`0.20 → 0.35`).
   - A new **"ambiguity gap" check** was added: if the best match and the
     second-best match are too close in score, the bot now says it isn't
     sure instead of confidently returning a possibly wrong answer.

This was tested against the exact failing cases from before, and all now
return the correct FAQ (or a clear "I don't know" for out-of-scope
questions like "what's the weather today").

---

## 📁 Folder Structure

```
CodeAlpha_FAQChatbot/
│
├── app.py                # Streamlit chat UI (main entry point)
├── chatbot.py             # Similarity-matching engine (TF-IDF + cosine similarity + ambiguity check)
├── nlp_utils.py            # Text cleaning: tokenize, remove stopwords, lemmatize (NLTK)
├── data/
│   └── faq_data.json        # The FAQ dataset (30 Q&A pairs on NLP fundamentals)
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## ✅ How This Meets the Internship Task Requirements

| Requirement (from the task sheet) | How it's met |
|---|---|
| Collect FAQs related to a topic | `data/faq_data.json` — 30 FAQs on NLP fundamentals |
| Preprocess the text using NLP libraries (tokenize, clean, etc.) | `nlp_utils.py` using NLTK: lowercase, punctuation removal, tokenization, stopword removal, lemmatization |
| Match user questions with the most similar FAQ using cosine similarity or intent matching | `chatbot.py`: TF-IDF vectors + cosine similarity, with an ambiguity/confidence check |
| Display the best matching answer as a chatbot response | `app.py`: Streamlit chat UI shows the matched answer + which FAQ it matched + similarity score |
| Optional: simple chat UI | Implemented with `st.chat_message` / `st.chat_input` |

---

## ✨ Features

- 30-question FAQ dataset covering NLP fundamentals in depth (tokenization,
  stemming vs lemmatization, TF-IDF, word embeddings, NER, sentiment
  analysis, chatbots, and more)
- Preprocesses both the FAQ dataset and user input using NLTK:
  lowercasing → punctuation removal → tokenization → stopword removal → lemmatization
- Matches the user's question using **TF-IDF (unigrams + bigrams)** and
  **cosine similarity**
- **Ambiguity detection**: won't confidently answer if the top two matches
  are too close in score
- Returns the best-matching answer, or a polite, honest fallback if
  nothing matches well
- Simple, chat-style Streamlit UI with a sidebar listing all example questions

---

## 🛠️ Installation (From Zero)

### 1. Install Python 3.9+
```bash
python --version
```

### 2. Get the project
Place this folder (`CodeAlpha_FAQChatbot`) wherever you like, e.g. your Desktop.

### 3. Open it in VS Code and create a virtual environment
Open a terminal inside this folder:
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```
> The first time you run the app, `nlp_utils.py` automatically downloads
> the required NLTK data (punkt, stopwords, wordnet). This needs an
> internet connection once; after that it's cached locally.

---

## ▶️ How to Run

**Option A — Web Chat UI (recommended):**
```bash
streamlit run app.py
```

**Option B — Command-line test (quick debugging):**
```bash
python chatbot.py
```
Then type questions directly in the terminal.

---

## 🔑 API Keys
This project does **not** require any API key — it uses local, open-source
NLP libraries (NLTK + scikit-learn) instead of a paid cloud NLP API.

---

## 🖥️ How It Works / Output Explanation

1. **Dataset (`data/faq_data.json`)** — 30 `{"question": ..., "answer": ...}`
   pairs about NLP fundamentals. Replace this file's contents to build a
   chatbot for any other topic (e.g. product support, college admissions).
2. **Preprocessing (`nlp_utils.py`)** — Cleans and normalizes both the
   stored FAQ questions and the live user query the same way (lowercase,
   remove punctuation, tokenize, remove stopwords, lemmatize), so they
   can be compared fairly. Question words like "what"/"how" are kept
   (not treated as stopwords) since they help distinguish similar
   questions.
3. **Matching (`chatbot.py`)** — Converts all FAQ questions into TF-IDF
   vectors (using both single words and two-word phrases) once at
   startup. When a user asks something, it's vectorized the same way,
   compared to every FAQ vector using cosine similarity, and the top
   match is only accepted if (a) its score clears a minimum confidence
   threshold, and (b) it's clearly ahead of the second-best match.
4. **UI (`app.py`)** — A chat-style interface shows the conversation
   history and displays which FAQ was matched plus the similarity score
   for transparency.

### Example conversation (now fixed)
```
You: what are the types of nlp
Bot (1.00 match -> 'What are the types of NLP?'):
NLP is generally divided into two types: Natural Language Understanding (NLU),
which focuses on comprehending the meaning of text or speech, and Natural
Language Generation (NLG), which focuses on producing human-like text or
speech as output.

You: what's the weather like today?
Bot (0.22 match -> no match):
I'm sorry, I don't have a confident answer for that. Try asking about
NLP basics, tokenization, chatbots, or this project's tech stack!
```

---

## 🧩 Customizing for Your Own Topic
1. Open `data/faq_data.json`
2. Replace the questions/answers with FAQs about your chosen topic
   (aim for at least 20-30 well-distinguished questions for good accuracy)
3. Restart the app — no other code changes needed!

---

## 📤 Submission Checklist (per CodeAlpha instructions)
- [ ] Push this folder to GitHub as `CodeAlpha_FAQChatbot`
- [ ] Record a short video demo and post the GitHub repo link on LinkedIn, tagging @CodeAlpha
- [ ] Submit the task using CodeAlpha's Submission Form

---

## 🧰 Tech Stack
- Python 3
- Streamlit (chat UI)
- NLTK (tokenization, stopwords, lemmatization)
- scikit-learn (TF-IDF vectorization + cosine similarity)

# 🤖 CodeAlpha_FAQChatbot

**CodeAlpha Artificial Intelligence Internship — Task 2**

An FAQ chatbot that uses NLP preprocessing (NLTK) and TF-IDF + cosine
similarity to match a user's question to the closest FAQ and return its
answer, wrapped in a simple Streamlit chat UI.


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

## 🧰 Tech Stack
- Python 3
- Streamlit (chat UI)
- NLTK (tokenization, stopwords, lemmatization)
- scikit-learn (TF-IDF vectorization + cosine similarity)

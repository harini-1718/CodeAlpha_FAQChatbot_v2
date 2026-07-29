"""
chatbot.py
----------
Core FAQ-matching logic (v2 - improved accuracy).

Improvements over v1:
 - Much larger, well-structured FAQ dataset (30 questions covering NLP
   fundamentals in depth, so common questions like "types of NLP" have
   a real matching FAQ instead of falling back to an unrelated one).
 - TF-IDF now uses both single words AND two-word phrases (ngram_range),
   so it can tell "what is NLP" apart from "types of NLP" instead of
   matching on generic overlapping words like "nlp".
 - A stricter confidence threshold, PLUS an "ambiguity gap" check: if
   the best match and second-best match are too close in score, the bot
   admits uncertainty instead of confidently returning a possibly wrong
   answer (this is what caused the wrong "tokenization" answers before).
"""

import json
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import clean_and_tokenize

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "faq_data.json")

# Minimum similarity score required to accept a match at all.
CONFIDENCE_THRESHOLD = 0.35

# If the best match's score is not at least this much higher than the
# second-best match's score, the question is considered ambiguous
# (too close to call) and the bot will ask for clarification instead
# of guessing.
MIN_AMBIGUITY_GAP = 0.05


class FAQChatbot:
    def __init__(self, data_path: str = DATA_PATH):
        self.faqs = self._load_faqs(data_path)
        self.questions = [item["question"] for item in self.faqs]
        self.answers = [item["answer"] for item in self.faqs]

        # Preprocess all FAQ questions once, up front
        self.cleaned_questions = [clean_and_tokenize(q) for q in self.questions]

        # Fit a TF-IDF vectorizer on the cleaned FAQ questions.
        # ngram_range=(1, 2) lets the vectorizer consider both single
        # words ("tokenization") and two-word phrases ("type nlp"),
        # which greatly improves distinguishing similar-sounding
        # questions like "what is NLP" vs "types of NLP".
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.question_vectors = self.vectorizer.fit_transform(self.cleaned_questions)

    @staticmethod
    def _load_faqs(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_response(self, user_query: str):
        """
        Returns (best_answer: str, matched_question: str | None, score: float)
        for the given user query.
        """
        cleaned_query = clean_and_tokenize(user_query)

        if not cleaned_query:
            return (
                "Could you please rephrase your question? I didn't catch that.",
                None,
                0.0,
            )

        query_vector = self.vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vector, self.question_vectors)[0]

        # Get the indices of the top 2 scores so we can check the
        # "ambiguity gap" between the best and second-best match.
        ranked_indices = similarities.argsort()[::-1]
        best_idx = ranked_indices[0]
        best_score = float(similarities[best_idx])

        second_score = float(similarities[ranked_indices[1]]) if len(ranked_indices) > 1 else 0.0
        gap = best_score - second_score

        # Case 1: best score too low overall -> no confident match
        if best_score < CONFIDENCE_THRESHOLD:
            return (
                "I'm sorry, I don't have a confident answer for that. "
                "Try asking about NLP basics, tokenization, chatbots, or this project's tech stack!",
                None,
                best_score,
            )

        # Case 2: best and second-best are too close -> ambiguous, don't guess
        if gap < MIN_AMBIGUITY_GAP and best_score < 0.6:
            return (
                "I found a couple of possible matches but I'm not fully confident which "
                "one you mean. Could you rephrase your question more specifically?",
                None,
                best_score,
            )

        return self.answers[best_idx], self.questions[best_idx], best_score

    def all_questions(self):
        """Returns the list of all FAQ questions (useful for UI suggestions)."""
        return self.questions


if __name__ == "__main__":
    # Quick command-line test: run `python chatbot.py`
    bot = FAQChatbot()
    print("FAQ Chatbot ready. Type 'quit' to exit.\n")
    while True:
        query = input("You: ")
        if query.lower() in ("quit", "exit"):
            break
        answer, matched_q, score = bot.get_response(query)
        print(f"Bot ({score:.2f} match -> '{matched_q}'):\n{answer}\n")

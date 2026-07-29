"""
app.py
------
CodeAlpha AI Internship - Task 2: FAQ Chatbot (v2 - improved accuracy)

A Streamlit chat interface backed by TF-IDF + cosine similarity matching
over a set of FAQs (see chatbot.py and data/faq_data.json).

Run with:
    streamlit run app.py
"""

import streamlit as st
from chatbot import FAQChatbot

st.set_page_config(
    page_title="CodeAlpha | FAQ Chatbot",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 FAQ Chatbot")
st.caption("CodeAlpha Artificial Intelligence Internship — Task 2 (Topic: NLP Fundamentals)")


@st.cache_resource(show_spinner="Loading chatbot brain...")
def load_bot():
    return FAQChatbot()


bot = load_bot()

# ---------------------------------------------------------------------
# Sidebar: show example questions the bot can answer
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("💡 Try asking about:")
    for q in bot.all_questions():
        st.markdown(f"- {q}")

# ---------------------------------------------------------------------
# Chat history state
# ---------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I'm the CodeAlpha FAQ Bot 🤖. Ask me anything about "
            "NLP fundamentals — tokenization, stemming, chatbots, and more!",
        }
    ]

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------
user_input = st.chat_input("Type your question here...")

if user_input:
    # Show user's message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get bot response
    answer, matched_question, score = bot.get_response(user_input)

    # Show bot's message
    with st.chat_message("assistant"):
        st.markdown(answer)
        if matched_question:
            st.caption(f"Matched FAQ: \u201c{matched_question}\u201d \u00b7 similarity score: {score:.2f}")

    st.session_state.messages.append({"role": "assistant", "content": answer})

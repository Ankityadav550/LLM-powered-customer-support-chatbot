
import streamlit as st
from src.chatbot import SupportChatbot


st.set_page_config(
    page_title="Support Chatbot with Memory",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Customer Support Chatbot")
st.caption("AI assistant • FAQ retrieval • conversation memory • escalation")

st.info(
    "I’m an AI support assistant. Don’t share passwords, one-time "
    "codes, full card numbers, or sensitive personal information. "
    "I’m not a substitute for professional advice."
)


@st.cache_resource
def load_bot():
    return SupportChatbot()


bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.subheader("Session controls")
    st.write(
        f"Messages in this session: {len(st.session_state.messages)}"
    )

    if st.button("Clear conversation memory"):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Memory is in-process for this browser session only. "
        "It is not stored in a persistent database."
    )


# Display previous messages without metadata.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# Accept a new user message.
prompt = st.chat_input("How can I help?")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Pass previous user messages to the chatbot for memory recall.
    history = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in st.session_state.messages[:-1]
        if message["role"] == "user"
    ]

    result = bot.reply(prompt, history=history)

    # Save only the response and role, not debugging metadata.
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
    })

    with st.chat_message("assistant"):
        st.markdown(result["response"])

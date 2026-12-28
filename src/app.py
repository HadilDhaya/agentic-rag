import uuid

import streamlit as st

from agent import ask

st.set_page_config(page_title="Assistant TunTel")
st.title("Assistant Agentic RAG TunTel")

if "thread" not in st.session_state:
    st.session_state.thread = str(uuid.uuid4())
    st.session_state.history = []

if st.sidebar.button("Nouvelle conversation"):
    st.session_state.thread = str(uuid.uuid4())
    st.session_state.history = []


def show(r):
    st.chat_message("user").write(r["question"])
    with st.chat_message("assistant"):
        st.markdown(r["answer"])
        st.caption(f"{r['seconds']} s · {r['llm_calls']} appels LLM · "
                   f"{r['input_tokens'] + r['output_tokens']} tokens")
        with st.expander("Traçabilité : actions et observations"):
            st.json(r["actions"])


for item in st.session_state.history:
    show(item)

question = st.chat_input("Votre question")
if question:
    try:
        with st.spinner("Recherche en cours..."):
            result = ask(question, st.session_state.thread)
        st.session_state.history.append(result)
        show(result)
    except Exception as e:
        st.error(f"Erreur : {e}")
        st.session_state.thread = str(uuid.uuid4())
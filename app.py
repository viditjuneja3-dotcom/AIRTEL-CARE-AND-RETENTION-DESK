%%writefile app.py
import json
import streamlit as st

from guards import guard

from rag import (
    load_data,
    make_chunks,
    answer_question
)

from mock_llm import FALLBACK, REFUSAL, hash_embed


st.set_page_config(
    page_title="Care Assistant",
    page_icon="📞",
    layout="centered"
)


@st.cache_resource
def load_knowledge_base():

    articles, questions = load_data()

    chunks = make_chunks(
        articles,
        "article"
    )

    embeddings = __import__("numpy").vstack([
        hash_embed(chunk["text"])
        for chunk in chunks
    ])

    return chunks, embeddings


def get_choice():

    with open(
        "outputs/rag_choice.json",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def main():

    st.title("Airtel Care Assistant")

    st.write(
        "Ask questions about telecom plans, billing, "
        "technical support and cancellation policies."
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input(
        "Ask the care desk",
        key="question"
    )

    if st.button(
        "Ask",
        key="ask"
    ):

        decision = guard(question)

        if decision != "allow":

            outcome = "Blocked: " + decision

            st.warning(outcome)

        else:

            chunks, embeddings = load_knowledge_base()

            choice = get_choice()

            answer = answer_question(
                question,
                chunks,
                embeddings,
                int(choice["k"]),
                float(choice["threshold"])
            )

            if answer in [FALLBACK, REFUSAL]:

                outcome = answer

                st.error(answer)

            else:

                outcome = answer

                st.success(answer)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome
        })

    # Sidebar history
    st.sidebar.title("Question history")

    for item in st.session_state.history:

        st.sidebar.markdown(
            f"**Question:** {item['question']}"
        )

        st.sidebar.markdown(
            f"**Outcome:** {item['outcome']}"
        )

        st.sidebar.divider()


if __name__ == "__main__":
    main()

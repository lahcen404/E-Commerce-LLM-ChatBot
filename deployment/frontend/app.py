
import os

import requests
import streamlit as st


# Page configuration
st.set_page_config(
    page_title="E-commerce AI Assistant",
    page_icon="🛍️",
    layout="centered",
)

# FastAPI configuration
API_URL = os.getenv(
    "API_URL",
    "http://localhost:8001/chat"
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Header
st.title("🛍️ E-commerce AI Assistant")
st.caption("AI-powered customer support | Qwen 2.5 + QLoRA")

st.divider()


# Sidebar
with st.sidebar:
    st.header("About")
    st.write("An AI customer support chatbot for e-commerce.")
    st.write("**Model:** QLoRA fine-tuned Qwen 2.5 1.5B")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and "latency" in message:
            st.caption(
                f"Model: {message['model']} | "
                f"Response time: {message['latency']:.2f}s"
            )


# Chat input
if prompt := st.chat_input("How can I help you today?"):

    # Save the current user message
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Get previous conversation messages (excluding current message)
    conversation_history = st.session_state.messages[:-1]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    API_URL,
                    json={
                        "message": prompt,
                        "messages": conversation_history,
                        "temperature": 0.3,
                        "max_tokens": 400,
                    },
                    timeout=120,
                )

                response.raise_for_status()
                result = response.json()

                answer = result["response"]
                latency = result["latency_seconds"]
                model = result["model"]

                st.markdown(answer)

                st.caption(
                    f"Model: {model} | Response time: {latency:.2f}s"
                )

                # Save assistant response
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "latency": latency,
                        "model": model,
                    }
                )

            except requests.RequestException as error:
                st.error(
                    "Unable to connect to the AI service. "
                    "Please check that the FastAPI backend is running."
                )
                st.caption(str(error))

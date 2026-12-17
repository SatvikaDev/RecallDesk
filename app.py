
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from hindsight_client import Hindsight

# Load environment variables
load_dotenv()
for key in [
    "GROQ_API_KEY",
    "HINDSIGHT_API_KEY",
    "HINDSIGHT_BASE_URL",
    "HINDSIGHT_BANK_ID"
]:
    if key in st.secrets:
        os.environ[key] = str(st.secrets[key])

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HINDSIGHT_API_KEY = os.getenv("HINDSIGHT_API_KEY")
HINDSIGHT_BASE_URL = os.getenv("HINDSIGHT_BASE_URL")
BANK_ID = os.getenv("HINDSIGHT_BANK_ID")

# Configure Streamlit
st.set_page_config(
    page_title="RecallDesk AI",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 RecallDesk AI")
st.caption("An AI assistant with long-term memory")

# Check API configuration
if not all([
    GROQ_API_KEY,
    HINDSIGHT_API_KEY,
    HINDSIGHT_BASE_URL,
    BANK_ID
]):
    st.error("API configuration missing. Please check your .env file.")
    st.stop()

# Connect to Groq
groq_client = Groq(api_key=GROQ_API_KEY)

# Connect to Hindsight
memory_client = Hindsight(
    base_url=HINDSIGHT_BASE_URL,
    api_key=HINDSIGHT_API_KEY
)

# Store conversation in Streamlit session
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
user_input = st.chat_input("Ask me anything...")

if user_input:
    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    try:
        # Retrieve relevant memories
        memories = memory_client.recall(
            bank_id=BANK_ID,
            query=user_input
        )

        memory_context = "\n".join(
            memory.text for memory in memories.results
        )

        # Prepare AI instructions
        system_prompt = f"""
        You are RecallDesk, a helpful AI customer support assistant.

        Use the following stored memories when relevant:
        {memory_context}

        Answer clearly, politely and accurately.
        If you do not know something, do not invent information.
        """

        # Generate AI response using Groq
        response = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": system_prompt},
                *[
                    {
                        "role": msg["role"],
                        "content": msg["content"]
                    }
                    for msg in st.session_state.messages[-10:]
                ]
            ],
            temperature=0.5
        )

        assistant_reply = response.choices[0].message.content

        # Display assistant response
        with st.chat_message("assistant"):
            st.write(assistant_reply)

        st.session_state.messages.append({
            "role": "assistant",
            "content": assistant_reply
        })

        # Store conversation in Hindsight
        memory_client.retain(
            bank_id=BANK_ID,
            content=f"Customer: {user_input}\nAssistant: {assistant_reply}",
            context="RecallDesk customer support conversation"
        )

    except Exception as e:
        st.error(f"Something went wrong: {e}")


"""Streamlit frontend for LangGraph chatbot with thread-aware conversation state.

This module implements a Streamlit UI that tracks conversation threads in
`st.session_state`. It supports:
- starting a new chat thread,
- listing previously retrieved thread ids in the sidebar,
- loading a selected thread's history from the backend,
- streaming assistant responses with thread metadata and run name.
"""

import streamlit as st
from langgraph_tool_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage
import uuid

# ---------------------------------------------------------------------------
# Helper functions for conversation state management
# ---------------------------------------------------------------------------

def reset_conversation():
    """Start a fresh chat thread and clear local message history."""
    thread_id = uuid.uuid4()
    st.session_state['thread_id'] = thread_id
    # The new thread id is created here; it can later be registered in chat_threads.
    st.session_state['message_history'] = []


def add_thread_id(thread_id):
    """Track thread ids in session state for display in the sidebar."""
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    """Load stored messages for the given thread id from the backend."""
    return chatbot.get_state(config={'configurable': {'thread_id': thread_id}}).values['messages']


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
# Streamlit keeps state across reruns in st.session_state, so we initialize
# required keys only once.
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = uuid.uuid4()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

# Ensure the active thread id is tracked among saved thread ids.
# add_thread_id(st.session_state['thread_id'])


# ---------------------------------------------------------------------------
# Sidebar UI for thread management
# ---------------------------------------------------------------------------
# The sidebar allows the user to start a new chat and reopen saved thread ids.
st.sidebar.title("LangGraph Chatbot")
if st.sidebar.button("New Chat"):
    reset_conversation()

st.sidebar.header("My Conversation with LangGraph")
for thread_id in st.session_state['chat_threads'][::-1]:  # Show most recent threads first
    # Each thread id is displayed as a button label for future extension.
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        st.session_state['message_history'] = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'
            st.session_state['message_history'].append({'role': role, 'content': msg.content})

# ---------------------------------------------------------------------------
# Chat history display
# ---------------------------------------------------------------------------
# Render prior messages in the current conversation as chat bubbles.
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])


# ---------------------------------------------------------------------------
# User input handling
# ---------------------------------------------------------------------------
# Capture a new user prompt and stream the assistant response.
user_input = st.chat_input('Type here')

if user_input:
    # Ensure the current thread id is registered before backend calls.
    add_thread_id(st.session_state['thread_id'])
    # Config = {'configurable': {'thread_id': st.session_state['thread_id']}}

    # Build the backend config object including thread metadata and run name.
    Config = {
        'configurable': {"thread_id": st.session_state['thread_id']},
        "metadata":{
            "thread_id": st.session_state['thread_id'],
        },
        "run_name":"chat turn"
    }
    # Add the user's message to the local history before sending it.
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})

    with st.chat_message('user'):
        st.text(user_input)

    # Request a streamed response from the chatbot backend.
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=Config,
                stream_mode='messages'
            )
        )

    # Store the assistant reply after it finishes streaming.
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

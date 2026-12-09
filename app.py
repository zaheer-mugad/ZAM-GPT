import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import streamlit as st
from openai import OpenAI


APP_TITLE = "ZAM-GPT"
CHATS_DIR = Path(__file__).resolve().parent / "chats"
CHATS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "OpenAI GPT-4o Mini": "openai/gpt-4o-mini",
    "Google Gemini 2.5 Flash": "google/gemini-2.5-flash",
}
DEFAULT_SYSTEM_PROMPT = "You are ZAM-GPT, a helpful and concise AI assistant."


def get_api_key() -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        return api_key

    try:
        return str(st.secrets["OPENROUTER_API_KEY"])
    except (KeyError, FileNotFoundError):
        return ""


def create_chat() -> dict[str, Any]:
    chat_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return {
        "id": chat_id,
        "title": "New chat",
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def chat_path(chat_id: str) -> Path:
    return CHATS_DIR / f"{chat_id}.json"


def save_chat(chat: dict[str, Any]) -> None:
    chat["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary_path = chat_path(chat["id"]).with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(chat, file, ensure_ascii=False, indent=2)
    temporary_path.replace(chat_path(chat["id"]))


def load_chats() -> dict[str, dict[str, Any]]:
    chats: dict[str, dict[str, Any]] = {}
    for path in CHATS_DIR.glob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as file:
                chat = json.load(file)
            if chat.get("id") and isinstance(chat.get("messages"), list):
                chats[chat["id"]] = chat
        except (json.JSONDecodeError, OSError):
            continue
    return chats


def initialize_state() -> None:
    if "chats" not in st.session_state:
        st.session_state.chats = load_chats()

    if "active_chat_id" not in st.session_state:
        if st.session_state.chats:
            newest = max(
                st.session_state.chats.values(),
                key=lambda chat: chat.get("updated_at", ""),
            )
            st.session_state.active_chat_id = newest["id"]
        else:
            chat = create_chat()
            st.session_state.chats[chat["id"]] = chat
            save_chat(chat)
            st.session_state.active_chat_id = chat["id"]

    if "saved_system_prompt" not in st.session_state:
        st.session_state.saved_system_prompt = DEFAULT_SYSTEM_PROMPT
    if "system_prompt_draft" not in st.session_state:
        st.session_state.system_prompt_draft = st.session_state.saved_system_prompt


def get_active_chat() -> dict[str, Any]:
    chat = st.session_state.chats.get(st.session_state.active_chat_id)
    if chat is None:
        chat = create_chat()
        st.session_state.chats[chat["id"]] = chat
        st.session_state.active_chat_id = chat["id"]
        save_chat(chat)
    return chat


def create_openrouter_client() -> OpenAI:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. Add it to local Streamlit secrets "
            "or set it as an environment variable."
        )
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


def request_reply(
    client: OpenAI,
    model: str,
    system_prompt: str,
    messages: Iterable[dict[str, str]],
    temperature: float,
    max_tokens: int,
    stream: bool,
) -> Any:
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, *messages],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
    )


def set_chat_title(chat: dict[str, Any], content: str) -> None:
    if chat["title"] == "New chat":
        chat["title"] = content.strip().replace("\n", " ")[:40]
        if len(content.strip()) > 40:
            chat["title"] += "..."


st.set_page_config(page_title=APP_TITLE, page_icon="Z", layout="wide")
initialize_state()

with st.sidebar:
    st.title(APP_TITLE)

    if st.button("New chat", use_container_width=True):
        chat = create_chat()
        st.session_state.chats[chat["id"]] = chat
        st.session_state.active_chat_id = chat["id"]
        save_chat(chat)
        st.rerun()

    st.subheader("Chats")
    sorted_chats = sorted(
        st.session_state.chats.values(),
        key=lambda chat: chat.get("updated_at", ""),
        reverse=True,
    )
    for chat in sorted_chats:
        is_active = chat["id"] == st.session_state.active_chat_id
        if st.button(
            chat["title"],
            key=f"chat-{chat['id']}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.active_chat_id = chat["id"]
            st.rerun()

    if st.button("Delete current chat", use_container_width=True):
        chat = get_active_chat()
        try:
            chat_path(chat["id"]).unlink(missing_ok=True)
        except OSError as error:
            st.error(f"Could not delete the chat file: {error}")
        else:
            del st.session_state.chats[chat["id"]]
            if st.session_state.chats:
                newest = max(
                    st.session_state.chats.values(),
                    key=lambda item: item.get("updated_at", ""),
                )
                st.session_state.active_chat_id = newest["id"]
            else:
                new_chat = create_chat()
                st.session_state.chats[new_chat["id"]] = new_chat
                save_chat(new_chat)
                st.session_state.active_chat_id = new_chat["id"]
            st.rerun()

    st.divider()
    st.subheader("Model")
    model_name = st.selectbox(
        "Choose model",
        options=list(MODELS.keys()),
        index=0,
        label_visibility="collapsed",
    )
    model = MODELS[model_name]

    st.subheader("Settings")
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.slider("Maximum output tokens", 128, 4096, 800, 128)
    context_length = st.slider("Recent messages sent", 2, 40, 12, 2)
    stream_response = st.toggle("Stream response", value=True)

    st.subheader("System prompt")
    st.text_area(
        "System prompt",
        key="system_prompt_draft",
        height=150,
        label_visibility="collapsed",
    )
    if st.button("Save", use_container_width=True):
        st.session_state.saved_system_prompt = st.session_state.system_prompt_draft
        st.success("System prompt saved for this session.")

st.title(APP_TITLE)
chat = get_active_chat()

for message in chat["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Message ZAM-GPT")
if prompt:
    chat["messages"].append({"role": "user", "content": prompt})
    set_chat_title(chat, prompt)
    save_chat(chat)

    with st.chat_message("user"):
        st.markdown(prompt)

    recent_messages = chat["messages"][-context_length:]
    recent_messages = [
        message
        for message in recent_messages
        if message["role"] in {"user", "assistant"}
    ]

    try:
        client = create_openrouter_client()

        if stream_response:
            completion = request_reply(
                client,
                model,
                st.session_state.saved_system_prompt,
                recent_messages,
                temperature,
                max_tokens,
                stream=True,
            )

            def stream_chunks() -> Iterable[str]:
                for chunk in completion:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content

            with st.chat_message("assistant"):
                assistant_reply = st.write_stream(stream_chunks())
        else:
            completion = request_reply(
                client,
                model,
                st.session_state.saved_system_prompt,
                recent_messages,
                temperature,
                max_tokens,
                stream=False,
            )
            assistant_reply = completion.choices[0].message.content or ""
            with st.chat_message("assistant"):
                st.markdown(assistant_reply)

        chat["messages"].append(
            {"role": "assistant", "content": assistant_reply}
        )
        save_chat(chat)
    except Exception as error:
        st.error(f"Could not get a response: {error}")

"""
OpenAI Chat API + Streamlit 챗봇
Streamlit Cloud 배포 시 Secrets 에 OPENAI_API_KEY 를 등록하세요.
"""

from __future__ import annotations

import streamlit as st
from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"
MODEL_OPTIONS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4-turbo",
    "gpt-3.5-turbo",
]


def get_client() -> OpenAI:
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        st.error(
            "API 키가 설정되지 않았습니다.\n\n"
            "**로컬:** `.streamlit/secrets.toml` 에 `OPENAI_API_KEY` 를 추가하거나, "
            "`secrets.toml.example` 을 참고해 `secrets.toml` 을 만드세요.\n\n"
            "**Streamlit Cloud:** App Settings → Secrets 에 `OPENAI_API_KEY` 를 추가하세요."
        )
        st.stop()
    return OpenAI(api_key=api_key)


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer clearly and concisely. "
                "If the user writes in Korean, reply in Korean unless they ask otherwise.",
            }
        ]


def main() -> None:
    st.set_page_config(
        page_title="OpenAI 챗봇",
        page_icon="💬",
        layout="centered",
    )

    init_session_state()

    st.title("💬 OpenAI 챗봇")
    st.caption("Streamlit + OpenAI Chat Completions (스트리밍)")

    with st.sidebar:
        model = st.selectbox("모델", MODEL_OPTIONS, index=0)
        temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.05)
        if st.button("대화 초기화", use_container_width=True):
            st.session_state.messages = [
                m
                for m in st.session_state.messages
                if m["role"] == "system"
            ]
            st.rerun()

    for msg in st.session_state.messages:
        if msg["role"] == "system":
            continue
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("메시지를 입력하세요…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        client = get_client()
        with st.chat_message("assistant"):
            placeholder = st.empty()
            assistant_text = ""
            stream = client.chat.completions.create(
                model=model,
                messages=st.session_state.messages,
                temperature=temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                assistant_text += delta
                placeholder.markdown(assistant_text + "▌")
            placeholder.markdown(assistant_text)

        st.session_state.messages.append(
            {"role": "assistant", "content": assistant_text}
        )


if __name__ == "__main__":
    main()

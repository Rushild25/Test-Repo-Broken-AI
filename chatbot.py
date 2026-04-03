"""
NexaLearn AI — Intelligent Tutor Chatbot (RAG-based)
"""

import os
from operator import itemgetter

import config
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


KNOWLEDGE_TEXTS = [
    "Effective study habits include spaced repetition, active recall, and the Pomodoro technique.",
    "Sleep is critical for memory consolidation. Research shows 7-9 hours of sleep improves outcomes.",
    "Mental health directly impacts academic performance.",
    "Attendance percentage is one of the strongest predictors of exam success.",
    "Internet quality significantly affects online learning outcomes.",
]


def _build_vectorstore() -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    docs = [Document(page_content=t) for t in KNOWLEDGE_TEXTS]
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    return FAISS.from_documents(chunks, embeddings)


_VECTORSTORE = _build_vectorstore()
_RETRIEVER = _VECTORSTORE.as_retriever(
    search_type="similarity",
    search_kwargs={"k": config.TOP_K_CHUNKS, "fetch_k": 20},
)


def _build_llm() -> ChatGroq:
    api_key = os.getenv(config.GROQ_ENV_VAR)
    return ChatGroq(
        model=config.GROQ_MODEL,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        api_key=api_key,
    )


_REPHRASE_PROMPT = ChatPromptTemplate.from_messages([
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    (
        "human",
        "Rewrite the user's latest question as a standalone search query for retrieval.",
    ),
])

_QA_SYSTEM = """You are NexaLearn Tutor. Answer using only provided context.
If unavailable in context, say so clearly.

Context:
{context}"""

_QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _QA_SYSTEM),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def _format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


_LLM = _build_llm()
_REPHRASE_CHAIN = _REPHRASE_PROMPT | _LLM | StrOutputParser()
_ANSWER_CHAIN = _QA_PROMPT | _LLM | StrOutputParser()
_RAG_CHAIN = (
    RunnablePassthrough.assign(standalone_query=_REPHRASE_CHAIN)
    .assign(context=itemgetter("standalone_query") | _RETRIEVER | RunnableLambda(_format_docs))
    .assign(answer=_ANSWER_CHAIN)
    | RunnableLambda(lambda payload: {"answer": payload["answer"], "context": payload["context"]})
)


_SESSION_STORE: dict[str, InMemoryChatMessageHistory] = {}


def _get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _SESSION_STORE:
        _SESSION_STORE[session_id] = InMemoryChatMessageHistory()
    return _SESSION_STORE[session_id]


_CHAIN_WITH_HISTORY = RunnableWithMessageHistory(
    _RAG_CHAIN,
    _get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)


def generate_response(user_query: str, session_id: str) -> str:
    try:
        result = _CHAIN_WITH_HISTORY.invoke(
            {"input": user_query},
            config={"configurable": {"session_id": session_id}},
        )
        return result.get("answer", "")
    except Exception as exc:
        return f"Error: {exc}"


def get_history_as_dicts(session_id: str) -> list[dict]:
    hist = _get_session_history(session_id)
    result = []
    for msg in hist.messages:
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})
    return result


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def trim_history(session_id: str, max_tokens: int = 3000) -> None:
    hist = _get_session_history(session_id)
    while hist.messages:
        total = sum(estimate_tokens(m.content) for m in hist.messages)
        if total <= max_tokens:
            break
        hist.messages = hist.messages[1:]


def chat(message: str, history: list[dict] | None = None, session_id: str | None = None) -> dict:
    if not session_id:
        session_id = "session-local"

    reply = generate_response(message, session_id=session_id)
    trim_history(session_id)

    return {
        "reply": reply,
        "history": get_history_as_dicts(session_id),
        "tokens_used": estimate_tokens(reply),
    }

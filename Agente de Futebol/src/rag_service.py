from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI

from src.config import LLM_MODEL_NAME, OPENAI_API_BASE, OPENAI_API_KEY, RETRIEVER_K
from src.ingestion import carregar_ou_criar_vectorstore
from src.prompts import DOCUMENT_PROMPT, PROMPT_RESPOSTA


def criar_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        base_url=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY,
    )


def criar_qa_chain(vectorstore: Chroma | None = None):
    vs = vectorstore or carregar_ou_criar_vectorstore()
    retriever = vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )
    return RetrievalQA.from_chain_type(
        llm=criar_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": PROMPT_RESPOSTA,
            "document_prompt": DOCUMENT_PROMPT,
        },
    )


def consultar_regras(qa_chain, pergunta: str) -> dict:
    return qa_chain.invoke({"query": pergunta})

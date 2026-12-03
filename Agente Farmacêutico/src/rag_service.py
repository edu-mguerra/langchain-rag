import re
import unicodedata

from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI

from src.config import LLM_MODEL_NAME, OPENAI_API_BASE, OPENAI_API_KEY, RETRIEVER_K
from src.constants import ALIASES_MEDICAMENTOS, KEYWORDS_CATEGORIAS
from src.prompts import DOCUMENT_PROMPT, PROMPT_RESPOSTA


def normalizar_texto(texto: str) -> str:
    texto_norm = unicodedata.normalize("NFD", texto.lower())
    return "".join(ch for ch in texto_norm if unicodedata.category(ch) != "Mn")


def criar_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        base_url=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY,
    )


def inferir_filtro_metadados(pergunta: str) -> dict | None:
    """Detecta menções a medicamento e categoria na pergunta para filtrar a busca no Chroma."""
    texto = normalizar_texto(pergunta)

    medicamentos_detectados = [
        med
        for med, aliases in ALIASES_MEDICAMENTOS.items()
        if any(re.search(rf"\b{re.escape(alias)}\b", texto) for alias in aliases)
    ]

    categorias_detectadas = [
        cat
        for cat, termos in KEYWORDS_CATEGORIAS.items()
        if any(termo in texto for termo in termos)
    ]

    condicoes = []
    if len(medicamentos_detectados) == 1:
        condicoes.append({"medicamento": medicamentos_detectados[0]})
    if len(categorias_detectadas) == 1:
        condicoes.append({"categoria": categorias_detectadas[0]})

    if not condicoes:
        return None
    if len(condicoes) == 1:
        return condicoes[0]
    return {"$and": condicoes}


def criar_qa_chain(
    vectorstore: Chroma, llm: ChatOpenAI, filtro: dict | None = None
):
    search_kwargs: dict = {"k": RETRIEVER_K}
    if filtro:
        search_kwargs["filter"] = filtro

    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": PROMPT_RESPOSTA,
            "document_prompt": DOCUMENT_PROMPT,
        },
    )


def consultar_bulas(
    vectorstore: Chroma, llm: ChatOpenAI, pergunta: str
) -> tuple[dict, dict | None]:
    filtro = inferir_filtro_metadados(pergunta)
    qa_chain = criar_qa_chain(vectorstore, llm, filtro)
    resposta = qa_chain.invoke({"query": pergunta})

    # Fallback: caso o filtro combinado seja restritivo demais, refaz filtrando só por medicamento
    if not resposta["source_documents"] and filtro and "$and" in filtro:
        filtro_med = next((c for c in filtro["$and"] if "medicamento" in c), None)
        filtro = filtro_med
        qa_chain = criar_qa_chain(vectorstore, llm, filtro_med)
        resposta = qa_chain.invoke({"query": pergunta})

    return resposta, filtro

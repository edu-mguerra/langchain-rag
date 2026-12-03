import re
import unicodedata

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from src.config import (
    LLM_MODEL_NAME,
    OPENAI_API_BASE,
    OPENAI_API_KEY,
    RETRIEVER_K,
    TOP_K_RERANK,
)
from src.constants import ALIASES_DOCUMENTOS, KEYWORDS_CATEGORIAS
from src.prompts import DOCUMENT_PROMPT, PROMPT_RERANK, PROMPT_RESPOSTA


def normalizar_texto(texto: str) -> str:
    texto_norm = unicodedata.normalize("NFD", texto.lower())
    return "".join(ch for ch in texto_norm if unicodedata.category(ch) != "Mn")


def criar_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        base_url=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY,
        temperature=0,
    )


def inferir_filtro_metadados(pergunta: str) -> dict | None:
    """Detecta menções ao documento de RH e à categoria temática para refinar a busca no Chroma."""
    texto = normalizar_texto(pergunta)

    documentos_detectados = [
        doc_key
        for doc_key, aliases in ALIASES_DOCUMENTOS.items()
        if any(re.search(rf"\b{re.escape(alias)}\b", texto) for alias in aliases)
    ]

    categorias_detectadas = [
        cat
        for cat, termos in KEYWORDS_CATEGORIAS.items()
        if any(termo in texto for termo in termos)
    ]

    condicoes = []
    if len(documentos_detectados) == 1:
        condicoes.append({"documento": documentos_detectados[0]})
    if len(categorias_detectadas) == 1:
        condicoes.append({"categoria": categorias_detectadas[0]})

    if not condicoes:
        return None
    if len(condicoes) == 1:
        return condicoes[0]
    return {"$and": condicoes}


def extrair_nota_rerank(resposta_llm: str) -> float:
    match = re.search(r"\d+(?:[.,]\d+)?", resposta_llm)
    if not match:
        return 0.0
    valor = float(match.group(0).replace(",", "."))
    return max(0.0, min(10.0, valor))


def rerank_documentos(
    pergunta: str, documentos: list[Document], cliente_llm: ChatOpenAI
) -> list[tuple[Document, float]]:
    """Reordena os trechos recuperados avaliando a relevância semântica com o LLM."""
    avaliados: list[tuple[int, Document, float]] = []
    for indice, doc in enumerate(documentos):
        prompt_formatado = PROMPT_RERANK.format(
            pergunta=pergunta,
            titulo_documento=doc.metadata.get("titulo_documento", "Política de RH"),
            categoria=doc.metadata.get("categoria", "geral"),
            texto=doc.page_content,
        )
        conteudo = str(cliente_llm.invoke(prompt_formatado).content)
        nota = extrair_nota_rerank(conteudo)
        avaliados.append((indice, doc, nota))

    avaliados.sort(key=lambda item: (item[2], -item[0]), reverse=True)
    return [(doc, nota) for _, doc, nota in avaliados[:TOP_K_RERANK]]


def recuperar_trechos(
    vectorstore: Chroma, pergunta: str
) -> tuple[list[Document], dict | None]:
    filtro = inferir_filtro_metadados(pergunta)
    search_kwargs: dict = {"k": RETRIEVER_K}
    if filtro:
        search_kwargs["filter"] = filtro

    trechos = vectorstore.as_retriever(search_kwargs=search_kwargs).invoke(pergunta)

    if len(trechos) < 2 and filtro and "$and" in filtro:
        filtro_doc = next((c for c in filtro["$and"] if "documento" in c), None)
        if filtro_doc:
            filtro = filtro_doc
            trechos = vectorstore.as_retriever(
                search_kwargs={"k": RETRIEVER_K, "filter": filtro_doc}
            ).invoke(pergunta)

    if not trechos and filtro:
        filtro = None
        trechos = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K}).invoke(
            pergunta
        )

    return trechos, filtro


def serializar_fontes(trechos_avaliados: list[tuple[Document, float]]) -> list[dict]:
    fontes = []
    for doc, nota in trechos_avaliados:
        fontes.append(
            {
                "titulo_documento": doc.metadata.get(
                    "titulo_documento", doc.metadata.get("documento", "Documento")
                ),
                "documento": doc.metadata.get("documento", "Documento"),
                "categoria": doc.metadata.get("categoria", "geral"),
                "page": doc.metadata.get("page", 1),
                "score": round(nota, 1),
                "trecho": re.sub(r"\s+", " ", doc.page_content).strip()[:280],
            }
        )
    return fontes


def gerar_resposta_final(
    pergunta: str,
    trechos_avaliados: list[tuple[Document, float]],
    cliente_llm: ChatOpenAI,
) -> str:
    blocos_contexto = [
        DOCUMENT_PROMPT.format(
            titulo_documento=doc.metadata.get("titulo_documento", "Política de RH"),
            categoria=doc.metadata.get("categoria", "geral"),
            page=doc.metadata.get("page", 1),
            score=f"{nota:.1f}",
            page_content=doc.page_content,
        )
        for doc, nota in trechos_avaliados
    ]
    prompt_completo = PROMPT_RESPOSTA.format(
        context="\n\n---\n\n".join(blocos_contexto),
        question=pergunta,
    )
    return str(cliente_llm.invoke(prompt_completo).content)

import hashlib
import json
import os
import shutil

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    OPENAI_API_BASE,
    OPENAI_API_KEY,
    PERSIST_DIR,
)
from src.constants import CAMINHO_PDF


class NomicOpenAIEmbeddings(OpenAIEmbeddings):
    """Adiciona os prefixos esperados pelo modelo nomic-embed-text-v1.5 quando ativo."""

    def _usa_prefixo_nomic(self) -> bool:
        return "nomic-embed-text" in (self.model or "").lower()

    def embed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs
    ) -> list[list[float]]:
        if self._usa_prefixo_nomic():
            texts = [
                t if t.startswith("search_document:") else f"search_document: {t}"
                for t in texts
            ]
        return super().embed_documents(texts, chunk_size=chunk_size, **kwargs)

    def embed_query(self, text: str, **kwargs) -> list[float]:
        if self._usa_prefixo_nomic() and not text.startswith("search_query:"):
            text = f"search_query: {text}"
        return super().embed_query(text, **kwargs)


def criar_embeddings() -> NomicOpenAIEmbeddings:
    return NomicOpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        base_url=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY,
        check_embedding_ctx_length=False,
    )


def calcular_assinatura_indice() -> str:
    hasher = hashlib.sha256()
    dados_config = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "pdf": os.path.basename(CAMINHO_PDF),
        "pdf_size": os.path.getsize(CAMINHO_PDF),
    }
    hasher.update(json.dumps(dados_config, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()


def carregar_ou_criar_vectorstore(persist_dir: str = PERSIST_DIR) -> Chroma:
    embeddings = criar_embeddings()
    manifest_path = os.path.join(persist_dir, "index_manifest.json")
    assinatura_atual = calcular_assinatura_indice()

    if os.path.exists(persist_dir) and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            if manifest.get("signature") == assinatura_atual:
                vs = Chroma(
                    persist_directory=persist_dir,
                    embedding_function=embeddings,
                )
                total = vs._collection.count()
                if total == manifest.get("chunk_count", -1) and total > 0:
                    return vs
        except Exception:
            pass

    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)

    documentos = PyPDFLoader(CAMINHO_PDF).load()
    for doc in documentos:
        doc.metadata["page"] = doc.metadata.get("page", 0) + 1

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(documentos)

    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    os.makedirs(persist_dir, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "signature": assinatura_atual,
                "chunk_count": len(chunks),
            },
            f,
            indent=2,
        )
    return vs

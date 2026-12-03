import hashlib
import json
import os
import re
import shutil

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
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
from src.constants import CAMINHOS_BULA, PADRAO_HISTORICO, PADROES_SECAO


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


def pagina_eh_historico(texto: str) -> bool:
    return bool(PADRAO_HISTORICO.search(texto))


def detectar_categoria_linha(linha: str) -> str | None:
    linha_limpa = re.sub(r"\s+", " ", linha).strip()
    if not linha_limpa:
        return None
    for categoria, padrao in PADROES_SECAO:
        if padrao.search(linha_limpa):
            return categoria
    return None


def extrair_secoes_bula(caminho_pdf: str) -> list[Document]:
    """Carrega o PDF, descarta páginas de histórico de alterações e divide pelas seções numeradas."""
    medicamento = os.path.basename(caminho_pdf).replace(".pdf", "")
    paginas = PyPDFLoader(caminho_pdf).load()

    secoes_docs: list[Document] = []
    categoria_atual = "identificacao"

    for doc_pagina in paginas:
        texto_pagina = doc_pagina.page_content or ""
        if pagina_eh_historico(texto_pagina):
            continue

        numero_pagina = doc_pagina.metadata.get("page", 0) + 1
        linhas = texto_pagina.splitlines()

        buffer_linhas: list[str] = []
        i = 0
        while i < len(linhas):
            linha_atual = linhas[i].strip()
            linha_combinada = linha_atual
            if (
                i + 1 < len(linhas)
                and re.match(r"^[1-9]\.\s+", linha_atual)
                and not linha_atual.endswith("?")
            ):
                proxima = linhas[i + 1].strip()
                if proxima.isupper() or proxima.endswith("?"):
                    linha_combinada = f"{linha_atual} {proxima}"

            nova_categoria = detectar_categoria_linha(linha_combinada)
            if nova_categoria is not None:
                texto_bloco = "\n".join(buffer_linhas).strip()
                if texto_bloco:
                    secoes_docs.append(
                        Document(
                            page_content=texto_bloco,
                            metadata={
                                "source": caminho_pdf,
                                "medicamento": medicamento,
                                "categoria": categoria_atual,
                                "page": numero_pagina,
                            },
                        )
                    )
                buffer_linhas = [linhas[i]]
                if linha_combinada != linha_atual:
                    buffer_linhas.append(linhas[i + 1])
                    i += 1
                categoria_atual = nova_categoria
            else:
                buffer_linhas.append(linhas[i])
            i += 1

        texto_bloco = "\n".join(buffer_linhas).strip()
        if texto_bloco:
            secoes_docs.append(
                Document(
                    page_content=texto_bloco,
                    metadata={
                        "source": caminho_pdf,
                        "medicamento": medicamento,
                        "categoria": categoria_atual,
                        "page": numero_pagina,
                    },
                )
            )

    return secoes_docs


def construir_chunks() -> list[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    secoes: list[Document] = []
    for caminho in CAMINHOS_BULA:
        secoes.extend(extrair_secoes_bula(caminho))
    return text_splitter.split_documents(secoes)


def calcular_assinatura_indice() -> str:
    """Gera um hash da configuração de indexação (PDFs, chunking, modelo de embedding e regras)."""
    hasher = hashlib.sha256()
    dados_config = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "regras": [(cat, pat.pattern) for cat, pat in PADROES_SECAO],
        "historico": PADRAO_HISTORICO.pattern,
    }
    hasher.update(json.dumps(dados_config, sort_keys=True).encode("utf-8"))

    for caminho in sorted(CAMINHOS_BULA):
        hasher.update(os.path.basename(caminho).encode("utf-8"))
        with open(caminho, "rb") as f:
            while bloco := f.read(65536):
                hasher.update(bloco)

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

    chunks = construir_chunks()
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

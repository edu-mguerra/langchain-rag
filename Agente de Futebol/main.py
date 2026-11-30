import hashlib
import json
import os
import shutil
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
RETRIEVER_K = 3

caminho_pdf = os.path.join(
    BASE_DIR, "documents", "Livro_de_Regras_2026_2027_1606947884.pdf"
)
persist_dir = os.path.join(BASE_DIR, "chroma_regras_futebol")


class NomicOpenAIEmbeddings(OpenAIEmbeddings):
    """Adiciona os prefixos esperados pelo modelo nomic-embed-text-v1.5 quando ativo."""

    def _usa_prefixo_nomic(self) -> bool:
        return "nomic-embed-text" in (self.model or "").lower()

    def embed_documents(self, texts: list[str], chunk_size: int | None = None, **kwargs) -> list[list[float]]:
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


embeddings = NomicOpenAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
    check_embedding_ctx_length=False,
)


def calcular_assinatura_indice() -> str:
    hasher = hashlib.sha256()
    dados_config = {
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5"),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "pdf": os.path.basename(caminho_pdf),
        "pdf_size": os.path.getsize(caminho_pdf),
    }
    hasher.update(json.dumps(dados_config, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()


def carregar_ou_criar_vectorstore() -> Chroma:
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
                if vs._collection.count() == manifest.get("chunk_count", -1) and vs._collection.count() > 0:
                    return vs
        except Exception:
            pass

    # Remove banco antigo ou sem manifesto para evitar duplicatas
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)

    document = PyPDFLoader(caminho_pdf).load()
    for doc in document:
        doc.metadata["page"] = doc.metadata.get("page", 0) + 1

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(document)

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


vectorstore = carregar_ou_criar_vectorstore()

# Cria o retriever -> recuperador dos k trechos mais similares à pergunta
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": RETRIEVER_K},
)

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "qwen2.5-vl-7b-instruct"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

prompt = PromptTemplate.from_template(
    """Responda em português, usando somente o contexto do Livro de Regras de Futebol.
Se a resposta não estiver no contexto, diga que não encontrou no livro de regras.

Contexto:
{context}

Pergunta: {question}
Resposta:"""
)

document_prompt = PromptTemplate.from_template(
    "[Livro de Regras | página {page}]\n{page_content}"
)

# Cria a cadeia de RAG ("stuff" junta os k chunks retornados em um único prompt)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={
        "prompt": prompt,
        "document_prompt": document_prompt,
    },
)

if __name__ == "__main__":
    print("Chat sobre Regras de Futebol iniciado! (digite 'sair' para encerrar)")

    while True:
        pergunta = input("\nVocê: ").strip()
        if pergunta.lower() in ("sair", "exit", "quit"):
            print("Encerrando...")
            break
        if not pergunta:
            continue

        resposta = qa_chain.invoke({"query": pergunta})
        for i, doc in enumerate(resposta["source_documents"], 1):
            pagina = doc.metadata.get("page", "?")
            print(f"[Fonte {i} | página {pagina}] -> {doc.page_content[:120]!r}")

        print(f"\nAgente: {resposta['result']}")

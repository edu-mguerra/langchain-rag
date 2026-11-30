import hashlib
import json
import os
import re
import shutil
import unicodedata
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

CHUNK_SIZE = 600
CHUNK_OVERLAP = 150
RETRIEVER_K = 8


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

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "qwen2.5-vl-7b-instruct"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

caminhos_bula = [
    os.path.join(BASE_DIR, "documents", "bula-mounjaro.pdf"),
    os.path.join(BASE_DIR, "documents", "Dipirona-Bula.pdf"),
]

# Padrões de início de seção estrutural da bula (títulos numerados da ANVISA e subseções principais)
PADROES_SECAO = [
    ("identificacao", re.compile(r"^(?:I\s*[-–]\s*IDENTIFICA[ÇC][ÃA]O\s+DO\s+MEDICAMENTO|APRESENTA[ÇC][ÕO]ES|COMPOSI[ÇC][ÃA]O)\b", re.IGNORECASE)),
    ("indicacao", re.compile(r"^1\.\s*PARA\s+QUE\s+ESTE\s+MEDICAMENTO\s+[ÉE]\s+INDICADO\??", re.IGNORECASE)),
    ("como_funciona", re.compile(r"^2\.\s*COMO\s+ESTE\s+MEDICAMENTO\s+FUNCIONA\??", re.IGNORECASE)),
    ("contraindicacao", re.compile(r"^3\.\s*QUANDO\s+N[ÃA]O\s+DEVO\s+USAR\s+ESTE\s+MEDICAMENTO\??", re.IGNORECASE)),
    ("advertencias_precaucoes", re.compile(r"^4\.\s*O\s+QUE\s+DEVO\s+SABER\s+ANTES\s+DE\s+USAR\s+ESTE\s+MEDICAMENTO\??", re.IGNORECASE)),
    ("interacoes", re.compile(r"^Intera[çc][õo]es\s+medicamentosas\b", re.IGNORECASE)),
    ("armazenamento", re.compile(r"^5\.\s*ONDE,\s*COMO\s+E\s+POR\s+QUANTO\s+TEMPO\s+POSSO\s+GUARDAR\s+ESTE\s+MEDICAMENTO\??", re.IGNORECASE)),
    ("posologia_modo_uso", re.compile(r"^(?:6\.\s*COMO\s+DEVO\s+USAR\s+ESTE\s+MEDICAMENTO\??|7\.\s*O\s+QUE\s+DEVO\s+FAZER\s+QUANDO\s+EU\s+ME\s+ESQUECER\s+DE\s+USAR\s+ESTE\s+MEDICAMENTO\??)", re.IGNORECASE)),
    ("reacoes_adversas", re.compile(r"^8\.\s*QUAIS\s+OS\s+MALES\s+QUE\s+ESTE\s+MEDICAMENTO\s+PODE\s+ME\s+CAUSAR\??", re.IGNORECASE)),
    ("superdosagem", re.compile(r"^9\.\s*O\s+QUE\s+FAZER\s+SE\s+ALGU[ÉE]M\s+USAR\s+UMA\s+QUANTIDADE\s+MAIOR\s+DO\s+QUE\s+A\s+INDICADA\s+DESTE\s+MEDICAMENTO\??", re.IGNORECASE)),
    ("dizeres_legais", re.compile(r"^(?:III\s*[-–]\s*)?DIZERES\s+LEGAIS\b", re.IGNORECASE)),
]

PADRAO_HISTORICO = re.compile(
    r"Hist[óo]rico\s+de\s+altera[çc][ãa]o\s+para\s+a\s+bula|Dados\s+da\s+submiss[ãa]o\s+eletr[ôo]nica",
    re.IGNORECASE,
)


def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(ch for ch in texto if unicodedata.category(ch) != "Mn")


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
            # Alguns títulos longos (ex.: item 5, 7 ou 9) podem quebrar em duas linhas no PDF
            linha_combinada = linha_atual
            if i + 1 < len(linhas) and re.match(r"^[1-9]\.\s+", linha_atual) and not linha_atual.endswith("?"):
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
    for caminho in caminhos_bula:
        secoes.extend(extrair_secoes_bula(caminho))
    return text_splitter.split_documents(secoes)


def calcular_assinatura_indice() -> str:
    """Gera um hash da configuração de indexação (PDFs, chunking, modelo de embedding e código de extração)."""
    hasher = hashlib.sha256()
    dados_config = {
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5"),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "regras": [(cat, pat.pattern) for cat, pat in PADROES_SECAO],
        "historico": PADRAO_HISTORICO.pattern,
    }
    hasher.update(json.dumps(dados_config, sort_keys=True).encode("utf-8"))

    for caminho in sorted(caminhos_bula):
        hasher.update(os.path.basename(caminho).encode("utf-8"))
        with open(caminho, "rb") as f:
            while bloco := f.read(65536):
                hasher.update(bloco)

    return hasher.hexdigest()


def carregar_ou_criar_vectorstore(persist_dir: str) -> Chroma:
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


ALIASES_MEDICAMENTOS = {
    "bula-mounjaro": ["mounjaro", "tirzepatida"],
    "Dipirona-Bula": ["dipirona"],
}

KEYWORDS_CATEGORIAS = {
    "contraindicacao": ["contraindic", "nao devo usar", "nao pode usar", "quem nao pode"],
    "indicacao": ["para que serve", "para que e indicado", "indicacao", "indicacoes"],
    "como_funciona": ["como funciona", "mecanismo de acao", "inicio de acao", "tempo de acao"],
    "posologia_modo_uso": ["como usar", "como devo usar", "posologia", "dosagem", "dose", "como tomar", "esquecer de usar", "esqueci"],
    "reacoes_adversas": ["reacao adversa", "reacoes adversas", "efeito colateral", "efeitos colaterais", "quais os males"],
    "armazenamento": ["como guardar", "onde guardar", "armazenar", "armazenamento", "geladeira", "validade"],
    "superdosagem": ["superdosagem", "overdose", "quantidade maior", "dose maior"],
    "interacoes": ["interacao medicamentosa", "interacoes medicamentosas", "outros medicamentos"],
    "identificacao": ["composicao", "excipientes", "apresentacoes", "apresentacao"],
    "advertencias_precaucoes": ["advertencia", "precaucao", "precaucoes", "gravidez", "gestante", "amamentacao", "lactacao", "antes de usar"],
}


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
    # Só filtra por medicamento quando apenas um medicamento específico é mencionado
    if len(medicamentos_detectados) == 1:
        condicoes.append({"medicamento": medicamentos_detectados[0]})

    # Só filtra por categoria quando apenas uma categoria clara é identificada
    if len(categorias_detectadas) == 1:
        condicoes.append({"categoria": categorias_detectadas[0]})

    if not condicoes:
        return None
    if len(condicoes) == 1:
        return condicoes[0]
    return {"$and": condicoes}


persist_dir = os.path.join(BASE_DIR, "chroma_bula")
vectorstore = carregar_ou_criar_vectorstore(persist_dir)

prompt = PromptTemplate.from_template(
    """Responda em português, usando somente o contexto.
Se a resposta não estiver nele, diga que não encontrou na bula.
Indique sempre o medicamento e não misture informações de bulas diferentes.

Contexto:
{context}

Pergunta: {question}
Resposta:"""
)

document_prompt = PromptTemplate.from_template(
    "[{medicamento} | seção: {categoria} | página {page}]\n{page_content}"
)


def criar_qa_chain(filtro: dict | None = None):
    search_kwargs: dict = {"k": RETRIEVER_K}
    if filtro:
        search_kwargs["filter"] = filtro

    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # Junta os k chunks recuperados pelo retriever em um único prompt
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": prompt,
            "document_prompt": document_prompt,
        },
    )


if __name__ == "__main__":
    print("Chat sobre Bulas de medicamentos iniciado! (digite 'sair' para encerrar)")

    while True:
        pergunta = input("\nVocê: ").strip()
        if pergunta.lower() in ("sair", "exit", "quit"):
            print("Encerrando...")
            break
        if not pergunta:
            continue

        filtro = inferir_filtro_metadados(pergunta)
        qa_chain = criar_qa_chain(filtro)
        resposta = qa_chain.invoke({"query": pergunta})

        # Fallback: caso o filtro de categoria + medicamento seja restritivo demais, refaz filtrando só por medicamento
        if not resposta["source_documents"] and filtro and "$and" in filtro:
            filtro_med = next((c for c in filtro["$and"] if "medicamento" in c), None)
            qa_chain = criar_qa_chain(filtro_med)
            resposta = qa_chain.invoke({"query": pergunta})

        if filtro:
            print(f"[Filtro aplicado] {filtro}")
        for i, doc in enumerate(resposta["source_documents"], 1):
            print(f"[Fonte {i}] {doc.metadata} -> {doc.page_content[:120]!r}")

        print(f"\nAgente: {resposta['result']}")

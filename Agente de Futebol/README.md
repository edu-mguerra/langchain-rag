# Agente de Futebol — RAG sobre Regras Oficiais

Sistema de **Retrieval-Augmented Generation (RAG)** em Python para consulta conversacional sobre o livro oficial de regras de futebol, utilizando **LangChain**, **ChromaDB** e modelos locais servidos via API compatível com OpenAI (LM Studio).

---

## Arquitetura do Pipeline RAG

1. **Ingestão (`PyPDFLoader`)**: Carregamento e extração de texto página a página do documento PDF em `documents/` (usando caminhos absolutos via `BASE_DIR` e numeração de página 1-indexada).
2. **Chunking (`RecursiveCharacterTextSplitter`)**: Segmentação dos documentos em chunks de `500` caracteres com `100` caracteres de sobreposição (`chunk_overlap`) para preservação de contexto semântico.
3. **Embeddings (`NomicOpenAIEmbeddings`)**: Vetorização dos chunks utilizando o modelo local `text-embedding-nomic-embed-text-v1.5`, adicionando automaticamente os prefixos `search_document:` e `search_query:` recomendados pelo Nomic (`check_embedding_ctx_length=False` para compatibilidade com servidores locais).
4. **Vector Store Persistente (`langchain_chroma.Chroma`)**: Persistência local em `./chroma_regras_futebol` com manifesto de integridade (`index_manifest.json`), reaproveitando o banco existente e reindexando automaticamente caso o PDF, modelo ou parâmetros de chunking sejam alterados.
5. **Retrieval (`as_retriever`)**: Busca por similaridade semântica retornando os `k=3` trechos mais relevantes para a consulta.
6. **Geração (`ChatOpenAI` + `RetrievalQA`)**: Síntese da resposta com `chain_type="stuff"`, prompt restrito ao contexto em português, formatação de cada trecho com número de página (`document_prompt`) e exibição das páginas-fonte consultadas (`return_source_documents=True`).

---

## Stack Tecnológica

- **Linguagem:** Python 3.10+
- **Orquestração:** LangChain (`langchain`, `langchain-classic`, `langchain-chroma`, `langchain-community`, `langchain-core`, `langchain-openai`, `langchain-text-splitters`)
- **Banco Vetorial:** ChromaDB (`chromadb`)
- **Processamento de PDF:** PyPDF (`pypdf`)
- **Configuração:** `python-dotenv`
- **Inferência Local:** LM Studio (endpoints compatíveis com OpenAI)

---

## Estrutura do Projeto (Arquitetura Modular)

```text
Agente de Futebol/
├── documents/
│   └── Livro_de_Regras_2026_2027_1606947884.pdf
├── src/
│   ├── __init__.py
│   ├── config.py        # Variáveis de ambiente (.env), diretórios e hiperparâmetros
│   ├── constants.py     # Caminhos e constantes estáticas de domínio
│   ├── prompts.py       # Templates de prompt (PROMPT_RESPOSTA e DOCUMENT_PROMPT)
│   ├── ingestion.py     # NomicOpenAIEmbeddings, leitura do PDF, manifesto SHA-256 e ChromaDB
│   └── rag_service.py   # Orquestração da RetrievalQA chain desacoplada da interface
├── .env.example
├── main.py              # Entry point (interface CLI)
├── README.md
└── requirements.txt
```

> **Nota sobre o documento PDF:** O arquivo `Livro_de_Regras_2026_2027_1606947884.pdf` (~41 MB) é disponibilizado pela IFAB/CBF para fins de consulta e estudo. Verifique os termos de licença da instituição detentora dos direitos antes de redistribuir o documento publicamente.

---

## Pré-requisitos

- Python 3.10+
- Servidor local compatível com OpenAI (ex.: **LM Studio**) em execução na porta configurada, com os seguintes modelos carregados:
  - **Embedding:** `text-embedding-nomic-embed-text-v1.5`
  - **LLM:** `qwen2.5-vl-7b-instruct`

---

## Configuração e Execução

1. **Entre na pasta do agente e instale as dependências:**
   ```bash
   cd "Agente de Futebol"
   pip install -r requirements.txt
   ```

2. **Configure as variáveis de ambiente:**
   Copie o arquivo `.env.example` para `.env` dentro de `Agente de Futebol/` e ajuste conforme seu ambiente:
   ```env
   OPENAI_API_BASE=http://127.0.0.1:12346/v1
   OPENAI_API_KEY=lm-studio
   EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
   LLM_MODEL=qwen2.5-vl-7b-instruct
   ```

3. **Execute o agente:**
   ```bash
   python main.py
   ```

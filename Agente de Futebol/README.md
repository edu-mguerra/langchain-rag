# Agente de Futebol — RAG sobre Regras Oficiais

Sistema de **Retrieval-Augmented Generation (RAG)** em Python para consulta conversacional sobre o livro oficial de regras de futebol, utilizando **LangChain**, **ChromaDB** e modelos locais servidos via API compatível com OpenAI (LM Studio).

---

## Arquitetura do Pipeline RAG

1. **Ingestão (`PyPDFLoader`)**: Carregamento e extração de texto página a página do documento PDF em `documents/`.
2. **Chunking (`RecursiveCharacterTextSplitter`)**: Segmentação dos documentos em chunks de `500` caracteres com `100` caracteres de sobreposição (`chunk_overlap`) para preservação de contexto semântico.
3. **Embeddings (`OpenAIEmbeddings`)**: Vetorização dos chunks utilizando o modelo local `text-embedding-nomic-embed-text-v1.5` (`check_embedding_ctx_length=False` para compatibilidade com servidores locais).
4. **Vector Store (`Chroma`)**: Persistência local dos vetores e metadados em `./chroma_regras_futebol`.
5. **Retrieval (`as_retriever`)**: Busca por similaridade semântica retornando os `k=3` trechos mais relevantes para a consulta.
6. **Geração (`ChatOpenAI` + `RetrievalQA`)**: Síntese da resposta com `chain_type="stuff"` utilizando o modelo `qwen2.5-vl-7b-instruct`, retornando também os documentos-fonte (`return_source_documents=True`).

---

## Stack Tecnológica

- **Linguagem:** Python 3.14+
- **Orquestração:** LangChain (`langchain`, `langchain-classic`, `langchain-community`, `langchain-openai`, `langchain-text-splitters`)
- **Banco Vetorial:** ChromaDB (`chromadb`)
- **Processamento de PDF:** PyPDF (`pypdf`)
- **Configuração:** `python-dotenv`
- **Inferência Local:** LM Studio (endpoints compatíveis com OpenAI)

---

## Estrutura do Projeto

```text
projeto2/
├── .gitignore
└── Agente de Futebol/
    ├── documents/
    │   └── Livro_de_Regras_2026_2027_1606947884.pdf
    ├── .env.example
    ├── main.py
    ├── README.md
    └── requirements.txt
```

---

## Pré-requisitos

- Python 3.10+
- Servidor local compatível com OpenAI (ex.: **LM Studio**) em execução na porta configurada, com os seguintes modelos carregados:
  - **Embedding:** `text-embedding-nomic-embed-text-v1.5`
  - **LLM:** `qwen2.5-vl-7b-instruct`

---

## Configuração e Execução

1. **Instale as dependências:**
   ```bash
   pip install -r "Agente de Futebol/requirements.txt"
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
   python "Agente de Futebol/main.py"
   ```

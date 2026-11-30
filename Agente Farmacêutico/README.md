# Agente Farmacêutico — RAG Multi-Documento sobre Bulas

Sistema de **Retrieval-Augmented Generation (RAG)** em Python para consulta conversacional sobre bulas oficiais de medicamentos, utilizando **LangChain**, **ChromaDB**, enriquecimento semântico de metadados e modelos locais servidos via API compatível com OpenAI (LM Studio).

---

## Arquitetura do Pipeline RAG

1. **Ingestão Multi-Documento (`PyPDFLoader`)**: Carregamento iterativo das bulas em PDF localizadas em `documents/`, anexando automaticamente o metadado `medicamento` com base no nome do arquivo.
2. **Chunking (`RecursiveCharacterTextSplitter`)**: Segmentação dos documentos em chunks de `600` caracteres com `150` caracteres de sobreposição (`chunk_overlap`) para preservar o contexto entre parágrafos.
3. **Classificação Semântica de Metadados (`re`)**: Enriquecimento automático de cada chunk com o metadado `categoria` seguindo a estrutura padrão de bulas da ANVISA (`identificacao`, `indicacao`, `como_funciona`, `contraindicacao`, `advertencias_precaucoes`, `interacoes`, `armazenamento`, `posologia_modo_uso`, `reacoes_adversas`, `superdosagem` e `geral`), utilizando regex com limites de palavra (`\b`) para evitar falsos positivos e herança de seção (`categoria_atual`) para chunks de continuação.
4. **Embeddings (`OpenAIEmbeddings`)**: Vetorização dos chunks utilizando o modelo local `text-embedding-nomic-embed-text-v1.5` (`check_embedding_ctx_length=False` para compatibilidade com servidores locais).
5. **Vector Store Persistente (`Chroma`)**: Persistência local em `./chroma_bula`, com carregamento automático caso o banco já exista (evitando reindexação e duplicação de vetores a cada execução).
6. **Retrieval (`as_retriever`)**: Busca por similaridade semântica retornando os `k=8` trechos mais relevantes (com suporte a filtros por `medicamento` e `categoria`).
7. **Geração (`ChatOpenAI` + `RetrievalQA`)**: Síntese da resposta com `chain_type="stuff"` utilizando o modelo `qwen2.5-vl-7b-instruct` e exibição das fontes recuperadas (`return_source_documents=True`).

---

## Stack Tecnológica

- **Linguagem:** Python 3.10+
- **Orquestração:** LangChain (`langchain`, `langchain-classic`, `langchain-community`, `langchain-openai`, `langchain-text-splitters`)
- **Banco Vetorial:** ChromaDB (`chromadb`)
- **Processamento de PDF:** PyPDF (`pypdf`)
- **Configuração:** `python-dotenv`
- **Inferência Local:** LM Studio (endpoints compatíveis com OpenAI)

---

## Estrutura do Projeto

```text
Agente Farmacêutico/
├── documents/
│   ├── bula-mounjaro.pdf
│   └── Dipirona-Bula.pdf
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
   pip install -r requirements.txt
   ```

2. **Configure as variáveis de ambiente:**
   Copie `.env.example` para `.env` dentro de `Agente Farmacêutico/` e ajuste conforme seu ambiente:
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

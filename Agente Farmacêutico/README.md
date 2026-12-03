# Agente Farmacêutico — RAG Multi-Documento sobre Bulas

Sistema de **Retrieval-Augmented Generation (RAG)** em Python para consulta conversacional sobre bulas oficiais de medicamentos, utilizando **LangChain**, **ChromaDB**, segmentação estrutural por seção da bula e modelos locais servidos via API compatível com OpenAI (LM Studio).

---

## Arquitetura do Pipeline RAG

1. **Ingestão e Limpeza Multi-Documento (`PyPDFLoader`)**: Carregamento iterativo das bulas em PDF localizadas em `documents/`, anexando automaticamente o metadado `medicamento` e descartando páginas de *Histórico de alteração para a bula* (evitando falsos positivos com tabelas de histórico).
2. **Segmentação por Seção Estrutural (`extrair_secoes_bula`)**: O texto de cada bula é dividido primeiro pelos títulos numerados da ANVISA (`1.` a `9.`) e subseções principais (`identificacao`, `indicacao`, `como_funciona`, `contraindicacao`, `advertencias_precaucoes`, `interacoes`, `armazenamento`, `posologia_modo_uso`, `reacoes_adversas`, `superdosagem` e `dizeres_legais`), garantindo que cada seção receba sua categoria exata sem misturar o fim de uma seção com o início da próxima.
3. **Chunking (`RecursiveCharacterTextSplitter`)**: Aplicação do splitter dentro de cada seção com `chunk_size=600` e `chunk_overlap=150`, preservando os metadados `medicamento`, `categoria` e `page`.
4. **Embeddings (`NomicOpenAIEmbeddings`)**: Vetorização dos chunks utilizando o modelo local `text-embedding-nomic-embed-text-v1.5`, adicionando automaticamente os prefixos `search_document:` e `search_query:` (`check_embedding_ctx_length=False`).
5. **Vector Store com Manifesto de Integridade (`langchain_chroma.Chroma`)**: Persistência local em `./chroma_bula` validada por hash SHA-256 (`index_manifest.json`) cobrindo o conteúdo dos PDFs, parâmetros de chunking, regras de seção e modelo de embedding — reindexando automaticamente caso qualquer parâmetro mude ou caso uma indexação anterior tenha falhado.
6. **Retrieval com Filtro de Metadados (`inferir_filtro_metadados`)**: Busca semântica (`k=8`) com detecção automática de filtros por `medicamento` e `categoria` a partir da pergunta do usuário (com fallback automático caso a combinação de filtros não retorne resultados).
7. **Geração Contextualizada (`ChatOpenAI` + `RetrievalQA`)**: Síntese da resposta com `chain_type="stuff"`, prompt em português restrito ao contexto da bula e `document_prompt` que injeta `[{medicamento} | seção: {categoria} | página {page}]` em cada trecho enviado ao LLM, impedindo a mistura de informações entre bulas diferentes.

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
Agente Farmacêutico/
├── documents/
│   ├── bula-mounjaro.pdf
│   └── Dipirona-Bula.pdf
├── src/
│   ├── __init__.py
│   ├── config.py        # Variáveis de ambiente (.env), diretórios e hiperparâmetros
│   ├── constants.py     # Padrões regex ANVISA, aliases de medicamentos e keywords de filtro
│   ├── prompts.py       # Templates de prompt (PROMPT_RESPOSTA e DOCUMENT_PROMPT)
│   ├── ingestion.py     # NomicOpenAIEmbeddings, extração estrutural de seções e ChromaDB
│   └── rag_service.py   # Inferência de filtros, fallback e orquestração da RetrievalQA chain
├── .env.example
├── main.py              # Entry point (interface CLI)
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

1. **Entre na pasta do agente e instale as dependências:**
   ```bash
   cd "Agente Farmacêutico"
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

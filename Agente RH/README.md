# Agente de RH — RAG com Reranking e Interface Streamlit

Sistema de **Retrieval-Augmented Generation (RAG)** em Python com interface web conversacional em **Streamlit** para consulta de políticas e procedimentos internos de Recursos Humanos (*Manual de Férias* e *Política de Home Office*), utilizando **LangChain**, **ChromaDB**, **LLM Reranking** e inferência 100% local via **LM Studio**.

![Interface do Agente de RH em Streamlit](./assets/interface-streamlit.png)

---

## Interface Conversacional com Streamlit

Diferente dos agentes baseados exclusivamente em terminal (CLI), o **Agente de RH** utiliza o **Streamlit** para oferecer uma experiência web interativa voltada ao colaborador:

- **Barra Lateral Informativa (`st.sidebar`)**: Exibe a base documental indexada (`Férias.pdf` e `PolíticadeHomeOffice.pdf`), os modelos locais ativos no LM Studio e o botão **Nova conversa** para limpar o estado da sessão.
- **Sugestões Rápidas (`st.pills`)**: Chips interativos na tela inicial com dúvidas frequentes sobre elegibilidade, restrições de home office, acúmulo e reprogramação de férias.
- **Transparência das Etapas (`st.status` em modo `compact` e `step`)**: Linha do tempo expansível em cada resposta mostrando o filtro de metadados aplicado na busca vetorial, as notas atribuídas pelo **LLM Reranking** (`0` a `10`) e o tempo total de processamento.
- **Rastreabilidade de Fontes (`st.expander`)**: Painel *Fontes consultadas* abaixo de cada resposta citando documento, página, seção temática, nota de relevância e trecho original utilizado.
- **Performance e Estado (`@st.cache_resource` + `st.session_state`)**: Mantém o cliente de embeddings, o LLM e a conexão com o ChromaDB em memória entre interações sem recarregar ou reindexar documentos a cada pergunta.

---

## Arquitetura do Pipeline RAG

1. **Ingestão e Limpeza Multi-Documento (`PyPDFLoader`)**: Carregamento das políticas de RH em PDF localizadas em `documents/`, anexando os metadados `documento` e `titulo_documento` e descartando páginas de *Sumário* para evitar falsos positivos com índices pontilhados.
2. **Segmentação por Seção Estrutural (`extrair_secoes_rh`)**: Cada página é segmentada pelas seções numeradas dos manuais e políticas (`modalidades_elegibilidade`, `jornada_ponto`, `equipamentos_seguranca_dados`, `responsabilidades`, `conceito_periodo_aquisitivo`, `programacao_reprogramacao`, `acumulo_interrupcao_indenizacao`, `procedimentos_sistemas`, `base_legal_documentacao` e `disposicoes_gerais`), preservando a categoria temática exata e a numeração de página (`1-based`).
3. **Chunking (`RecursiveCharacterTextSplitter`)**: Divisão de cada seção em chunks com `chunk_size=800` e `chunk_overlap=150`, mantendo os metadados originais.
4. **Embeddings (`NomicOpenAIEmbeddings`)**: Vetorização local com `text-embedding-nomic-embed-text-v1.5`, injetando automaticamente os prefixos `search_document:` (indexação) e `search_query:` (consulta) com `check_embedding_ctx_length=False`.
5. **Vector Store com Manifesto de Integridade (`langchain_chroma.Chroma`)**: Persistência local em `./chroma_rh` validada por assinatura SHA-256 (`index_manifest.json`) sobre o binário dos PDFs, parâmetros de chunking, expressões regulares de seção e modelo de embedding.
6. **Retrieval com Filtro Dinâmico de Metadados (`inferir_filtro_metadados`)**: Busca semântica inicial (`k=6`) filtrando automaticamente por `documento` e/ou `categoria` conforme os termos da pergunta, com fallback progressivo caso a interseção de filtros seja restritiva demais.
7. **LLM Reranking (`rerank_documentos`)**: Avaliação semântica individual dos `k=6` trechos recuperados pelo modelo `qwen2.5-vl-7b-instruct` em escala de `0` a `10`, reordenando e selecionando os `top_k=4` trechos mais relevantes antes da síntese final.
8. **Geração Contextualizada (`DOCUMENT_PROMPT` + `PROMPT_RESPOSTA`)**: Síntese estritamente fundamentada nos trechos selecionados, injetando documento, seção, página e nota de relevância no prompt para impedir mistura de regras entre políticas distintas.

---

## Stack Tecnológica

- **Linguagem:** Python 3.10+
- **Interface Web:** Streamlit (`streamlit`)
- **Orquestração:** LangChain (`langchain`, `langchain-chroma`, `langchain-community`, `langchain-core`, `langchain-openai`, `langchain-text-splitters`)
- **Banco Vetorial:** ChromaDB (`chromadb`)
- **Processamento de PDF:** PyPDF (`pypdf`)
- **Configuração:** `python-dotenv`
- **Inferência Local:** LM Studio (endpoints compatíveis com OpenAI)

---

## Estrutura do Projeto (Arquitetura Modular)

```text
Agente RH/
├── assets/
│   └── interface-streamlit.png
├── documents/
│   ├── Férias.pdf
│   └── PolíticadeHomeOffice.pdf
├── src/
│   ├── __init__.py
│   ├── config.py        # Variáveis de ambiente (.env), diretórios e hiperparâmetros
│   ├── constants.py     # Títulos, aliases, padrões regex de seções, keywords e sugestões da UI
│   ├── prompts.py       # Templates de prompt (PROMPT_RERANK, PROMPT_RESPOSTA e DOCUMENT_PROMPT)
│   ├── ingestion.py     # NomicOpenAIEmbeddings, extração estrutural de seções e ChromaDB
│   └── rag_service.py   # Inferência de filtros, recuperação vetorial, LLM Reranking e síntese
├── .env.example
├── main.py              # Entry point (interface conversacional Streamlit)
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
   cd "Agente RH"
   pip install -r requirements.txt
   ```

2. **Configure as variáveis de ambiente:**
   Copie `.env.example` para `.env` dentro de `Agente RH/` e ajuste conforme seu ambiente:
   ```env
   OPENAI_API_BASE=http://127.0.0.1:12346/v1
   OPENAI_API_KEY=lm-studio
   EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
   LLM_MODEL=qwen2.5-vl-7b-instruct
   ```

3. **Execute a interface web com Streamlit:**
   ```bash
   python -m streamlit run main.py
   ```

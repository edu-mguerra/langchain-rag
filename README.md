# LangChain RAG — Coleção de Agentes Especialistas

Repositório de projetos práticos de Engenharia de IA focados em arquiteturas **RAG (Retrieval-Augmented Generation)** progressivas com **LangChain**, **ChromaDB**, **Streamlit** e inferência 100% local via servidores compatíveis com a API OpenAI (**LM Studio**).

Todos os agentes seguem uma **arquitetura modular padronizada em camadas (`src/`)**, separando configurações, constantes de domínio, templates de prompt, ingestão vetorial e serviços de orquestração da camada de interface (CLI ou Web).

---

## Visão Geral dos Projetos

| # | Projeto | Domínio | Interface | Evolução Técnica no RAG | Status |
|---|---|---|---|---|---|
| 1 | [Agente de Futebol](./Agente%20de%20Futebol/README.md) | Regras Oficiais de Futebol (IFAB/CBF) | CLI | RAG sobre documento extenso único, prefixos semânticos Nomic, persistência com manifesto SHA-256 e citação de páginas | Concluído |
| 2 | [Agente Farmacêutico](./Agente%20Farmac%C3%AAutico/README.md) | Bulas de Medicamentos (ANVISA) | CLI | RAG multi-documento, descarte de histórico, segmentação estrutural por seções numeradas e filtro dinâmico de metadados com fallback | Concluído |
| 3 | [Agente de RH](./Agente%20RH/README.md) | Políticas de Férias e Home Office | Web (Streamlit) | RAG multi-documento + **LLM Reranking** (`0–10`), segmentação estrutural, filtro de metadados e UI conversacional com timeline de etapas | Concluído |
| 4 | Projeto 4 | *Em breve* | — | — | Planejado |

---

## Detalhamento dos Três Agentes Desenvolvidos

### 1. [Agente de Futebol](./Agente%20de%20Futebol/README.md) — Fundamentos Sólidos de RAG
Voltado à consulta rápida do *Livro Oficial de Regras de Futebol (2026/2027)*. Estabelece a base arquitetural do repositório:
- Extração página a página (`1-based`) e chunking com sobreposição controlada (`500` / `100`).
- Customização `NomicOpenAIEmbeddings` adicionando os prefixos `search_document:` e `search_query:` recomendados pelo modelo `nomic-embed-text-v1.5`.
- Validação de integridade do banco vetorial via manifesto `SHA-256` (`index_manifest.json`), evitando reindexações desnecessárias ou duplicação de chunks.

### 2. [Agente Farmacêutico](./Agente%20Farmac%C3%AAutico/README.md) — RAG Multi-Documento e Filtro Estrutural
Especializado na leitura simultânea de múltiplas bulas oficiais da ANVISA (*Mounjaro* e *Dipirona*) sem cruzamento indevido de informações entre medicamentos:
- Limpeza automática de páginas de *Histórico de Alteração da Bula* durante a ingestão.
- **Segmentação estrutural pré-chunking**: divide o documento pelas seções oficiais numeradas da ANVISA (`1.` a `9.`, como *Indicações*, *Contraindicações*, *Posologia* e *Reações Adversas*) antes de aplicar o splitter.
- **Inferência dinâmica de filtros (`$and`)**: identifica na pergunta do usuário qual medicamento e qual seção da bula devem ser filtrados no ChromaDB, com fallback automático caso a combinação seja restritiva demais.

### 3. [Agente de RH](./Agente%20RH/README.md) — LLM Reranking e Interface Web em Streamlit
Assistente corporativo para dúvidas sobre o *Manual de Procedimentos de Férias* e a *Política Interna de Home Office*, elevando a precisão da recuperação e a experiência de uso:
- **Segundo estágio de relevância (LLM Reranking)**: recupera os `k=6` candidatos iniciais (com suporte a filtro dinâmico de metadados e exclusão de páginas de *Sumário*) e utiliza o LLM local para pontuar cada trecho de `0` a `10`, enviando apenas o `top_k=4` reordenado para a geração final.
- **Interface Web Conversacional com Streamlit**: barra lateral com inventário da base e modelos ativos, sugestões rápidas em `st.pills`, linha do tempo expansível das etapas de busca e reranking (`st.status`) e citações detalhadas das fontes consultadas.

![Preview do Agente de RH em Streamlit](./Agente%20RH/assets/interface-streamlit.png)

---

## Stack Tecnológica

- **Linguagem:** Python 3.10+
- **Orquestração LLM / RAG:** LangChain (`langchain`, `langchain-classic`, `langchain-chroma`, `langchain-community`, `langchain-core`, `langchain-openai`, `langchain-text-splitters`)
- **Vector Store:** ChromaDB (`chromadb`)
- **Interface Web:** Streamlit (`streamlit`)
- **Ingestão de Documentos:** PyPDF (`pypdf`)
- **Configuração de Ambiente:** `python-dotenv`
- **Inferência Local:** LM Studio (API compatível com OpenAI)
  - **Embedding padrão:** `text-embedding-nomic-embed-text-v1.5`
  - **LLM padrão:** `qwen2.5-vl-7b-instruct`

---

## Arquitetura Modular em Camadas (`src/`)

Todos os projetos compartilham a mesma organização interna de pacotes:

```text
langchain-rag/
├── .gitignore
├── README.md
├── Agente de Futebol/
│   ├── documents/
│   ├── src/
│   │   ├── config.py        # Variáveis .env, caminhos e hiperparâmetros
│   │   ├── constants.py     # Dados estáticos e constantes de domínio
│   │   ├── prompts.py       # PromptTemplates desacoplados
│   │   ├── ingestion.py     # Embeddings, extração de PDF, manifesto SHA-256 e ChromaDB
│   │   └── rag_service.py   # Regra de negócio e orquestração RAG
│   ├── .env.example
│   ├── main.py              # Entry point (CLI)
│   ├── README.md
│   └── requirements.txt
├── Agente Farmacêutico/
│   ├── documents/
│   ├── src/                 # Mesma divisão modular em camadas
│   ├── .env.example
│   ├── main.py              # Entry point (CLI)
│   ├── README.md
│   └── requirements.txt
└── Agente RH/
    ├── assets/
    │   └── interface-streamlit.png
    ├── documents/
    ├── src/                 # Mesma divisão modular + LLM Reranking
    ├── .env.example
    ├── main.py              # Entry point (Interface Web Streamlit)
    ├── README.md
    └── requirements.txt
```

---

## Como Executar

1. Certifique-se de que o **LM Studio** (ou servidor compatível com OpenAI) esteja ativo com os modelos de embedding e LLM carregados.
2. Entre na pasta do agente desejado, instale as dependências e configure o `.env` a partir do `.env.example`:
   ```bash
   cd "Agente RH"
   pip install -r requirements.txt
   cp .env.example .env
   ```
3. Inicie o agente:
   - **Projetos CLI (`Agente de Futebol` e `Agente Farmacêutico`):**
     ```bash
     python main.py
     ```
   - **Projeto Web (`Agente RH`):**
     ```bash
     python -m streamlit run main.py
     ```

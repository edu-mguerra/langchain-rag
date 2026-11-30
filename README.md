# LangChain RAG — Coleção de Agentes Especialistas

Repositório de projetos práticos focados em arquiteturas **RAG (Retrieval-Augmented Generation)** com **LangChain**, **ChromaDB** e inferência 100% local via servidores compatíveis com a API OpenAI (**LM Studio**).

Cada pasta representa um agente independente, com ingestão de documentos, estratégia de chunking, banco vetorial persistente e documentação própria.

---

## Projetos

| # | Projeto | Domínio | Principais Conceitos | Status |
|---|---|---|---|---|
| 1 | [Agente de Futebol](./Agente%20de%20Futebol/README.md) | Regras Oficiais de Futebol | Pipeline RAG com PDF único, ChromaDB persistente com manifesto de integridade, prompt contextualizado e exibição de fontes | Concluído |
| 2 | [Agente Farmacêutico](./Agente%20Farmac%C3%AAutico/README.md) | Bulas de Medicamentos (ANVISA) | RAG multi-documento, segmentação estrutural por seções da bula, filtro dinâmico de metadados, `document_prompt` com identificação do medicamento e persistência validada por hash | Concluído |
| 3 | Projeto 3 | *Em breve* | — | Planejado |
| 4 | Projeto 4 | *Em breve* | — | Planejado |

---

## Stack Comum

- **Linguagem:** Python 3.10+
- **Orquestração LLM / RAG:** LangChain (`langchain`, `langchain-classic`, `langchain-chroma`, `langchain-community`, `langchain-core`, `langchain-openai`, `langchain-text-splitters`)
- **Vector Store:** ChromaDB (`chromadb`)
- **Ingestão de Documentos:** PyPDF (`pypdf`)
- **Configuração de Ambiente:** `python-dotenv`
- **Inferência Local:** LM Studio (API compatível com OpenAI)
  - **Embedding padrão:** `text-embedding-nomic-embed-text-v1.5`
  - **LLM padrão:** `qwen2.5-vl-7b-instruct`

---

## Estrutura do Repositório

```text
langchain-rag/
├── .gitignore
├── README.md
├── Agente de Futebol/
│   ├── documents/
│   ├── .env.example
│   ├── main.py
│   ├── README.md
│   └── requirements.txt
└── Agente Farmacêutico/
    ├── documents/
    ├── .env.example
    ├── main.py
    ├── README.md
    └── requirements.txt
```

---

## Como Executar Qualquer Agente

1. Certifique-se de que o **LM Studio** (ou outro servidor compatível com OpenAI) esteja ativo com os modelos de embedding e LLM carregados.
2. Entre na pasta do agente desejado, instale as dependências e crie o `.env` a partir do `.env.example`:
   ```bash
   cd "Agente Farmacêutico"
   pip install -r requirements.txt
   cp .env.example .env
   python main.py
   ```
3. Consulte o `README.md` interno de cada projeto para detalhes específicos da arquitetura e dos documentos utilizados.

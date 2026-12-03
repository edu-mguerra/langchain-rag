from langchain_core.prompts import PromptTemplate

PROMPT_RESPOSTA = PromptTemplate.from_template(
    """Responda em português, usando somente o contexto do Livro de Regras de Futebol.
Se a resposta não estiver no contexto, diga que não encontrou no livro de regras.

Contexto:
{context}

Pergunta: {question}
Resposta:"""
)

DOCUMENT_PROMPT = PromptTemplate.from_template(
    "[Livro de Regras | página {page}]\n{page_content}"
)

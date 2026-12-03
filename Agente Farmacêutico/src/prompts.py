from langchain_core.prompts import PromptTemplate

PROMPT_RESPOSTA = PromptTemplate.from_template(
    """Responda em português, usando somente o contexto.
Se a resposta não estiver nele, diga que não encontrou na bula.
Indique sempre o medicamento e não misture informações de bulas diferentes.

Contexto:
{context}

Pergunta: {question}
Resposta:"""
)

DOCUMENT_PROMPT = PromptTemplate.from_template(
    "[{medicamento} | seção: {categoria} | página {page}]\n{page_content}"
)

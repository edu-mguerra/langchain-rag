from langchain_core.prompts import PromptTemplate

PROMPT_RERANK = PromptTemplate.from_template(
    """Você é um avaliador especialista em políticas de Recursos Humanos.
Avalie a relevância do trecho abaixo para responder à pergunta do usuário em uma escala de 0 a 10
(onde 0 = totalmente irrelevante e 10 = responde diretamente com precisão).
Responda APENAS com o número (exemplo: 8.5).

Pergunta: {pergunta}

Documento: {titulo_documento} | Seção: {categoria}
Trecho:
{texto}

Nota (0 a 10):"""
)

PROMPT_RESPOSTA = PromptTemplate.from_template(
    """Você é um especialista em Políticas e Procedimentos de Recursos Humanos.
Responda em português de forma clara, objetiva e fundamentada SOMENTE nos trechos do contexto abaixo.
Se a resposta não constar nos trechos fornecidos, informe claramente que não encontrou essa informação nas políticas consultadas.
Indique sempre de qual documento vem a regra (Manual de Férias ou Política de Home Office) e não misture regras de documentos diferentes.

Contexto recuperado:
{context}

Pergunta do colaborador: {question}
Resposta:"""
)

DOCUMENT_PROMPT = PromptTemplate.from_template(
    "[{titulo_documento} | seção: {categoria} | página {page} | relevância: {score}/10]\n{page_content}"
)

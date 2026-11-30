import os
import re
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

embeddings = OpenAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
    check_embedding_ctx_length=False
)

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY")
)

caminhos_bula = [
    os.path.join(BASE_DIR, "documents", "bula-mounjaro.pdf"),
    os.path.join(BASE_DIR, "documents", "Dipirona-Bula.pdf")
]
documentos = []

for caminho in caminhos_bula:
    loader = PyPDFLoader(caminho)
    docs = loader.load() #carregar conteudo 

    #vamos adicionar o nome do documento como metadado
    for doc in docs:
        doc.metadata["medicamento"] = os.path.basename(caminho).replace(".pdf", "")
    
    documentos.extend(docs)

#print(len(documentos))


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 600, #tamanho maximo de cada chunk
    chunk_overlap = 150 #sobreposição
)


chunks = text_splitter.split_documents(documentos)

#print(len(chunks))

# Regras de classificação por seção de bula (usando \b para evitar falsos positivos como "ação" em "lactação")
regras_categorias = [
    ("contraindicacao", r"\b(contraindicaç(ão|ões)|quando não devo usar|não deve ser utilizad[oa]|não é indicado para)\b"),
    ("indicacao", r"\b(para que este medicamento é indicado|indicaç(ão|ões)( terapêuticas?)?)\b"),
    ("como_funciona", r"\b(como este medicamento funciona|mecanismo de ação|ação do medicamento|características farmacológicas)\b"),
    ("advertencias_precaucoes", r"\b(advertências?|precauç(ão|ões)|o que devo saber antes de usar)\b"),
    ("interacoes", r"\b(intera(ção|ções)( medicamentosas?)?)\b"),
    ("armazenamento", r"\b(onde, como e por quanto tempo posso guardar|armazenar|cuidados de armazenamento|prazo de validade)\b"),
    ("posologia_modo_uso", r"\b(posologia|como devo usar|modo de usar|esquecer de usar|dose inicial|dose máxima|esquema posológico)\b"),
    ("reacoes_adversas", r"\b(reaç(ão|ões) adversas?|quais os males|efeitos colaterais)\b"),
    ("superdosagem", r"\b(superdosagem|quantidade maior do que a indicada)\b"),
    ("identificacao", r"\b(identificação do medicamento|composição|apresentaç(ão|ões))\b"),
]

categoria_atual = "geral"
medicamento_atual = None

# Percorre cada chunk para classificar semanticamente seu conteúdo
for chunk in chunks:
    # Reinicia a categoria ao trocar de bula
    med = chunk.metadata.get("medicamento")
    if med != medicamento_atual:
        medicamento_atual = med
        categoria_atual = "geral"

    # Normaliza o texto para facilitar as verificações
    texto = chunk.page_content.lower()

    # Procura todas as categorias correspondentes e sua posição no texto
    encontradas = []
    for categoria, padrao in regras_categorias:
        match = re.search(padrao, texto)
        if match:
            encontradas.append((match.start(), categoria))

    if encontradas:
        # Ordena pela ordem em que aparecem no texto
        encontradas.sort()
        # Se houver contraindicação no trecho, prioriza; caso contrário usa a primeira encontrada
        categorias_no_chunk = [cat for _, cat in encontradas]
        chunk.metadata["categoria"] = "contraindicacao" if "contraindicacao" in categorias_no_chunk else encontradas[0][1]
        # Atualiza a categoria corrente com a última seção iniciada no chunk (para os próximos chunks)
        categoria_atual = encontradas[-1][1]
    else:
        # Chunks de continuação herdam a última categoria identificada na mesma bula
        chunk.metadata["categoria"] = categoria_atual


persist_dir = os.path.join(BASE_DIR, "chroma_bula")
if os.path.exists(persist_dir):
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
else:
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

#cria o retriever -> é um recuperador de dados
retriever = vectorstore.as_retriever(
    search_kwargs = {"k": 8} # vai trazes tres informações que julgue ser parecida com a perguntaa
)

#cria a cadeia de RAG
qa_chain = RetrievalQA.from_chain_type(
    llm = llm,
    chain_type = "stuff",#define como os trechos recuperados pelo retriever são enviados para o LLM.
    #"stuff" (literalmente "enfiar tudo"), o LangChain pega todos os documentos retornados
    #  os 4 chunks definidos em k=4, junta todos eles em um único prompt
    retriever = retriever,
    return_source_documents = True
)



print("Chat sobre Bulas de medicamentos iniciado! (digite 'sair' para encerrar)")

while True:
    pergunta = input("\nVocê: ").strip()
    if pergunta.lower() in ("sair", "exit", "quit"):
        print("Encerrando...")
        break
    if not pergunta:
        continue

    resposta = qa_chain.invoke({"query": pergunta})
    for i, doc in enumerate(resposta["source_documents"], 1):
        print(f"[Fonte {i}] {doc.metadata} -> {doc.page_content[:120]!r}")
        
    print(f"\nAgente: {resposta['result']}")
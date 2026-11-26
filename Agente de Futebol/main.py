import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

caminho_pdf = "Agente de Futebol/documents/Livro_de_Regras_2026_2027_1606947884.pdf"
#vamos carregar o pdf
document = PyPDFLoader(caminho_pdf).load()


#preparação do documento e dividir em chuncks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
)

#O .split_documents() serve para dividir textos longos em pedaços menores (chunks) mantendo os metadados originai
chunk = text_splitter.split_documents(document)

embeddings = OpenAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY"),
    check_embedding_ctx_length=False
)

#criar o banco vetorial
vectorstore = Chroma.from_documents(
    documents=chunk,
    embedding=embeddings,
    persist_directory="./chroma_regras_futebol"
)

#cria o retriever -> é um recuperador de dados
retriever = vectorstore.as_retriever(
    search_type= "similarity",
    search_kwargs = {"k": 3} # vai trazes tres informações que julgue ser parecida com a perguntaa
)

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY")
)

#cria a cadeia de RAG
qa_chain = RetrievalQA.from_chain_type(
    llm = llm,
    chain_type = "stuff",#define como os trechos recuperados pelo retriever são enviados para o LLM.
    #"stuff" (literalmente "enfiar tudo"), o LangChain pega todos os documentos retornados
    #  os 3 chunks definidos em k=3, junta todos eles em um único prompt
    retriever = retriever,
    return_source_documents = True
)

print("Chat sobre Regras de Futebol iniciado! (digite 'sair' para encerrar)")

while True:
    pergunta = input("\nVocê: ").strip()
    if pergunta.lower() in ("sair", "exit", "quit"):
        print("Encerrando...")
        break
    if not pergunta:
        continue

    resposta = qa_chain.invoke({"query": pergunta})
    print(f"\nAgente: {resposta['result']}")
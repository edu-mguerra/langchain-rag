from src.constants import COMANDOS_SAIDA
from src.ingestion import carregar_ou_criar_vectorstore
from src.rag_service import consultar_bulas, criar_llm


def iniciar_chat() -> None:
    vectorstore = carregar_ou_criar_vectorstore()
    llm = criar_llm()
    print("Chat sobre Bulas de medicamentos iniciado! (digite 'sair' para encerrar)")

    while True:
        pergunta = input("\nVocê: ").strip()
        if pergunta.lower() in COMANDOS_SAIDA:
            print("Encerrando...")
            break
        if not pergunta:
            continue

        resposta, filtro = consultar_bulas(vectorstore, llm, pergunta)
        if filtro:
            print(f"[Filtro aplicado] {filtro}")
        for i, doc in enumerate(resposta["source_documents"], 1):
            print(f"[Fonte {i}] {doc.metadata} -> {doc.page_content[:120]!r}")

        print(f"\nAgente: {resposta['result']}")


if __name__ == "__main__":
    iniciar_chat()

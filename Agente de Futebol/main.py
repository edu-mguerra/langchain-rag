from src.constants import COMANDOS_SAIDA
from src.rag_service import consultar_regras, criar_qa_chain


def iniciar_chat() -> None:
    qa_chain = criar_qa_chain()
    print("Chat sobre Regras de Futebol iniciado! (digite 'sair' para encerrar)")

    while True:
        pergunta = input("\nVocê: ").strip()
        if pergunta.lower() in COMANDOS_SAIDA:
            print("Encerrando...")
            break
        if not pergunta:
            continue

        resposta = consultar_regras(qa_chain, pergunta)
        for i, doc in enumerate(resposta["source_documents"], 1):
            pagina = doc.metadata.get("page", "?")
            print(f"[Fonte {i} | página {pagina}] -> {doc.page_content[:120]!r}")

        print(f"\nAgente: {resposta['result']}")


if __name__ == "__main__":
    iniciar_chat()

import json
import time

import streamlit as st
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from src.config import EMBEDDING_MODEL_NAME, LLM_MODEL_NAME, OPENAI_API_BASE
from src.constants import SUGESTOES_INICIAIS, TITULOS_DOCUMENTOS
from src.ingestion import (
    NomicOpenAIEmbeddings,
    carregar_ou_criar_vectorstore,
    criar_embeddings,
)
from src.rag_service import (
    criar_llm,
    gerar_resposta_final,
    recuperar_trechos,
    rerank_documentos,
    serializar_fontes,
)


@st.cache_resource(show_spinner=False)
def obter_clientes_ia() -> tuple[NomicOpenAIEmbeddings, ChatOpenAI]:
    return criar_embeddings(), criar_llm()


@st.cache_resource(show_spinner=False)
def obter_vectorstore() -> Chroma:
    embeddings, _ = obter_clientes_ia()
    return carregar_ou_criar_vectorstore(embeddings=embeddings)


def exibir_etapas_historico(msg: dict) -> None:
    etapas = msg.get("steps")
    if not etapas:
        return
    segundos = msg.get("seconds", 0.0)
    with st.status(
        f"Consulta concluída em {segundos:.1f}s", type="compact", state="complete"
    ):
        for etapa in etapas:
            with st.status(etapa["label"], type="step", state="complete"):
                st.markdown(etapa["detail"])


def exibir_fontes(fontes: list[dict] | None) -> None:
    if not fontes:
        return
    with st.expander("Fontes consultadas", icon=":material/description:"):
        for idx, fonte in enumerate(fontes, 1):
            st.markdown(
                f"**{idx}. {fonte['titulo_documento']}** — Página {fonte['page']} "
                f"(`{fonte['categoria']}` · relevância `{fonte['score']}/10`)"
            )
            st.caption(f"{fonte['trecho']}...")


def limpar_conversa() -> None:
    st.session_state.messages = []


st.set_page_config(
    page_title="Agente de RH — Políticas e procedimentos",
    page_icon=":material/work:",
    layout="wide",
)

st.session_state.setdefault("messages", [])

with st.sidebar:
    st.button(
        "Nova conversa",
        icon=":material/edit_square:",
        width="stretch",
        on_click=limpar_conversa,
        key="btn_nova_conversa",
    )
    with st.container(border=True):
        st.markdown("**:material/folder_managed: Base de conhecimento**")
        for chave, titulo in TITULOS_DOCUMENTOS.items():
            st.caption(f"• {titulo} (`{chave}.pdf`)")

    with st.container(border=True):
        st.markdown("**:material/memory: Modelos locais (LM Studio)**")
        st.caption(f"LLM: `{LLM_MODEL_NAME}`")
        st.caption(f"Embedding: `{EMBEDDING_MODEL_NAME}`")

st.title("Agente de RH — políticas e procedimentos")
st.caption(
    "Assistente RAG com segmentação estrutural, filtro dinâmico de metadados e reranking via LLM local."
)

for mensagem in st.session_state.messages:
    with st.chat_message(mensagem["role"]):
        if mensagem["role"] == "assistant":
            exibir_etapas_historico(mensagem)
        st.markdown(mensagem["content"])
        if mensagem["role"] == "assistant":
            exibir_fontes(mensagem.get("fontes"))

pergunta_usuario = st.chat_input(
    placeholder="Pergunte sobre férias, período aquisitivo, elegibilidade ou regras de home office...",
    submit_mode="disable",
    key="chat_pergunta",
)

if not st.session_state.messages:
    slot_sugestoes = st.empty()
    sugestao_escolhida = slot_sugestoes.pills(
        "Sugestões de perguntas",
        list(SUGESTOES_INICIAIS.keys()),
        label_visibility="collapsed",
        key="pills_sugestoes_iniciais",
    )
    if sugestao_escolhida:
        pergunta_usuario = SUGESTOES_INICIAIS[sugestao_escolhida]
    if pergunta_usuario:
        slot_sugestoes.empty()

if pergunta_usuario:
    st.session_state.messages.append({"role": "user", "content": pergunta_usuario})
    with st.chat_message("user"):
        st.markdown(pergunta_usuario)

    with st.chat_message("assistant"):
        inicio = time.perf_counter()
        etapas_registradas: list[dict] = []
        erro_execucao: Exception | None = None
        resposta_texto = ""
        fontes_serializadas: list[dict] = []

        try:
            with st.status(
                ":shimmer[Consultando políticas de RH...]", type="compact"
            ) as status_geral:
                with st.status(
                    "Recuperando trechos no banco vetorial", type="step"
                ) as step_busca:
                    vectorstore = obter_vectorstore()
                    _, cliente_llm = obter_clientes_ia()
                    trechos_brutos, filtro_usado = recuperar_trechos(
                        vectorstore, pergunta_usuario
                    )
                    resumo_filtro = (
                        f"Filtro aplicado: `{json.dumps(filtro_usado, ensure_ascii=False)}`"
                        if filtro_usado
                        else "Busca global em todos os documentos (sem filtro restritivo)"
                    )
                    detalhe_busca = (
                        f"{len(trechos_brutos)} trechos recuperados ({resumo_filtro})."
                    )
                    step_busca.markdown(detalhe_busca)
                    etapas_registradas.append(
                        {
                            "label": "Recuperação vetorial no ChromaDB",
                            "detail": detalhe_busca,
                        }
                    )

                with st.status(
                    "Reordenando relevância com LLM (reranking)", type="step"
                ) as step_rerank:
                    trechos_rerank = rerank_documentos(
                        pergunta_usuario, trechos_brutos, cliente_llm
                    )
                    notas_str = ", ".join(
                        f"`{doc.metadata.get('documento')} p.{doc.metadata.get('page')}` ({nota:.1f}/10)"
                        for doc, nota in trechos_rerank
                    )
                    detalhe_rerank = f"Top {len(trechos_rerank)} trechos selecionados: {notas_str}."
                    step_rerank.markdown(detalhe_rerank)
                    etapas_registradas.append(
                        {
                            "label": "Reranking semântico via LLM",
                            "detail": detalhe_rerank,
                        }
                    )

                with st.status(
                    "Gerando resposta fundamentada", type="step"
                ) as step_resposta:
                    resposta_texto = gerar_resposta_final(
                        pergunta_usuario, trechos_rerank, cliente_llm
                    )
                    fontes_serializadas = serializar_fontes(trechos_rerank)
                    detalhe_geracao = "Resposta sintetizada com citação explícita do documento de origem."
                    step_resposta.markdown(detalhe_geracao)
                    etapas_registradas.append(
                        {
                            "label": "Síntese da resposta final",
                            "detail": detalhe_geracao,
                        }
                    )

                duracao = time.perf_counter() - inicio
                status_geral.update(
                    label=f"Consulta concluída em {duracao:.1f}s", state="complete"
                )
        except Exception as exc:
            erro_execucao = exc

        if erro_execucao is not None:
            st.error(
                f"Verifique se o LM Studio está ativo em `{OPENAI_API_BASE}` com os modelos `{EMBEDDING_MODEL_NAME}` e `{LLM_MODEL_NAME}` carregados.\n\nDetalhe técnico: `{erro_execucao}`",
                title="Não foi possível concluir a consulta ao servidor local de IA",
                icon=":material/error:",
            )
        else:
            st.markdown(resposta_texto)
            exibir_fontes(fontes_serializadas)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": resposta_texto,
                    "fontes": fontes_serializadas,
                    "steps": etapas_registradas,
                    "seconds": round(duracao, 1),
                }
            )

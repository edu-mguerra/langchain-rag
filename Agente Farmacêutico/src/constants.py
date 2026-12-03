import os
import re

from src.config import BASE_DIR

CAMINHOS_BULA = [
    os.path.join(BASE_DIR, "documents", "bula-mounjaro.pdf"),
    os.path.join(BASE_DIR, "documents", "Dipirona-Bula.pdf"),
]

COMANDOS_SAIDA = ("sair", "exit", "quit")

# Padrões de início de seção estrutural da bula (títulos numerados da ANVISA e subseções principais)
PADROES_SECAO = [
    (
        "identificacao",
        re.compile(
            r"^(?:I\s*[-–]\s*IDENTIFICA[ÇC][ÃA]O\s+DO\s+MEDICAMENTO|APRESENTA[ÇC][ÕO]ES|COMPOSI[ÇC][ÃA]O)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "indicacao",
        re.compile(
            r"^1\.\s*PARA\s+QUE\s+ESTE\s+MEDICAMENTO\s+[ÉE]\s+INDICADO\??",
            re.IGNORECASE,
        ),
    ),
    (
        "como_funciona",
        re.compile(
            r"^2\.\s*COMO\s+ESTE\s+MEDICAMENTO\s+FUNCIONA\??",
            re.IGNORECASE,
        ),
    ),
    (
        "contraindicacao",
        re.compile(
            r"^3\.\s*QUANDO\s+N[ÃA]O\s+DEVO\s+USAR\s+ESTE\s+MEDICAMENTO\??",
            re.IGNORECASE,
        ),
    ),
    (
        "advertencias_precaucoes",
        re.compile(
            r"^4\.\s*O\s+QUE\s+DEVO\s+SABER\s+ANTES\s+DE\s+USAR\s+ESTE\s+MEDICAMENTO\??",
            re.IGNORECASE,
        ),
    ),
    (
        "interacoes",
        re.compile(r"^Intera[çc][õo]es\s+medicamentosas\b", re.IGNORECASE),
    ),
    (
        "armazenamento",
        re.compile(
            r"^5\.\s*ONDE,\s*COMO\s+E\s+POR\s+QUANTO\s+TEMPO\s+POSSO\s+GUARDAR\s+ESTE\s+MEDICAMENTO\??",
            re.IGNORECASE,
        ),
    ),
    (
        "posologia_modo_uso",
        re.compile(
            r"^(?:6\.\s*COMO\s+DEVO\s+USAR\s+ESTE\s+MEDICAMENTO\??|7\.\s*O\s+QUE\s+DEVO\s+FAZER\s+QUANDO\s+EU\s+ME\s+ESQUECER\s+DE\s+USAR\s+ESTE\s+MEDICAMENTO\??)",
            re.IGNORECASE,
        ),
    ),
    (
        "reacoes_adversas",
        re.compile(
            r"^8\.\s*QUAIS\s+OS\s+MALES\s+QUE\s+ESTE\s+MEDICAMENTO\s+PODE\s+ME\s+CAUSAR\??",
            re.IGNORECASE,
        ),
    ),
    (
        "superdosagem",
        re.compile(
            r"^9\.\s*O\s+QUE\s+FAZER\s+SE\s+ALGU[ÉE]M\s+USAR\s+UMA\s+QUANTIDADE\s+MAIOR\s+DO\s+QUE\s+A\s+INDICADA\s+DESTE\s+MEDICAMENTO\??",
            re.IGNORECASE,
        ),
    ),
    (
        "dizeres_legais",
        re.compile(r"^(?:III\s*[-–]\s*)?DIZERES\s+LEGAIS\b", re.IGNORECASE),
    ),
]

PADRAO_HISTORICO = re.compile(
    r"Hist[óo]rico\s+de\s+altera[çc][ãa]o\s+para\s+a\s+bula|Dados\s+da\s+submiss[ãa]o\s+eletr[ôo]nica",
    re.IGNORECASE,
)

ALIASES_MEDICAMENTOS = {
    "bula-mounjaro": ["mounjaro", "tirzepatida"],
    "Dipirona-Bula": ["dipirona"],
}

KEYWORDS_CATEGORIAS = {
    "contraindicacao": [
        "contraindic",
        "nao devo usar",
        "nao pode usar",
        "quem nao pode",
    ],
    "indicacao": ["para que serve", "para que e indicado", "indicacao", "indicacoes"],
    "como_funciona": [
        "como funciona",
        "mecanismo de acao",
        "inicio de acao",
        "tempo de acao",
    ],
    "posologia_modo_uso": [
        "como usar",
        "como devo usar",
        "posologia",
        "dosagem",
        "dose",
        "como tomar",
        "esquecer de usar",
        "esqueci",
    ],
    "reacoes_adversas": [
        "reacao adversa",
        "reacoes adversas",
        "efeito colateral",
        "efeitos colaterais",
        "quais os males",
    ],
    "armazenamento": [
        "como guardar",
        "onde guardar",
        "armazenar",
        "armazenamento",
        "geladeira",
        "validade",
    ],
    "superdosagem": ["superdosagem", "overdose", "quantidade maior", "dose maior"],
    "interacoes": [
        "interacao medicamentosa",
        "interacoes medicamentosas",
        "outros medicamentos",
    ],
    "identificacao": ["composicao", "excipientes", "apresentacoes", "apresentacao"],
    "advertencias_precaucoes": [
        "advertencia",
        "precaucao",
        "precaucoes",
        "gravidez",
        "gestante",
        "amamentacao",
        "lactacao",
        "antes de usar",
    ],
}

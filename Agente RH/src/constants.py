import os
import re

from src.config import BASE_DIR

CAMINHOS_DOCUMENTOS = [
    os.path.join(BASE_DIR, "documents", "Férias.pdf"),
    os.path.join(BASE_DIR, "documents", "PolíticadeHomeOffice.pdf"),
]

TITULOS_DOCUMENTOS = {
    "Férias": "Manual de Procedimentos — Férias",
    "PolíticadeHomeOffice": "Política Interna de Home Office",
}

ALIASES_DOCUMENTOS = {
    "Férias": [
        "ferias",
        "periodo aquisitivo",
        "reprogramacao",
        "abono",
        "indenizacao de ferias",
        "interrupcao de ferias",
        "siape",
        "sigepe",
        "ferias web",
        "servidor",
    ],
    "PolíticadeHomeOffice": [
        "home office",
        "homeoffice",
        "teletrabalho",
        "trabalho remoto",
        "hibrido",
        "desk4me",
        "checkin",
        "check in",
        "vpn",
        "equipamento",
        "horas extras",
    ],
}

# Padrões estruturais das seções numeradas dos documentos de RH
PADROES_SECAO = [
    (
        "modalidades_elegibilidade",
        re.compile(
            r"^(?:2(?:\.[12])?\.?\s*(?:MODALIDADE|Home\s+Office)|3(?:\.[12])?\.?\s*(?:ELEGIBILIDADE|S[ãa]o\s+eleg[íi]veis|N[ãa]o\s+s[ãa]o\s+eleg[íi]veis))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jornada_ponto",
        re.compile(r"^6\.?\s*JORNADA\s+DE\s+TRABALHO\b", re.IGNORECASE),
    ),
    (
        "equipamentos_seguranca_dados",
        re.compile(
            r"^(?:7\.?\s*EQUIPAMENTOS|8\.?\s*DA\s+SEGURAN[ÇC]A\s+DE\s+INFORMA[ÇC][ÃA]O|9\.?\s*DA\s+CONFIDENCIALIDADE|10\.?\s*DA\s+PROTE[ÇC][ÃA]O\s+DE\s+DADOS)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "responsabilidades",
        re.compile(
            r"^11(?:\.[123])?\.?\s*(?:RESPONSABILIDADES|Gestores|Colaboradores|Gente\s+e\s+Gest[ãa]o)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "conceito_periodo_aquisitivo",
        re.compile(
            r"^1(?:\.[12])?\.?\s*(?:CONCEITO|Per[íi]odo\s+Aquisitivo|Atividades\s+espec[íi]ficas)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "programacao_reprogramacao",
        re.compile(
            r"^(?:1\.[34]\.?\s*(?:Programa[çc][ãa]o|Reprograma[çc][ãa]o)|2\.[12]\.?\s*(?:Programa[çc][ãa]o|Reprograma[çc][ãa]o))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "acumulo_interrupcao_indenizacao",
        re.compile(
            r"^(?:1\.[567]\.?\s*(?:Ac[úu]mulo|Interrup[çc][ãa]o|Indeniza[çc][ãa]o)|2\.3\.?\s*Interrup[çc][ãa]o)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "procedimentos_sistemas",
        re.compile(
            r"^(?:4(?:\.[12])?\.?\s*PROCEDIMENTOS?|5\.?\s*APLICATIVO\s+DE\s+CHECKIN)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "base_legal_documentacao",
        re.compile(
            r"^(?:2\.?\s*DOCUMENTA[ÇC][ÃA]O\s+NECESS[ÁA]RIA|3(?:\.[12])?\.?\s*(?:BASE\s+LEGAL|Legisla[çc][ãa]o)|6\.?\s*ANEXOS?|ANEXOS?|REFER[ÊE]NCIAS)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disposicoes_gerais",
        re.compile(
            r"^(?:DISPOSI[ÇC][ÕO]ES\s+GERAIS|1\.?\s*OBJETIVO(?:\s+GERAL)?|2\.?\s*OBJETIVOS\s+ESPEC[ÍI]FICOS|3\.?\s*APLICA[ÇC][ÃA]O|4\.?\s*[ÁA]REA\s+RESPONS[ÁA]VEL|5\.?\s*ASPECTOS\s+GERAIS|6(?:\.1)?\.?\s*(?:SIGLAS|Constam\s+deste\s+Manual)|13\.?\s*VIG[ÊE]NCIA)\b",
            re.IGNORECASE,
        ),
    ),
]

PADRAO_SUMARIO = re.compile(r"^\s*SUM[ÁA]RIO\s*$", re.IGNORECASE | re.MULTILINE)

KEYWORDS_CATEGORIAS = {
    "modalidades_elegibilidade": [
        "elegivel",
        "elegiveis",
        "elegibilidade",
        "quem pode",
        "quem nao pode",
        "modalidade",
        "hibrido",
        "integral",
    ],
    "jornada_ponto": [
        "jornada",
        "ponto",
        "hora extra",
        "horas extras",
        "final de semana",
        "finais de semana",
        "horario",
    ],
    "equipamentos_seguranca_dados": [
        "equipamento",
        "computador",
        "notebook",
        "senha",
        "senhas",
        "software",
        "seguranca",
        "confidencialidade",
        "sigilo",
        "dados pessoais",
        "lgpd",
    ],
    "responsabilidades": [
        "responsabilidade",
        "deveres",
        "papel do gestor",
        "obrigacao",
    ],
    "conceito_periodo_aquisitivo": [
        "periodo aquisitivo",
        "conceito de ferias",
        "direito a ferias",
        "12 meses",
    ],
    "programacao_reprogramacao": [
        "reprogramar",
        "reprogramacao",
        "marcar ferias",
        "marcacao",
        "alterar ferias",
        "parcelar",
        "parcelamento",
    ],
    "acumulo_interrupcao_indenizacao": [
        "acumular ferias",
        "acumulo",
        "interromper",
        "interrupcao",
        "indenizacao",
        "indenizar",
    ],
    "procedimentos_sistemas": [
        "ferias web",
        "siape",
        "desk4me",
        "checkin",
        "check in",
        "passo a passo",
    ],
    "base_legal_documentacao": [
        "base legal",
        "legislacao",
        "lei",
        "documentacao necessaria",
    ],
}

SUGESTOES_INICIAIS = {
    ":material/home_work: O que é proibido no home office?": "O que não posso fazer no regime de home office?",
    ":material/badge: Quem pode aderir ao home office?": "Quais colaboradores são elegíveis e quais não são elegíveis ao home office?",
    ":material/beach_access: Acúmulo e interrupção de férias": "Em quais situações as férias podem ser acumuladas ou interrompidas?",
    ":material/calendar_month: Reprogramação de férias": "Como funciona o procedimento e o prazo para reprogramação de férias?",
}

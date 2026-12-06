"""
orientations.py
Mapeia cada categoria diagnóstica prevista para um texto de orientação
clínica GERAL — sempre enquadrado como sugestão de apoio à decisão para
o especialista revisar, nunca como diagnóstico ou prescrição fechada.
Este dicionário é editável: o especialista pode ajustar os textos
conforme o protocolo da própria clínica.
"""

ORIENTATIONS = {
    "arritmia_sinusal": (
        "Arritmia sinusal detectada — geralmente fisiológica em cães, "
        "especialmente associada ao tônus vagal e ao ciclo respiratório. "
        "Sugere-se correlacionar com a frequência respiratória e, se "
        "houver dúvida clínica, considerar registro de ECG mais longo "
        "(Holter) para confirmar o padrão."
    ),
    "marcapasso_migratorio": (
        "Marcapasso migratório sugerido pela morfologia variável da onda P. "
        "Costuma acompanhar a arritmia sinusal e não é, isoladamente, "
        "indicativo de doença. Recomenda-se revisão da morfologia de P em "
        "múltiplas derivações antes de decidir se é achado incidental."
    ),
    "bloqueio_av": (
        "Padrão sugestivo de bloqueio atrioventricular — recomenda-se "
        "revisão cuidadosa do intervalo PR ao longo do traçado e "
        "correlação clínica (síncope, intolerância a exercício). Considerar "
        "encaminhamento para avaliação cardiológica especializada."
    ),
    "desvio_eixo_esquerda": (
        "Eixo elétrico sugerindo desvio para a esquerda — pode estar "
        "associado a hipertrofia ventricular esquerda ou alterações de "
        "condução. Sugere-se correlação com ecocardiografia se ainda não "
        "realizada."
    ),
    "desvio_eixo_direita": (
        "Eixo elétrico sugerindo desvio para a direita — considerar "
        "avaliação de hipertensão pulmonar ou sobrecarga do ventrículo "
        "direito, sobretudo em pacientes com sinais respiratórios."
    ),
    "ritmo_sinusal_normal": (
        "Traçado dentro do padrão esperado para ritmo sinusal normal na "
        "espécie/porte avaliados. Nenhuma orientação adicional sugerida "
        "além do acompanhamento de rotina."
    ),
    "parada_sinusal": (
        "Possível pausa sinusal identificada — recomenda-se revisão manual "
        "cuidadosa do trecho correspondente e, se confirmada, avaliação de "
        "causas (tônus vagal excessivo, doença do nó sinusal)."
    ),
    "marcapasso": (
        "Referência a atividade de marcapasso (nativo ou artificial) no "
        "traçado — confirmar manualmente o contexto clínico do paciente."
    ),
    "achado_pouco_frequente": (
        "O modelo identificou um padrão fora do comportamento típico do "
        "conjunto de treinamento (categoria rara, com poucas amostras "
        "históricas). Isso é apenas um sinalizador — recomenda-se revisão "
        "manual completa do traçado por não haver dados suficientes para "
        "uma sugestão específica confiável."
    ),
}

DISCLAIMER = (
    "As orientações abaixo são sugestões geradas por um modelo estatístico "
    "treinado em um conjunto pequeno de exames (253 registros). Elas servem "
    "como apoio à decisão e NÃO substituem a avaliação clínica do "
    "especialista responsável pelo paciente."
)


def get_orientation(category: str) -> str:
    return ORIENTATIONS.get(
        category,
        "Categoria sem texto de orientação cadastrado — revisar manualmente.",
    )

"""
categorize.py
Extrai categorias diagnósticas tokenizadas a partir do texto de conclusão
do laudo. Portado de extracaov2.py (`categorize_diagnosis`) — a mesma
lógica usada para gerar a coluna `categoria` do dataset original, para
que novos exames adicionados fiquem no mesmo esquema de rótulos.
"""


def categorize_diagnosis(conclusao_text: str) -> str:
    if not conclusao_text or conclusao_text in ("N/A", "Não Identificado"):
        return "nao_determinado"

    text = conclusao_text.lower()
    cats = []

    if "arritmia sinusal" in text:
        cats.append("arritmia_sinusal")
    elif "ritmo sinusal" in text:
        cats.append("ritmo_sinusal_normal")

    if "fibrilação atrial" in text or "fibrilacao atrial" in text:
        cats.append("fibrilacao_atrial")
    elif "fibrilação" in text or "fibrilacao" in text:
        cats.append("fibrilacao_ventricular")

    if "flutter atrial" in text:
        cats.append("flutter_atrial")
    elif "flutter" in text:
        cats.append("flutter")

    if "taquicardia" in text:
        if any(x in text for x in ["supraventricular", "atrial", "juncional"]):
            cats.append("taquicardia_supraventricular")
        elif "ventricular" in text:
            cats.append("taquicardia_ventricular")
        else:
            cats.append("taquicardia")

    if "bradicardia" in text:
        cats.append("bradicardia")

    if "marcapasso migratório" in text or "marcapasso migratorio" in text:
        cats.append("marcapasso_migratorio")
    elif "marcapasso" in text:
        cats.append("marcapasso")

    if "parada sinusal" in text:
        cats.append("parada_sinusal")
    if "bloqueio" in text:
        if any(x in text for x in ["av ", "atrioventricular", "a-v"]):
            grade = ("1" if "primeiro" in text or "1°" in text or "grau i" in text else
                     "2" if "segundo" in text or "2°" in text or "grau ii" in text else
                     "3" if "terceiro" in text or "3°" in text or "grau iii" in text else "")
            cats.append(f'bloqueio_av{"_g" + grade if grade else ""}')
        elif "ramo" in text:
            lado = "_esquerdo" if "esquerdo" in text else "_direito" if "direito" in text else ""
            cats.append(f"bloqueio_ramo{lado}")
        else:
            cats.append("bloqueio")

    if "desvio" in text and "eixo" in text:
        if "esquerda" in text or "esquerdo" in text:
            cats.append("desvio_eixo_esquerda")
        elif "direita" in text or "direito" in text:
            cats.append("desvio_eixo_direita")
        else:
            cats.append("desvio_eixo")

    if "intraventricular" in text:
        cats.append("disturbio_conducao_intraventricular")

    if "infradesnível" in text or "infradesnivelamento" in text:
        cats.append("infradesnivelamento_st")
    if "supradesnível" in text or "supradesnivelamento" in text:
        cats.append("supradesnivelamento_st")
    if "onda t" in text and any(x in text for x in ["negativa", "invertida", "achatada"]):
        cats.append("alteracao_onda_t")

    if not cats:
        cats.append("normal" if "normalidade" in text else "nao_classificado")

    return "|".join(sorted(set(cats)))

"""
data_quality.py
Checagens de qualidade do dataset que não têm a ver com features/modelo,
mas com a integridade dos próprios dados.

IMPORTANTE — limitação desta detecção:
O dataset NÃO tem um identificador de animal/paciente — o campo `ID` é um
hash do PDF do laudo, ou seja, identifica o EXAME, não o animal. Se o
mesmo cão ou gato fez ECG em datas diferentes, os dois exames têm IDs
diferentes e nada no dataset liga um ao outro. Isso é um problema
metodológico real: se dois exames do mesmo animal caírem um em treino e
outro em teste na validação cruzada, a métrica fica otimista (o modelo
"reconhece" o paciente, não o padrão clínico).

Sem um identificador real, a função abaixo só pode ESTIMAR candidatos a
"mesmo animal" comparando o perfil clínico estruturado (espécie, sexo,
peso, idade, FC, eixo, durações) dentro de uma tolerância pequena — é uma
heurística, não uma prova. Trate os pares sinalizados como "revisar
manualmente", não como certeza. Se o dataset ganhar uma coluna de
identificação do animal (ex: `animal_id`), use-a: `train_multilabel`
já aceita um parâmetro `groups` para isso.
"""
import pandas as pd

# Tolerâncias usadas para considerar dois exames "parecidos o suficiente
# para serem o mesmo animal" — escolhidas para serem estritas (preferimos
# deixar passar um par parecido por acaso a inundar a revisão manual com
# falsos positivos).
TOLERANCIAS = {
    "peso_kg_num": 0.5,       # kg
    "fc_min_bpm_num": 5.0,    # bpm
    "fc_media_bpm_num": 5.0,  # bpm
    "fc_max_bpm_num": 5.0,    # bpm
    "eixo_qrs_num": 5.0,      # graus
    "duracao_qrs_ms_num": 3.0,  # ms
}
IDADE_TOL_ANOS = 0.3


def find_possible_duplicate_animals(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna um DataFrame com pares de exames (ID_A, ID_B) cujo perfil
    clínico estruturado é quase idêntico — candidatos a serem o mesmo
    animal em exames diferentes. Veja a limitação no docstring do módulo."""
    campos_disponiveis = [c for c in TOLERANCIAS if c in df.columns]
    precisa_tambem = ["especie", "sexo", "idade_anos"] + campos_disponiveis
    faltando = [c for c in precisa_tambem if c not in df.columns]
    if faltando or df.empty:
        return pd.DataFrame(columns=["ID_A", "ID_B", "especie", "sexo", "campos_coincidentes"])

    pares = []
    registros = df[["ID", "especie", "sexo", "idade_anos"] + campos_disponiveis].to_dict("records")
    n = len(registros)
    for i in range(n):
        a = registros[i]
        for j in range(i + 1, n):
            b = registros[j]
            if a["especie"] != b["especie"] or a["sexo"] != b["sexo"]:
                continue
            idade_a, idade_b = a.get("idade_anos"), b.get("idade_anos")
            if pd.isna(idade_a) or pd.isna(idade_b) or abs(idade_a - idade_b) > IDADE_TOL_ANOS:
                continue
            coincide = True
            campos_ok = []
            for campo, tol in TOLERANCIAS.items():
                if campo not in campos_disponiveis:
                    continue
                va, vb = a.get(campo), b.get(campo)
                if pd.isna(va) or pd.isna(vb):
                    continue  # campo ausente não impede, mas também não conta como evidência
                if abs(va - vb) > tol:
                    coincide = False
                    break
                campos_ok.append(campo)
            if coincide and len(campos_ok) >= 2:  # exige pelo menos 2 medidas batendo, não só idade/espécie/sexo
                pares.append({
                    "ID_A": a["ID"], "ID_B": b["ID"],
                    "especie": a["especie"], "sexo": a["sexo"],
                    "campos_coincidentes": ", ".join(campos_ok),
                })

    return pd.DataFrame(pares, columns=["ID_A", "ID_B", "especie", "sexo", "campos_coincidentes"])

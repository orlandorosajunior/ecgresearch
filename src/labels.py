"""
labels.py
Estratégia de rótulos em três níveis, de acordo com a quantidade de
amostras disponíveis por categoria diagnóstica — necessária porque o
dataset é pequeno (253 exames) e fortemente desbalanceado.

Nível 1 (>= TIER1_MIN amostras): rótulo binário individual, o modelo
    aprende a prever essa categoria especificamente.
Nível 2 (TIER2_MIN..TIER1_MIN-1 amostras): agrupadas em um rótulo coletivo
    "achado_pouco_frequente" — o modelo sinaliza que algo incomum foi
    detectado, mas não tenta distinguir qual, por falta de dados.
Nível 3 (< TIER2_MIN amostras): excluídas do treinamento. Aparecem apenas
    como nota informativa na interface ("dado insuficiente para modelar").
"""
import pandas as pd

TIER1_MIN = 10
TIER2_MIN = 3
GROUPED_LABEL = "achado_pouco_frequente"


def categorize_labels(df: pd.DataFrame):
    counts = df["categoria_lista"].explode().value_counts()
    tier1 = counts[counts >= TIER1_MIN].index.tolist()
    tier2 = counts[(counts >= TIER2_MIN) & (counts < TIER1_MIN)].index.tolist()
    tier3 = counts[counts < TIER2_MIN].index.tolist()
    return tier1, tier2, tier3, counts


def build_label_matrix(df: pd.DataFrame, tier1: list) -> pd.DataFrame:
    """Matriz binária multi-rótulo: uma coluna por categoria de nível 1 +
    uma coluna agregada para achados de nível 2."""
    y = pd.DataFrame(index=df["ID"])
    for cat in tier1:
        y[cat] = df.set_index("ID")["categoria_lista"].apply(lambda lst: int(cat in lst))

    tier2_cats = set()
    # tier2 é passado externamente via categorize_labels; aqui reconstruímos
    # a partir da diferença entre todas as categorias e tier1/tier3 seria
    # redundante — melhor: quem chama build_label_matrix já filtra.
    return y


def build_grouped_flag(df: pd.DataFrame, tier2: list) -> pd.Series:
    tier2_set = set(tier2)
    return df.set_index("ID")["categoria_lista"].apply(
        lambda lst: int(len(set(lst) & tier2_set) > 0)
    ).rename(GROUPED_LABEL)

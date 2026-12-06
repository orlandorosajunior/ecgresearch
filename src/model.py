"""
model.py
Treina um classificador multi-rótulo (um RandomForest balanceado por rótulo)
e reporta métricas por categoria — essencial aqui porque algumas categorias
têm poucas amostras e a métrica global esconderia isso.

Correções incorporadas após revisão do artigo (inconsistências apontadas):
  - O imputer usado para AVALIAR em validação cruzada agora é reajustado a
    cada fold (dentro de um Pipeline), em vez de ser ajustado uma vez no
    dataset inteiro antes do CV. Antes, a mediana usada para imputar um
    fold de teste já "via" os valores desse mesmo fold (pequeno vazamento
    de dados). O imputer salvo/usado em produção (`imputer` retornado)
    continua ajustado no dataset inteiro — isso está correto, não é
    vazamento, pois não há "futuro" a proteger na hora de implantar.
  - Métricas por rótulo agora incluem sensibilidade (recall), especificidade,
    F1, AUC-PR (a métrica certa para rótulo raro, em vez de só precisão/
    recall no limiar 0.5) e o número de positivos — além de um macro-F1
    agregando todos os rótulos (chave especial "__macro_f1__").
  - `groups` (opcional): quando fornecido um identificador de paciente/
    animal alinhado a X/Y, troca StratifiedKFold por StratifiedGroupKFold,
    evitando que o mesmo animal apareça em treino E teste no mesmo fold.
    O dataset atual não tem esse identificador (ID = hash do PDF, um por
    EXAME, não por animal) — isto é preparado para o dia em que um
    `animal_id` existir; veja `src/data_quality.py` para uma detecção
    heurística de possíveis exames repetidos do mesmo animal.
  - `species` (opcional): quando fornecida (Series alinhada a X/Y com a
    espécie de cada exame), cada rótulo também reporta recall/F1 por
    espécie separadamente — importante porque os gatos (n pequeno) não
    devem ser confundidos com o desempenho geral, dominado pelos cães.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, precision_recall_curve

try:
    from sklearn.model_selection import StratifiedGroupKFold
    _TEM_STRATIFIED_GROUP_KFOLD = True
except ImportError:  # scikit-learn antigo
    _TEM_STRATIFIED_GROUP_KFOLD = False

MIN_SAMPLES_FOR_CV = 10  # abaixo disso, validação cruzada não é confiável
MACRO_F1_KEY = "__macro_f1__"


def _metricas_binarias(y_true, y_pred, y_proba):
    """Sensibilidade (recall), especificidade, F1 (no limiar 0.5) e AUC-PR
    (sobre a probabilidade contínua — a métrica preferida para rótulo
    raro, porque não depende de um limiar fixo)."""
    precisao = precision_score(y_true, y_pred, zero_division=0)
    sensibilidade = recall_score(y_true, y_pred, zero_division=0)
    especificidade = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc_pr = average_precision_score(y_true, y_proba)
    except ValueError:
        auc_pr = np.nan
    return precisao, sensibilidade, especificidade, f1, auc_pr


LIMIAR_MIN, LIMIAR_MAX, LIMIAR_PADRAO = 0.05, 0.9, 0.3


def _limiar_otimo(y_true, y_proba):
    """Limiar que maximiza o F1 nas previsões fora-da-amostra da validação
    cruzada, limitado a [0.05, 0.9]. Cada categoria tem a sua escala de
    probabilidade (RF balanceado, não calibrado), então o corte é por rótulo."""
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    if len(thr) == 0:
        return LIMIAR_PADRAO
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) != 0)
    return float(np.clip(thr[int(np.argmax(f1[:-1]))], LIMIAR_MIN, LIMIAR_MAX))


def train_multilabel(X: pd.DataFrame, Y: pd.DataFrame, n_splits: int = 5, random_state: int = 42,
                      groups=None, species=None, progress=None):
    """Treina um RandomForestClassifier por rótulo (estratégia binary
    relevance) e devolve os modelos treinados + métricas de validação
    cruzada por rótulo. Veja o docstring do módulo para `groups`/`species`."""
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

    species_arr = None
    if species is not None:
        species_arr = pd.Series(species).reindex(X.index).to_numpy()

    groups_arr = None
    if groups is not None:
        groups_arr = pd.Series(groups).reindex(X.index).to_numpy()

    models = {}
    metrics = {}
    f1_validos = []

    for i_label, label in enumerate(Y.columns):
        if progress:
            progress(i_label, len(Y.columns))
        y = Y[label]
        y_arr = y.to_numpy()
        n_pos = int(y.sum())
        clf = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", max_depth=6,
            random_state=random_state, min_samples_leaf=2,
        )

        if n_pos < 2 or n_pos > len(y) - 2:
            # sem variação suficiente para validar — treina no dataset todo
            clf.fit(X_imp, y)
            models[label] = clf
            metrics[label] = {
                "n_positivos": n_pos, "precisao": np.nan, "sensibilidade": np.nan,
                "especificidade": np.nan, "f1": np.nan, "auc_pr": np.nan,
                "limiar": LIMIAR_PADRAO,
                "aviso": "amostras insuficientes para validação cruzada",
            }
            continue

        n_splits_eff = min(n_splits, n_pos, len(y) - n_pos)
        n_splits_eff = max(n_splits_eff, 2)

        if groups_arr is not None and _TEM_STRATIFIED_GROUP_KFOLD:
            cv = StratifiedGroupKFold(n_splits=n_splits_eff, shuffle=True, random_state=random_state)
            splits = cv.split(X_imp, y_arr, groups=groups_arr)
        elif groups_arr is not None:
            cv = GroupKFold(n_splits=n_splits_eff)
            splits = cv.split(X_imp, y_arr, groups=groups_arr)
        else:
            cv = StratifiedKFold(n_splits=n_splits_eff, shuffle=True, random_state=random_state)
            splits = cv.split(X_imp, y_arr)

        # Avaliação fora-da-amostra manual, com o IMPUTER DENTRO do fold
        # (Pipeline refeito a cada fold) -- em vez de usar X_imp (ajustado
        # no dataset inteiro) diretamente no CV, o que vazaria a mediana
        # dos folds de teste para dentro do treino.
        idx_testados, y_true_testado, proba_testado = [], [], []
        for idx_tr, idx_te in splits:
            pipeline_fold = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", clone(clf)),
            ])
            pipeline_fold.fit(X.iloc[idx_tr], y.iloc[idx_tr])
            proba = pipeline_fold.predict_proba(X.iloc[idx_te])
            proba1 = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(idx_te))
            idx_testados.extend(idx_te)
            y_true_testado.extend(y.iloc[idx_te].to_numpy())
            proba_testado.extend(proba1)

        y_true_testado = np.array(y_true_testado)
        proba_testado = np.array(proba_testado)
        y_pred_testado = (proba_testado >= 0.5).astype(int)

        precisao, sensibilidade, especificidade, f1, auc_pr = _metricas_binarias(
            y_true_testado, y_pred_testado, proba_testado
        )

        metrics[label] = {
            "n_positivos": n_pos,
            "precisao": precisao,
            "sensibilidade": sensibilidade,
            "especificidade": especificidade,
            "f1": f1,
            "auc_pr": auc_pr,
            "limiar": _limiar_otimo(y_true_testado, proba_testado),
            "aviso": None if n_pos >= MIN_SAMPLES_FOR_CV else "amostra pequena — métrica pouco estável",
        }
        if not np.isnan(f1):
            f1_validos.append(f1)

        if species_arr is not None:
            especie_testada = species_arr[idx_testados]
            por_especie = {}
            for especie_val in pd.unique(species_arr[~pd.isna(species_arr)]):
                mask = especie_testada == especie_val
                n_pos_especie = int(y_true_testado[mask].sum()) if mask.any() else 0
                if mask.sum() < 2 or n_pos_especie == 0:
                    por_especie[str(especie_val)] = {
                        "n_exames": int(mask.sum()), "n_positivos": n_pos_especie,
                        "sensibilidade": np.nan, "f1": np.nan,
                        "aviso": "dados insuficientes para métrica por espécie",
                    }
                    continue
                por_especie[str(especie_val)] = {
                    "n_exames": int(mask.sum()),
                    "n_positivos": n_pos_especie,
                    "sensibilidade": recall_score(y_true_testado[mask], y_pred_testado[mask], zero_division=0),
                    "f1": f1_score(y_true_testado[mask], y_pred_testado[mask], zero_division=0),
                    "aviso": None,
                }
            metrics[label]["por_especie"] = por_especie

        clf.fit(X_imp, y)
        models[label] = clf

    if progress:
        progress(len(Y.columns), len(Y.columns))

    metrics[MACRO_F1_KEY] = {
        "n_positivos": np.nan, "precisao": np.nan, "sensibilidade": np.nan,
        "especificidade": np.nan, "f1": float(np.mean(f1_validos)) if f1_validos else np.nan,
        "auc_pr": np.nan,
        "aviso": "macro-F1 — média do F1 entre os rótulos com validação cruzada (não é um rótulo real)",
    }

    return models, metrics, imputer


def predict_multilabel(models: dict, imputer, X_new: pd.DataFrame) -> pd.DataFrame:
    X_imp = pd.DataFrame(imputer.transform(X_new), columns=X_new.columns, index=X_new.index)
    preds = {}
    for label, clf in models.items():
        proba = clf.predict_proba(X_imp)
        # proba pode ter só 1 classe se o rótulo for degenerado
        col = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(X_imp))
        preds[label] = col
    return pd.DataFrame(preds, index=X_new.index)

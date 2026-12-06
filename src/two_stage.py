"""
two_stage.py
Diagnóstico SEM laudo, aproveitando o laudo no treinamento.

Cenário: o médico acabou de fazer o ECG e ainda não tem laudo. Só há o
traçado (sinal) e dados que ele já conhece (espécie, sexo, peso, idade).

Etapa 1 — "medir": regressores aprendem, A PARTIR DO SINAL, as medidas que
  o especialista registrou nos laudos (FC, eixos, QRS, PR, QT). O laudo é
  o gabarito: o aprendizado corrige o viés da delineação automática.
Etapa 2 — "diagnosticar": o classificador multirrótulo usa dados
  demográficos + features do sinal + as medidas ESTIMADAS pela etapa 1.

No treino, a etapa 2 recebe as estimativas fora-da-amostra (out-of-fold)
da etapa 1, e não os valores reais do laudo: assim o classificador vê, no
treino, o mesmo tipo de ruído que verá em produção (usar o valor real no
treino e a estimativa no teste dá um modelo que decepciona na prática).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

MEASURE_COLS = [
    "fc_min_bpm_num", "fc_media_bpm_num", "fc_max_bpm_num",
    "eixo_p_num", "eixo_qrs_num",
    "duracao_qrs_ms_num", "intervalo_pr_ms_num", "intervalo_qt_ms_num",
]
DEMOGRAPHIC_COLS = ["peso_kg_num", "idade_anos", "especie_cao", "sexo_femea"]
MIN_VALID = 20


# medida do laudo <- feature de FC medida direto no traçado (src/heart_rate.py)
FC_DIRETA = {
    "fc_media_bpm_num": "hrv_fc_media",
    "fc_min_bpm_num": "hrv_fc_min",
    "fc_max_bpm_num": "hrv_fc_max",
}


def aplicar_fc_direta(medidas, features, colunas_etapa1=None):
    """Para treinamentos ANTIGOS, cuja etapa 1 não conhecia a FC robusta,
    troca a FC estimada pela FC medida direto no traçado (erro ~8,5 bpm na FC
    média, contra ~30 bpm do detector simples antigo). Para treinamentos
    novos (a etapa 1 já recebe hrv_fc_* como entrada e calibra a medida
    contra o laudo, erro ~5,7 bpm), a regressão é mantida: `colunas_etapa1`
    traz as colunas que a etapa 1 usou, e as medidas cuja feature está nelas
    não são trocadas.

    `medidas`: dict (1 exame) ou DataFrame; `features`: dict/Series (1 exame)
    ou DataFrame com as colunas hrv_fc_*. Devolve (medidas, diretas) onde
    `diretas` é o conjunto de nomes de medida que vieram do traçado."""
    diretas = set()
    usadas = set(colunas_etapa1 or [])
    if isinstance(medidas, dict):
        for med, feat in FC_DIRETA.items():
            if feat in usadas:
                continue
            v = features.get(feat, np.nan) if hasattr(features, "get") else np.nan
            if v is not None and v == v:
                medidas[med] = float(v)
                diretas.add(med)
        return medidas, diretas
    for med, feat in FC_DIRETA.items():
        if feat in features.columns and feat not in usadas:
            v = features[feat].reindex(medidas.index)
            mask = v.notna()
            medidas.loc[mask, med] = v[mask]
            if mask.any():
                diretas.add(med)
    return medidas, diretas


def _make_regressor(random_state=42):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                      random_state=random_state, n_jobs=-1)),
    ])


def train_stage1(X_sig: pd.DataFrame, targets: pd.DataFrame, n_splits=5, random_state=42, progress=None):
    """Treina um regressor por medida. Retorna (modelos, métricas, oof)
    onde oof é um DataFrame com as estimativas fora-da-amostra."""
    models, metrics = {}, {}
    oof = pd.DataFrame(np.nan, index=X_sig.index, columns=MEASURE_COLS)
    for i_col, col in enumerate(MEASURE_COLS):
        if progress:
            progress(i_col, len(MEASURE_COLS))
        y = targets[col].reindex(X_sig.index)
        valid = y.notna().to_numpy()
        n_valid = int(valid.sum())
        if n_valid < MIN_VALID:
            metrics[col] = {"n": n_valid, "mae": np.nan, "mae_baseline": np.nan,
                            "correlacao": np.nan, "aviso": "poucos valores no laudo"}
            continue
        Xv, yv = X_sig[valid], y[valid]
        pred = pd.Series(np.nan, index=yv.index)
        for tr, te in KFold(n_splits, shuffle=True, random_state=random_state).split(Xv):
            reg = _make_regressor(random_state).fit(Xv.iloc[tr], yv.iloc[tr])
            pred.iloc[te] = reg.predict(Xv.iloc[te])
        oof.loc[yv.index, col] = pred
        # linhas sem valor no laudo: estimativa do modelo treinado nas demais
        reg_all = _make_regressor(random_state).fit(Xv, yv)
        if (~valid).any():
            oof.loc[X_sig.index[~valid], col] = reg_all.predict(X_sig[~valid])
        models[col] = reg_all
        mae = float(np.mean(np.abs(pred - yv)))
        mae_base = float(np.mean(np.abs(yv - yv.median())))
        corr = float(pred.corr(yv)) if pred.std() > 0 else np.nan
        metrics[col] = {"n": n_valid, "mae": mae, "mae_baseline": mae_base,
                        "correlacao": corr, "aviso": None}
    if progress:
        progress(len(MEASURE_COLS), len(MEASURE_COLS))
    return models, metrics, oof


def predict_stage1(models: dict, X_sig_new: pd.DataFrame) -> dict:
    """Estima as medidas do laudo para um exame novo (1 linha)."""
    return {col: float(reg.predict(X_sig_new)[0]) for col, reg in models.items()}

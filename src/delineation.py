"""
delineation.py
Delineação de onda P/QRS/T por batimento, usando neurokit2. Isso vai além
da detecção simples de picos R (usada em features.py/signal_features):
aqui identificamos o início e fim de cada onda P, do complexo QRS e da
onda T em CADA batimento, permitindo calcular durações e intervalos
reais por batimento (não só a partir do laudo).

IMPORTANTE — limitações:
- O neurokit2 foi desenhado para ECG humano; frequências cardíacas de
  cães/gatos são bem mais altas, então parte dos batimentos pode não ser
  delineada com sucesso (a função já retorna NaN nesses casos — tratamos
  isso normalmente, sem tentar forçar um valor).
- Resultados de delineação são heurísticos como qualquer processamento
  de sinal — trate como apoio à leitura, não como medida de laudo.
"""
import numpy as np
import pandas as pd

LEAD_FOR_DELINEATION = "D2"  # derivação mais completa/limpa (tiras longas)


def _interpolate_nans(sig: np.ndarray) -> np.ndarray:
    idx = np.arange(len(sig))
    good = ~np.isnan(sig)
    if good.sum() < 20:
        return None
    return np.interp(idx, idx[good], sig[good])


def delineate_signal(sig_1d: np.ndarray, sr_hz: float):
    """Roda a limpeza + detecção de picos R + delineação P/QRS/T do
    neurokit2 sobre um sinal 1D (uma derivação). Retorna (signals_df,
    info_dict) ou (None, None) se o sinal for curto/ruim demais."""
    import neurokit2 as nk

    clean = _interpolate_nans(sig_1d)
    if clean is None or len(clean) < sr_hz * 2:  # exige pelo menos ~2s
        return None, None
    try:
        signals, info = nk.ecg_process(clean, sampling_rate=sr_hz)
    except Exception:
        return None, None
    return signals, info


def beat_table(info: dict, sr_hz: float) -> pd.DataFrame:
    """Monta uma tabela com uma linha por batimento: índices (amostras) e
    durações/intervalos (ms) de cada onda, quando delineados com sucesso."""
    if info is None:
        return pd.DataFrame()

    def get(key):
        return np.array(info.get(key, []), dtype=float)

    p_on, p_off = get("ECG_P_Onsets"), get("ECG_P_Offsets")
    r_on, r_off = get("ECG_R_Onsets"), get("ECG_R_Offsets")
    r_peak = get("ECG_R_Peaks")
    t_on, t_off = get("ECG_T_Onsets"), get("ECG_T_Offsets")

    n = len(r_peak)
    rows = []
    for i in range(n):
        row = {"beat": i, "r_peak_sample": r_peak[i] if i < len(r_peak) else np.nan}
        if i < len(p_on) and i < len(p_off):
            row["duracao_p_ms"] = (p_off[i] - p_on[i]) / sr_hz * 1000 if not (np.isnan(p_on[i]) or np.isnan(p_off[i])) else np.nan
        if i < len(p_on) and i < len(r_on):
            row["intervalo_pr_ms"] = (r_on[i] - p_on[i]) / sr_hz * 1000 if not (np.isnan(p_on[i]) or np.isnan(r_on[i])) else np.nan
        if i < len(r_on) and i < len(r_off):
            row["duracao_qrs_ms"] = (r_off[i] - r_on[i]) / sr_hz * 1000 if not (np.isnan(r_on[i]) or np.isnan(r_off[i])) else np.nan
        if i < len(r_on) and i < len(t_off):
            row["intervalo_qt_ms"] = (t_off[i] - r_on[i]) / sr_hz * 1000 if not (np.isnan(r_on[i]) or np.isnan(t_off[i])) else np.nan
        if i < len(t_on) and i < len(t_off):
            row["duracao_t_ms"] = (t_off[i] - t_on[i]) / sr_hz * 1000 if not (np.isnan(t_on[i]) or np.isnan(t_off[i])) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_beat_features(table: pd.DataFrame) -> dict:
    """Reduz a tabela por batimento a estatísticas agregadas (média/desvio),
    prontas para virar colunas de feature. Só inclui uma medida se houve
    delineação bem-sucedida em pelo menos 2 batimentos."""
    feats = {}
    if table is None or table.empty:
        return feats
    for col in ["duracao_p_ms", "intervalo_pr_ms", "duracao_qrs_ms", "intervalo_qt_ms", "duracao_t_ms"]:
        if col not in table.columns:
            continue
        vals = table[col].dropna()
        if len(vals) >= 2:
            feats[f"delin_{col}_mean"] = float(vals.mean())
            feats[f"delin_{col}_std"] = float(vals.std())
    feats["delin_n_batimentos"] = int(len(table))
    return feats


def delineation_features_from_matrix(matrix: np.ndarray, quality: np.ndarray, sr_hz: float,
                                      lead_names: list) -> dict:
    """Ponto de entrada usado pelo pipeline de features: delineia a
    derivação D2 (mais completa) e devolve as features agregadas."""
    if lead_names and LEAD_FOR_DELINEATION in lead_names:
        idx = lead_names.index(LEAD_FOR_DELINEATION)
    else:
        idx = 1
    if idx >= matrix.shape[0]:
        return {}
    sig = matrix[idx]
    signals, info = delineate_signal(sig, sr_hz)
    if info is None:
        return {}
    table = beat_table(info, sr_hz)
    return aggregate_beat_features(table)

"""
features.py
Monta a matriz de features para o modelo.

IMPORTANTE — decisão de design:
O campo `conclusao` (texto integral do laudo) NÃO é usado como feature,
porque a coluna `categoria` (o alvo do modelo) foi tokenizada a partir dele.
Usá-lo entraria como vazamento de rótulo (o texto já contém a resposta).
Em vez disso, o modelo usa exatamente os dados que um especialista tem
ANTES de fechar a conclusão: medidas estruturadas do laudo (durações,
amplitudes, eixos, FC) e características extraídas do sinal bruto.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .data_loader import LEAD_NAMES, load_signal

STRUCTURED_NUMERIC_COLS = [
    "peso_kg_num", "idade_anos", "duracao_p_ms_num", "intervalo_pr_ms_num",
    "duracao_qrs_ms_num", "intervalo_qt_ms_num", "amp_p_mv_num", "amp_q_mv_num",
    "amp_r_mv_num", "amp_s_mv_num", "fc_min_bpm_num", "fc_media_bpm_num",
    "fc_max_bpm_num", "eixo_p_num", "eixo_qrs_num",
]

TEXT_FLAG_COLS = ["segmento_st", "onda_t"]
KEYWORDS = ["infra", "supra", "negativa", "positiva", "assimétrica", "isquemi", "achatad"]

# Grupos de features selecionáveis na UI de treinamento — cada um pode ser
# ligado/desligado independentemente.
FEATURE_GROUPS = {
    "clinical_numeric": "Dados numéricos do laudo (durações, amplitudes, eixos, FC, peso, idade)",
    "text_st_t": "Palavras-chave do segmento ST / onda T (texto do laudo)",
    "signal_stats": "Estatísticas por derivação do sinal bruto (.npy) — média/desvio",
    "signal_hrv": "Variabilidade de FC estimada do sinal bruto (.npy) — picos R em D2",
    "signal_delineation": "Delineação de onda P/QRS/T por batimento (neurokit2) — durações/intervalos reais",
}


def _text_flags(series: pd.Series, prefix: str) -> pd.DataFrame:
    s = series.fillna("").str.lower()
    out = {}
    for kw in KEYWORDS:
        out[f"{prefix}_{kw}"] = s.str.contains(kw).astype(int)
    return pd.DataFrame(out, index=series.index)


def signal_features(dataset_dir: str, record_id: str, sr_hz: float = 591.0) -> dict:
    """Extrai características simples do sinal bruto: por derivação (média,
    desvio-padrão, % válido) e uma estimativa de variabilidade de FC a partir
    da derivação D2 (a mais completa, tiras longas).

    `sr_hz` é a taxa de amostragem DESTE registro (ela varia de exame para
    exame — ver README). É usada para converter a distância mínima entre
    picos R de amostras para milissegundos: um valor fixo em amostras
    (como havia antes) faz a janela efetiva mudar com a taxa do exame,
    o que é inconsistente entre registros."""
    try:
        signal, quality = load_signal(dataset_dir, record_id)
    except FileNotFoundError:
        return {}

    feats = {}
    for i, lead in enumerate(LEAD_NAMES):
        if i >= signal.shape[0]:
            continue
        vals = signal[i][quality[i]] if quality[i].any() else signal[i][~np.isnan(signal[i])]
        if vals.size == 0:
            feats[f"sig_{lead}_mean"] = np.nan
            feats[f"sig_{lead}_std"] = np.nan
            continue
        feats[f"sig_{lead}_mean"] = float(np.mean(vals))
        feats[f"sig_{lead}_std"] = float(np.std(vals))

    # HRV aproximada via detecção de picos R na derivação D2
    d2_idx = LEAD_NAMES.index("D2")
    if d2_idx < signal.shape[0]:
        d2 = signal[d2_idx]
        valid = quality[d2_idx] if d2_idx < quality.shape[0] else ~np.isnan(d2)
        d2_clean = np.where(valid, d2, np.nan)
        d2_clean = d2_clean[~np.isnan(d2_clean)]
        if d2_clean.size > 50:
            height = np.nanmean(d2_clean) + 1.5 * np.nanstd(d2_clean)
            # distância mínima entre picos em MILISSEGUNDOS (não amostras):
            # 120ms é um piso fisiológico conservador (equivale a <500bpm),
            # seguro mesmo para FC elevada de cão/gato, e mantém o mesmo
            # significado em exames com taxas de amostragem diferentes.
            distancia_amostras = max(1, int(0.12 * sr_hz))
            peaks, _ = find_peaks(d2_clean, height=height, distance=distancia_amostras)
            if len(peaks) > 2:
                rr = np.diff(peaks)
                feats["hrv_rr_mean"] = float(np.mean(rr))
                feats["hrv_rr_std"] = float(np.std(rr))
                feats["hrv_n_peaks"] = len(peaks)
            else:
                feats["hrv_rr_mean"] = np.nan
                feats["hrv_rr_std"] = np.nan
                feats["hrv_n_peaks"] = len(peaks)

    # FC robusta (por trecho, passa-banda + envelope, descarte de RR
    # impossível) — substitui, como medida de FC, a contagem de picos acima
    # que falha em QRS pequeno/ruído (ver src/heart_rate.py).
    from .heart_rate import estimate_heart_rate
    fc = estimate_heart_rate(signal, quality, sr_hz, LEAD_NAMES)
    feats["hrv_fc_media"] = fc["fc_media_bpm"]
    feats["hrv_fc_min"] = fc["fc_min_bpm"]
    feats["hrv_fc_max"] = fc["fc_max_bpm"]
    return feats


def delineation_features(dataset_dir: str, record_id: str, sr_hz: float) -> dict:
    """Delineia P/QRS/T por batimento (derivação D2) e devolve as
    estatísticas agregadas, prefixadas com 'delin_' para não colidir com
    as colunas do laudo (ex: 'delin_duracao_qrs_ms_mean')."""
    try:
        signal, quality = load_signal(dataset_dir, record_id)
    except FileNotFoundError:
        return {}
    if not sr_hz or sr_hz != sr_hz:  # NaN ou 0
        sr_hz = 591.0
    from .delineation import delineation_features_from_matrix
    return delineation_features_from_matrix(signal, quality, sr_hz, LEAD_NAMES)


def build_feature_table(df: pd.DataFrame, dataset_dir: str,
                         feature_groups=None, use_signal: bool = None, progress=None) -> pd.DataFrame:
    """Constrói a matriz de features alinhada ao índice de `df`, incluindo
    apenas os grupos selecionados em `feature_groups` (subconjunto de
    FEATURE_GROUPS.keys()). Por padrão, inclui todos os grupos.

    `use_signal` é mantido por compatibilidade com chamadas antigas: se
    fornecido, liga/desliga os dois grupos de sinal básico (sem
    delineação) de uma vez."""
    if feature_groups is None:
        feature_groups = set(FEATURE_GROUPS.keys())
    else:
        feature_groups = set(feature_groups)
    if use_signal is not None:
        if use_signal:
            feature_groups |= {"signal_stats", "signal_hrv"}
        else:
            feature_groups -= {"signal_stats", "signal_hrv"}

    dfi = df.set_index("ID")
    parts = []

    # `progress(feito, total)` (opcional): chamado a cada exame processado
    # na extração de sinal/delineação, as etapas lentas.
    _need_sig = bool({"signal_stats", "signal_hrv"} & feature_groups)
    _n_passes = int(_need_sig) + int("signal_delineation" in feature_groups)
    _total = len(df) * _n_passes
    _feito = 0

    if "clinical_numeric" in feature_groups:
        base = df[["ID"] + STRUCTURED_NUMERIC_COLS].copy().set_index("ID")
        base["especie_cao"] = (dfi["especie"] == "Cão").astype(int)
        base["sexo_femea"] = (dfi["sexo"] == "Fêmea").astype(int)
        parts.append(base)

    if "text_st_t" in feature_groups:
        for col in TEXT_FLAG_COLS:
            parts.append(_text_flags(dfi[col], col))

    need_signal = bool({"signal_stats", "signal_hrv"} & feature_groups)
    if need_signal:
        has_sr = "sampling_rate_hz" in df.columns
        sig_rows = []
        for _, row in df.iterrows():
            sr_hz = row["sampling_rate_hz"] if has_sr else 591.0
            if not sr_hz or sr_hz != sr_hz:  # ausente ou NaN
                sr_hz = 591.0
            sig_rows.append(pd.Series(signal_features(dataset_dir, row["ID"], sr_hz), name=row["ID"]))
            _feito += 1
            if progress:
                progress(_feito, _total)
        sig_df = pd.DataFrame(sig_rows)
        if not sig_df.empty:
            stats_cols = [c for c in sig_df.columns if c.startswith("sig_")]
            hrv_cols = [c for c in sig_df.columns if c.startswith("hrv_")]
            keep = []
            if "signal_stats" in feature_groups:
                keep += stats_cols
            if "signal_hrv" in feature_groups:
                keep += hrv_cols
            parts.append(sig_df[keep])

    if "signal_delineation" in feature_groups:
        has_sr = "sampling_rate_hz" in df.columns
        delin_rows = []
        for _, row in df.iterrows():
            sr_hz = row["sampling_rate_hz"] if has_sr else 591.0
            delin_rows.append(pd.Series(delineation_features(dataset_dir, row["ID"], sr_hz), name=row["ID"]))
            _feito += 1
            if progress:
                progress(_feito, _total)
        delin_df = pd.DataFrame(delin_rows)
        if not delin_df.empty:
            parts.append(delin_df)

    if not parts:
        return pd.DataFrame(index=dfi.index)

    result = parts[0]
    for p in parts[1:]:
        result = result.join(p)
    return result

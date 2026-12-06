"""
data_loader.py
Carrega o dataset veterinário de ECG: metadados clínicos (laudo estruturado),
qualidade por derivação e sinais brutos (.npy).
"""
import os
import re
import numpy as np
import pandas as pd

LEAD_NAMES = ["D1", "D2", "D3", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _parse_numeric_range(value):
    """Converte campos como '44~54', '0.9~1.05', '-60', 'Não Identificado'
    para um único valor numérico (média do intervalo). Retorna NaN se
    ilegível. Usa extração de números com sinal (regex), em vez de split
    por '-', para não confundir sinal negativo com separador de faixa
    (ex: '-60' não pode virar '60')."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    if s == "" or "não identificado" in s.lower() or s == "—":
        return np.nan
    s = s.replace(",", ".")
    nums = [float(n) for n in re.findall(r"-?\d+\.?\d*", s)]
    if not nums:
        return np.nan
    return float(np.mean(nums))


def load_clinical_database(dataset_dir: str) -> pd.DataFrame:
    """Carrega clinical_database.csv e normaliza campos numéricos com faixas."""
    path = os.path.join(dataset_dir, "clinical_database.csv")
    df = pd.read_csv(path)

    numeric_range_cols = [
        "peso_kg", "duracao_p_ms", "intervalo_pr_ms", "duracao_qrs_ms",
        "intervalo_qt_ms", "amp_p_mv", "amp_q_mv", "amp_r_mv", "amp_s_mv",
        "fc_min_bpm", "fc_media_bpm", "fc_max_bpm", "eixo_p", "eixo_qrs",
    ]
    for col in numeric_range_cols:
        if col in df.columns:
            df[col + "_num"] = df[col].apply(_parse_numeric_range)

    if "idade_anos" in df.columns:
        df["idade_anos"] = pd.to_numeric(
            df["idade_anos"].replace("—", pd.NA), errors="coerce"
        )

    # categoria -> lista de tokens
    df["categoria_lista"] = df["categoria"].fillna("").apply(
        lambda s: [t for t in s.split("|") if t]
    )
    return df


def load_lead_quality(dataset_dir: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(dataset_dir, "lead_quality.csv"))


def load_signal(dataset_dir: str, record_id: str):
    """Retorna (sinal [12, N] float32 em mV, máscara [12, N] bool)."""
    sig_path = os.path.join(dataset_dir, "records", f"{record_id}.npy")
    q_path = os.path.join(dataset_dir, "records", f"{record_id}_quality.npy")
    signal = np.load(sig_path)
    quality = np.load(q_path) if os.path.exists(q_path) else ~np.isnan(signal)
    return signal, quality


def lead_valid_pct_for_record(lead_quality_df: pd.DataFrame, record_id: str) -> dict:
    sub = lead_quality_df[lead_quality_df["ID"] == record_id]
    return dict(zip(sub["lead"], sub["valid_pct"]))

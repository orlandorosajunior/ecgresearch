"""
dataset_manager.py
Adiciona novos exames (extraídos de PDF) ao dataset de treinamento local,
no mesmo formato usado pelo pipeline original: uma linha em
clinical_database.csv, linhas em lead_quality.csv, e os arquivos
.npy / _quality.npy em records/.
"""
import os
import numpy as np
import pandas as pd

STANDARD_LEADS = ["D1", "D2", "D3", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def record_exists(dataset_dir: str, patient_id: str) -> bool:
    csv_path = os.path.join(dataset_dir, "clinical_database.csv")
    if not os.path.exists(csv_path):
        return False
    df = pd.read_csv(csv_path)
    return "ID" in df.columns and patient_id in df["ID"].values


def append_record(
    dataset_dir: str,
    patient_id: str,
    clinical_fields: dict,
    categoria: str,
    signal: np.ndarray,
    quality: np.ndarray,
    sr_final: float,
    overwrite: bool = False,
):
    """Adiciona um novo exame ao dataset. `clinical_fields` deve trazer os
    campos brutos (mesmos nomes de coluna do clinical_database.csv, ex:
    'peso_kg', 'idade', 'duracao_p_ms', 'segmento_st'...). `categoria` é a
    string de categorias tokenizadas separadas por '|' (ex:
    'arritmia_sinusal|bloqueio_av'), informada/confirmada pelo especialista."""
    os.makedirs(os.path.join(dataset_dir, "records"), exist_ok=True)
    csv_path = os.path.join(dataset_dir, "clinical_database.csv")
    lq_path = os.path.join(dataset_dir, "lead_quality.csv")

    if record_exists(dataset_dir, patient_id):
        if not overwrite:
            raise ValueError(f"Registro {patient_id} já existe no dataset.")
        remove_record(dataset_dir, patient_id)

    npy_path = os.path.join("records", f"{patient_id}.npy")
    q_path = os.path.join("records", f"{patient_id}_quality.npy")
    np.save(os.path.join(dataset_dir, npy_path), signal.astype(np.float32))
    np.save(os.path.join(dataset_dir, q_path), quality.astype(bool))

    n_leads = int(np.sum(~np.all(np.isnan(signal), axis=1)))
    dur_sec = round(signal.shape[1] / sr_final, 2) if sr_final else None

    row = dict(clinical_fields)
    row.update({
        "ID": patient_id,
        "signal_bin_file": npy_path,
        "quality_bin_file": q_path,
        "sampling_rate_hz": round(sr_final, 2) if sr_final else None,
        "duration_sec": dur_sec,
        "n_leads": n_leads,
        "categoria": categoria,
    })

    # CRÍTICO: alinhar as colunas do novo registro com o cabeçalho já
    # existente no CSV antes de anexar. to_csv(mode='a') NÃO verifica
    # nomes de coluna — ele apenas concatena a linha crua. Se `row` tiver
    # um subconjunto/ordem diferente das colunas do arquivo, os valores
    # caem sob as colunas erradas silenciosamente.
    if os.path.exists(csv_path):
        existing_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
        cols = existing_cols + [c for c in row.keys() if c not in existing_cols]
    else:
        cols = ["ID"] + [c for c in row.keys() if c != "ID"]
    df_new = pd.DataFrame([row], columns=cols)
    if os.path.exists(csv_path) and list(df_new.columns) != existing_cols:
        # Novo(s) campo(s) que o CSV existente não tinha: reescreve o
        # arquivo inteiro com o cabeçalho ampliado para manter tudo alinhado.
        df_old = pd.read_csv(csv_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all.to_csv(csv_path, index=False)
    else:
        df_new.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)

    lq_rows = []
    for i, lead in enumerate(STANDARD_LEADS):
        valid_pct = float(np.mean(quality[i]) * 100) if i < quality.shape[0] else 0.0
        lq_rows.append({
            "ID": patient_id, "lead": lead,
            "valid_pct": round(valid_pct, 1),
            "n_samples": int(np.sum(quality[i])) if i < quality.shape[0] else 0,
        })
    pd.DataFrame(lq_rows).to_csv(lq_path, mode="a", header=not os.path.exists(lq_path), index=False)


def remove_record(dataset_dir: str, patient_id: str):
    for csv_name in ("clinical_database.csv", "lead_quality.csv"):
        csv_path = os.path.join(dataset_dir, csv_name)
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            if "ID" in df.columns and patient_id in df["ID"].values:
                df = df[df["ID"] != patient_id]
                df.to_csv(csv_path, index=False)
    for suffix in ("", "_quality"):
        p = os.path.join(dataset_dir, "records", f"{patient_id}{suffix}.npy")
        if os.path.exists(p):
            os.remove(p)

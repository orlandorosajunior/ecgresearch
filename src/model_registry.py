"""
model_registry.py
Salva e recupera modelos treinados em disco, com um histórico de
treinamentos (metadados: data, tamanho do dataset, quais grupos de
features foram usados, métricas por categoria). Evita retreinar do zero
toda vez que o app é reaberto.

Estrutura em disco:
  models/
    history.json          ← lista de treinamentos (metadados)
    run_<timestamp>/
      models.joblib        ← dict {label: classificador}
      imputer.joblib
      meta.json             ← feature_cols, feature_groups, métricas, etc.
"""
import json
import os
from datetime import datetime

import joblib

REGISTRY_DIR_DEFAULT = "models"


def _history_path(registry_dir: str) -> str:
    return os.path.join(registry_dir, "history.json")


def _load_history(registry_dir: str) -> list:
    path = _history_path(registry_dir)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_history(registry_dir: str, history: list):
    os.makedirs(registry_dir, exist_ok=True)
    with open(_history_path(registry_dir), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def save_run(
    registry_dir: str,
    models: dict,
    imputer,
    feature_cols: list,
    feature_groups: list,
    metrics: dict,
    dataset_size: int,
    tier1: list,
    tier2: list,
    label: str = "",
    signal_companion: dict = None,
) -> str:
    """Salva um treinamento completo. Retorna o run_id gerado.

    `signal_companion` (opcional): modelo "só sinal" treinado junto com o
    principal, dict com chaves models, imputer, feature_cols, feature_groups
    e metrics. É usado na análise de um exame novo SEM laudo."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(registry_dir, f"run_{run_id}")
    os.makedirs(run_dir, exist_ok=True)

    joblib.dump(models, os.path.join(run_dir, "models.joblib"))
    joblib.dump(imputer, os.path.join(run_dir, "imputer.joblib"))

    if signal_companion:
        joblib.dump(signal_companion["models"], os.path.join(run_dir, "models_signal.joblib"))
        joblib.dump(signal_companion["imputer"], os.path.join(run_dir, "imputer_signal.joblib"))
        joblib.dump(signal_companion["stage1_models"], os.path.join(run_dir, "stage1.joblib"))

    meta = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "label": label or f"Treinamento {run_id}",
        "dataset_size": dataset_size,
        "feature_groups": feature_groups,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "tier1_categorias": tier1,
        "tier2_categorias": tier2,
        "metrics": metrics,
    }
    if signal_companion:
        meta["signal_companion"] = {
            "feature_groups": signal_companion["feature_groups"],
            "feature_cols": signal_companion["feature_cols"],
            "metrics": signal_companion["metrics"],
            "stage1_feature_cols": signal_companion["stage1_feature_cols"],
            "stage1_metrics": signal_companion["stage1_metrics"],
        }
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    history = _load_history(registry_dir)
    history.append(meta)
    _save_history(registry_dir, history)
    return run_id


def list_runs(registry_dir: str) -> list:
    """Retorna o histórico ordenado do mais recente para o mais antigo."""
    history = _load_history(registry_dir)
    return sorted(history, key=lambda r: r["timestamp"], reverse=True)


def load_run(registry_dir: str, run_id: str):
    """Carrega um treinamento salvo. Retorna (models, imputer, meta)."""
    run_dir = os.path.join(registry_dir, f"run_{run_id}")
    models = joblib.load(os.path.join(run_dir, "models.joblib"))
    imputer = joblib.load(os.path.join(run_dir, "imputer.joblib"))
    with open(os.path.join(run_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return models, imputer, meta


def load_signal_companion(registry_dir: str, run_id: str):
    """Carrega o modelo de duas etapas (sem laudo) de um treinamento, se
    existir. Retorna dict ou None."""
    run_dir = os.path.join(registry_dir, f"run_{run_id}")
    path_m = os.path.join(run_dir, "models_signal.joblib")
    path_s1 = os.path.join(run_dir, "stage1.joblib")
    if not (os.path.exists(path_m) and os.path.exists(path_s1)):
        return None  # inclui companions antigos (sem etapa 1)
    with open(os.path.join(run_dir, "meta.json"), "r", encoding="utf-8") as f:
        comp = json.load(f).get("signal_companion", {})
    return {
        "models": joblib.load(path_m),
        "imputer": joblib.load(os.path.join(run_dir, "imputer_signal.joblib")),
        "stage1_models": joblib.load(path_s1),
        "feature_cols": comp.get("feature_cols", []),
        "feature_groups": comp.get("feature_groups", []),
        "stage1_feature_cols": comp.get("stage1_feature_cols", []),
        "stage1_metrics": comp.get("stage1_metrics", {}),
        "metrics": comp.get("metrics", {}),
    }


def delete_run(registry_dir: str, run_id: str):
    import shutil
    run_dir = os.path.join(registry_dir, f"run_{run_id}")
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    history = [r for r in _load_history(registry_dir) if r["run_id"] != run_id]
    _save_history(registry_dir, history)

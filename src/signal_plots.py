"""
signal_plots.py
Gera visualizações do traçado de ECG para acompanhar as sugestões do
modelo — permite ao especialista conferir visualmente o sinal que
embasou a previsão, em vez de confiar apenas no número de probabilidade.

IMPORTANTE — o que isso mostra e o que NÃO mostra:
Os gráficos aqui exibem o traçado bruto (tira de ritmo D2 com picos R
detectados, e as 12 derivações lado a lado). Isso é evidência visual
GERAL do sinal usado pelo modelo — não é uma marcação precisa de "qual
trecho exato causou esta sugestão específica", porque o pipeline atual
não faz delineação de onda P/QRS/T por batimento (só detecção de picos
R para estimar variabilidade de FC). Categorias baseadas em ritmo
(arritmia sinusal, parada sinusal, marcapasso migratório) se beneficiam
diretamente da tira com picos marcados; categorias de eixo/morfologia
(desvio de eixo, alteração de onda T) são melhor conferidas olhando a
grade completa das 12 derivações.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from .data_loader import LEAD_NAMES


def plot_delineated_beats(matrix: np.ndarray, quality: np.ndarray, lead: str = "D2",
                           max_seconds: float = 10.0, sr_hz: float = 591.0):
    """Tira de ritmo com as ondas P (verde), QRS (azul) e T (roxo)
    delineadas por batimento (neurokit2), sombreando a região de cada
    onda. Cai de volta para `plot_rhythm_strip` (só picos R) se a
    delineação falhar ou o neurokit2 não estiver disponível."""
    idx = LEAD_NAMES.index(lead) if lead in LEAD_NAMES else 1
    if idx >= matrix.shape[0]:
        return None, None

    try:
        from .delineation import delineate_signal, beat_table
        signals, info = delineate_signal(matrix[idx], sr_hz)
    except Exception:
        info = None

    if info is None:
        return plot_rhythm_strip(matrix, quality, lead, max_seconds, sr_hz), None

    n_show = min(matrix.shape[1], int(max_seconds * sr_hz))
    sig = matrix[idx][:n_show]
    q = quality[idx][:n_show] if idx < quality.shape[0] else ~np.isnan(sig)
    valid = sig[q] if q.any() else sig[~np.isnan(sig)]
    baseline = float(np.nanmean(valid)) if valid.size else 0.0
    t = np.arange(n_show) / sr_hz

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, sig, color="#c0392b", linewidth=0.8, zorder=3)

    def _get(key):
        arr = np.array(info.get(key, []), dtype=float)
        return arr[arr < n_show]

    colors = {"P": "#27ae60", "QRS": "#2980b9", "T": "#8e44ad"}
    span_defs = [
        ("P", "ECG_P_Onsets", "ECG_P_Offsets"),
        ("QRS", "ECG_R_Onsets", "ECG_R_Offsets"),
        ("T", "ECG_T_Onsets", "ECG_T_Offsets"),
    ]
    labeled = set()
    for name, onset_key, offset_key in span_defs:
        onsets = np.array(info.get(onset_key, []), dtype=float)
        offsets = np.array(info.get(offset_key, []), dtype=float)
        n = min(len(onsets), len(offsets))
        for i in range(n):
            on, off = onsets[i], offsets[i]
            if np.isnan(on) or np.isnan(off) or on >= n_show:
                continue
            label = name if name not in labeled else None
            labeled.add(name)
            ax.axvspan(on / sr_hz, min(off, n_show) / sr_hz, color=colors[name], alpha=0.25, label=label, zorder=1)

    ax.set_xlabel("tempo (s)")
    ax.set_ylabel(f"{lead} (mV)")
    n_beats = len(info.get("ECG_R_Peaks", []))
    ax.set_title(f"Delineação P/QRS/T — derivação {lead} ({n_beats} batimentos detectados no trecho completo)", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    table = beat_table(info, sr_hz)
    return fig, table


def plot_rhythm_strip(matrix: np.ndarray, quality: np.ndarray, lead: str = "D2",
                       max_seconds: float = 10.0, sr_hz: float = 591.0):
    """Tira de ritmo de uma derivação (padrão D2) com picos R marcados —
    a evidência mais direta para categorias de ritmo/frequência."""
    idx = LEAD_NAMES.index(lead) if lead in LEAD_NAMES else 1
    if idx >= matrix.shape[0]:
        return None
    sig = matrix[idx]
    q = quality[idx] if idx < quality.shape[0] else ~np.isnan(sig)
    valid = sig[q] if q.any() else sig[~np.isnan(sig)]
    if valid.size < 20:
        return None

    n_show = min(len(sig), int(max_seconds * sr_hz))
    window = sig[:n_show]
    t = np.arange(n_show) / sr_hz

    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(t, window, color="#c0392b", linewidth=0.8)

    clean = np.where(~np.isnan(window), window, np.nanmean(valid))
    if clean.size > 50:
        height = np.nanmean(valid) + 1.5 * np.nanstd(valid)
        # distância mínima em ms (120ms, piso fisiológico), não em amostras
        # fixas — ver nota equivalente em features.signal_features.
        distancia_amostras = max(1, int(0.12 * sr_hz))
        peaks, _ = find_peaks(clean, height=height, distance=distancia_amostras)
        if len(peaks) > 1:
            ax.plot(t[peaks], window[peaks], "o", color="#2c3e50", markersize=4, label="picos R detectados")
            ax.legend(loc="upper right", fontsize=8)

    ax.set_xlabel("tempo (s)")
    ax.set_ylabel(f"{lead} (mV)")
    ax.set_title(f"Tira de ritmo — derivação {lead} (primeiros {n_show/sr_hz:.1f}s)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_lead_grid(matrix: np.ndarray, quality: np.ndarray, max_seconds: float = 4.0, sr_hz: float = 591.0):
    """Grade com as 12 derivações lado a lado — útil para conferir
    categorias de eixo elétrico e morfologia (não só ritmo)."""
    n_leads = min(matrix.shape[0], len(LEAD_NAMES))
    n_show = min(matrix.shape[1], int(max_seconds * sr_hz))
    t = np.arange(n_show) / sr_hz

    n_cols = 3
    n_rows = int(np.ceil(n_leads / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 1.6 * n_rows), sharex=True)
    axes = np.atleast_1d(axes).flatten()

    any_data = False
    for i in range(n_leads):
        ax = axes[i]
        sig = matrix[i][:n_show]
        if np.all(np.isnan(sig)):
            ax.text(0.5, 0.5, "sem dados", ha="center", va="center", fontsize=8, color="gray", transform=ax.transAxes)
        else:
            any_data = True
            ax.plot(t, sig, color="#c0392b", linewidth=0.6)
        ax.set_title(LEAD_NAMES[i], fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)

    for j in range(n_leads, len(axes)):
        axes[j].axis("off")

    if not any_data:
        plt.close(fig)
        return None

    fig.tight_layout()
    return fig

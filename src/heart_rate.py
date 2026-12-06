"""
heart_rate.py
Estimativa robusta da frequência cardíaca (FC) a partir do traçado extraído.

Por que existe: o detector antigo (picos acima de média + 1,5 desvio na D2,
com intervalo mínimo de 120 ms) falhava em traçados de QRS pequeno, com
ruído ou com o pulso de calibração dentro do sinal, contando ondas T e
ruído como batimentos (FC de 400 bpm). Aqui:

  - o sinal é processado POR TRECHO contínuo (as faixas do PDF vêm separadas
    por NaN); intervalos nunca cruzam uma emenda;
  - passa-banda 5-30 Hz + envelope (derivada ao quadrado, janela móvel),
    estilo Pan-Tompkins, que realça o QRS e atenua T, P e linha de base;
  - limiar adaptativo relativo aos picos típicos (mediana), e picos muito
    maiores que o típico (pulso de calibração, artefato) são descartados;
  - intervalos RR fora da faixa fisiológica (30-300 bpm) são descartados;
  - a FC final é a mediana entre as derivações com batimentos suficientes.

Devolve também quantos batimentos sustentaram a estimativa; sem batimentos
suficientes devolve NaN (melhor sem número do que com um número errado).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

RR_MIN_S = 0.20   # 300 bpm
RR_MAX_S = 2.00   # 30 bpm
MIN_SEG_S = 1.5
MIN_BEATS = 6
# derivações candidatas, em ordem de preferência (as 12 são tentadas)
LEAD_ORDER = ["D2", "D1", "D3", "aVF", "aVL", "aVR", "V1", "V2", "V3", "V4", "V5", "V6"]


def _segments(x):
    """Trechos contínuos sem NaN, (início, fim)."""
    ok = ~np.isnan(x)
    if not ok.any():
        return []
    d = np.diff(ok.astype(int))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1) + 1)
    if ok[0]:
        starts = [0] + starts
    if ok[-1]:
        ends = ends + [len(x)]
    return list(zip(starts, ends))


def _envelope(seg, sr):
    nyq = sr / 2.0
    hi = min(30.0, nyq * 0.9)
    sos = butter(2, [5.0 / nyq, hi / nyq], btype="band", output="sos")
    f = sosfiltfilt(sos, seg - np.median(seg))
    d = np.gradient(f) ** 2
    w = max(3, int(0.06 * sr))
    return np.convolve(d, np.ones(w) / w, mode="same")


def _beats_in_segment(seg, sr):
    """Índices (em amostras do trecho) dos batimentos detectados."""
    if len(seg) < MIN_SEG_S * sr:
        return np.array([], dtype=int)
    try:
        env = _envelope(seg, sr)
    except ValueError:
        return np.array([], dtype=int)
    if not np.isfinite(env).all() or env.max() <= 0:
        return np.array([], dtype=int)
    dist = int(RR_MIN_S * sr)
    # 1ª passada: limiar baixo só para descobrir a altura típica dos picos
    p0, _ = find_peaks(env, height=0.15 * np.percentile(env, 99.5), distance=dist)
    if len(p0) < 3:
        return np.array([], dtype=int)
    h = env[p0]
    h_typ = np.median(h)
    # 2ª passada: limiar relativo ao pico típico; descarta artefatos enormes
    p, props = find_peaks(env, height=0.35 * h_typ, distance=dist)
    keep = props["peak_heights"] <= 6.0 * h_typ
    return p[keep]


def estimate_heart_rate(matrix, quality, sr, lead_names):
    """FC a partir de matrix [n_leads, N] (mV, NaN fora do traçado).

    Retorna dict com fc_media_bpm, fc_min_bpm, fc_max_bpm (NaN se não houver
    batimentos suficientes), n_beats e n_leads_usadas. fc_min/fc_max são os
    percentis 5 e 95 da FC instantânea (1/RR), menos sensíveis a um único
    intervalo espúrio do que o mínimo/máximo absolutos."""
    out = {"fc_media_bpm": np.nan, "fc_min_bpm": np.nan, "fc_max_bpm": np.nan,
           "n_beats": 0, "n_leads_usadas": 0}
    if matrix is None or not sr or sr <= 0:
        return out
    per_lead = []
    for lead in LEAD_ORDER:
        if lead not in lead_names:
            continue
        i = lead_names.index(lead)
        if i >= matrix.shape[0]:
            continue
        x = np.asarray(matrix[i], dtype=float).copy()
        if quality is not None and i < len(quality):
            qmask = np.asarray(quality[i], dtype=bool)
            if qmask.any():
                x[~qmask] = np.nan
        rr_all = []
        for a, b in _segments(x):
            pk = _beats_in_segment(x[a:b], sr)
            if len(pk) >= 2:
                rr = np.diff(pk) / sr
                rr_all.extend(rr[(rr >= RR_MIN_S) & (rr <= RR_MAX_S)])
        if len(rr_all) >= MIN_BEATS - 1:
            per_lead.append(np.array(rr_all))
    if not per_lead:
        return out
    # mediana das FC por derivação (robusta a uma derivação ruim)
    fcs = [60.0 / np.median(r) for r in per_lead]
    fc_ref = float(np.median(fcs))
    # usa apenas as derivações coerentes com a mediana (até 25% de diferença)
    boas = [r for r, f in zip(per_lead, fcs) if abs(f - fc_ref) <= 0.25 * fc_ref]
    if not boas:
        boas = per_lead
    rr = np.concatenate(boas)
    inst = 60.0 / rr
    out.update({
        "fc_media_bpm": float(60.0 / np.mean(rr)),
        "fc_min_bpm": float(np.percentile(inst, 5)),
        "fc_max_bpm": float(np.percentile(inst, 95)),
        "n_beats": int(len(rr) + len(boas)),
        "n_leads_usadas": len(boas),
    })
    return out

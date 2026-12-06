"""
waveform_extractor.py
Converte as páginas de traçado (vermelho, em papel de ECG) de um PDF em
um array de sinal [12, N] em mV — a MESMA lógica de visão computacional
usada para gerar o dataset original (portado de extracaov2.py).

Pipeline: PDF → imagens por página (pdf2image/poppler) → máscara de cor
vermelha (OpenCV/HSV) → detecção de faixas (uma por derivação) →
extração da linha do traço → interpolação limitada às bordas reais do
traço → conversão pixel→mV usando velocidade (mm/s) e sensibilidade
(mm/mV) lidas do cabeçalho da página → consolidação em [12, N] + máscara
de qualidade.

Requer: opencv-python, pdf2image (+ poppler no PATH), pytesseract (+
tesseract no PATH) — este último só é usado para identificar o nome de
cada derivação (D1, V2...); se não disponível, os leads recebem nomes
genéricos e a extração do SINAL continua funcionando normalmente.
"""
import hashlib
import re
from collections import Counter

import cv2
import numpy as np
from scipy.signal import savgol_filter, find_peaks, resample as sp_resample
from scipy.interpolate import CubicSpline

DPI = 300
SPEED_MM_S_DEFAULT = 50.0
SENS_MM_MV_DEFAULT = 10.0
STANDARD_LEADS = ["D1", "D2", "D3", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def generate_file_hash(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        hasher.update(f.read())
    return f"ECG_{hasher.hexdigest()[:12].upper()}"


def create_red_mask(hsv_img):
    mask1 = cv2.inRange(hsv_img, np.array([0, 30, 30]), np.array([14, 255, 255]))
    mask2 = cv2.inRange(hsv_img, np.array([166, 30, 30]), np.array([180, 255, 255]))
    mask = cv2.add(mask1, mask2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    mask = cv2.dilate(mask, kernel, iterations=1)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8))


def estimate_baseline(band_mask):
    ys = [float(np.mean(np.where(band_mask[:, x] > 0)[0]))
          for x in range(0, band_mask.shape[1], 10) if 0 < len(np.where(band_mask[:, x] > 0)[0]) <= 4]
    return float(np.median(ys)) if len(ys) > 5 else band_mask.shape[0] / 2.0


def _label_gaps(nan_mask):
    labeled = np.zeros_like(nan_mask, dtype=int)
    gap_id, in_gap = 0, False
    for i, is_nan in enumerate(nan_mask):
        if is_nan and not in_gap:
            gap_id += 1
            in_gap = True
        if not is_nan:
            in_gap = False
        if in_gap:
            labeled[i] = gap_id
    return labeled, gap_id


def extract_signal_from_band(band_mask, max_jump=30, baseline=None):
    """Segue o traço vermelho coluna a coluna, interpolando apenas dentro
    da janela onde há traço real (nunca extrapola para fora dele)."""
    height, width = band_mask.shape
    y_coords = np.full(width, np.nan)
    if baseline is None:
        baseline = height / 2.0

    def get_clusters(px_arr):
        if len(px_arr) == 0:
            return []
        clusters, start, prev = [], px_arr[0], px_arr[0]
        for p in px_arr[1:]:
            if p - prev > 3:
                clusters.append((start, prev))
                start = p
            prev = p
        clusters.append((start, prev))
        return clusters

    last_y = None
    for x in range(width):
        px = np.where(band_mask[:, x] > 0)[0]
        if len(px) > 0:
            if last_y is None:
                last_y = float(np.mean(px))
                y_coords[x] = last_y
            else:
                clusters = get_clusters(px)
                nearby = [c for c in clusters if abs((c[0] + c[1]) / 2 - last_y) <= max_jump]
                if not nearby:
                    nearby = [c for c in clusters if abs((c[0] + c[1]) / 2 - last_y) <= max_jump * 2]
                if nearby:
                    best = min(nearby, key=lambda c: abs((c[0] + c[1]) / 2 - baseline))
                    last_y = float(np.mean(px[(px >= best[0]) & (px <= best[1])]))
                    y_coords[x] = last_y

    first_v = np.where(~np.isnan(y_coords))[0]
    if len(first_v) > 0:
        curr_y = y_coords[first_v[0]]
        for x in range(first_v[0] - 1, -1, -1):
            px = np.where(band_mask[:, x] > 0)[0]
            if len(px) == 0:
                continue
            clusters = get_clusters(px)
            nearby = [c for c in clusters if abs((c[0] + c[1]) / 2 - curr_y) <= max_jump]
            if nearby:
                best = min(nearby, key=lambda c: abs((c[0] + c[1]) / 2 - baseline))
                curr_y = float((best[0] + best[1]) / 2)
                y_coords[x] = curr_y

    signal = np.full(width, np.nan)
    ok = ~np.isnan(y_coords)
    if np.any(ok):
        x_known = np.where(ok)[0]
        start_x, end_x = x_known[0], x_known[-1]
        x_target = np.arange(start_x, end_x + 1)
        y_known = y_coords[ok]
        sig_segment = np.interp(x_target, x_known, y_known)

        if len(x_known) >= 4:
            try:
                cs = CubicSpline(x_known, y_known, extrapolate=False)
                sig_spline = cs(x_target)
                labeled, n_gaps = _label_gaps(np.isnan(y_coords[start_x:end_x + 1]))
                for gid in range(1, n_gaps + 1):
                    idx = np.where(labeled == gid)[0]
                    if len(idx) <= 15:
                        cv_ = sig_spline[idx]
                        if not np.any(np.isnan(cv_)):
                            sig_segment[idx] = cv_
            except Exception:
                pass

        sig_segment = np.nan_to_num(sig_segment, nan=baseline)
        if len(sig_segment) > 5:
            sig_segment = savgol_filter(sig_segment, 5, 2)
        signal[start_x:end_x + 1] = sig_segment

    overlap_mask = np.zeros(width, dtype=bool)
    for x in range(width):
        px = np.where(band_mask[:, x] > 0)[0]
        if len(get_clusters(px)) > 1:
            overlap_mask[x] = True

    return signal, overlap_mask


def detect_bands(mask, min_height_px=40, expected_n=None):
    proj_v = np.sum(mask, axis=1).astype(float)
    if proj_v.max() == 0:
        return []
    win = min(201, (len(proj_v) // 10) | 1)
    smooth = savgol_filter(proj_v, window_length=win, polyorder=3)

    min_dist = max(min_height_px, len(proj_v) // (expected_n * 2)) if expected_n and expected_n > 1 else 300
    min_h = max(smooth.max() * 0.015, 2.0)
    peaks, props = find_peaks(smooth, height=min_h, distance=min_dist, prominence=max(smooth.max() * 0.008, 1.0))

    if expected_n is not None:
        if len(peaks) > expected_n:
            order = np.argsort(props["prominences"])[-expected_n:]
            peaks = np.sort(peaks[order])
        elif len(peaks) < expected_n and len(peaks) > 0:
            p2, pr2 = find_peaks(
                smooth, height=max(smooth.max() * 0.003, 1.0),
                distance=max(min_height_px // 2, len(proj_v) // (expected_n * 3)),
                prominence=max(smooth.max() * 0.002, 0.5),
            )
            if len(p2) >= expected_n:
                order = np.argsort(pr2["prominences"])[-expected_n:]
                peaks = np.sort(p2[order])
            else:
                peaks = p2

    if len(peaks) == 0:
        return [(0, mask.shape[0])]
    bounds = [0]
    for i in range(1, len(peaks)):
        bounds.append((peaks[i - 1] + peaks[i]) // 2)
    bounds.append(mask.shape[0])
    return [(bounds[i], bounds[i + 1]) for i, _ in enumerate(peaks) if bounds[i + 1] - bounds[i] >= min_height_px]


def identify_lead_names(img, bands, left_margin=180):
    """Usa OCR para ler o nome de cada derivação impresso na margem
    esquerda de cada faixa. Se o tesseract não estiver disponível, os
    leads recebem nomes genéricos (Lead_1, Lead_2...) e a extração do
    SINAL não é afetada — só o rótulo/mapeamento de qual derivação é qual."""
    KNOWN = ["D1", "D2", "D3", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    names = []
    try:
        import pytesseract
        for y1, y2 in bands:
            c = img[y1:y2, 0:left_margin]
            bw = cv2.threshold(
                cv2.cvtColor(cv2.resize(c, None, fx=3, fy=3), cv2.COLOR_BGR2GRAY),
                0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )[1]
            txt = pytesseract.image_to_string(bw, config="--psm 6").upper()
            found = next((l for l in KNOWN if l in txt), f"Lead_{len(names) + 1}")
            names.append(found.replace("AVR", "aVR").replace("AVL", "aVL").replace("AVF", "aVF"))
    except Exception:
        return None
    return names


def fill_lead_names(names):
    if not names:
        return names
    filled = names.copy()
    last = next((n for n in filled if not n.startswith("Lead_")), "D2")
    for i in range(len(filled)):
        if not filled[i].startswith("Lead_"):
            last = filled[i]
        else:
            filled[i] = last
    counts, res = {}, []
    for n in filled:
        counts[n] = counts.get(n, 0) + 1
        res.append(f"{n}_{counts[n]}")
    return res


def read_page_params(img_rotated):
    """Lê mm/s e mm/mV do cabeçalho da página (após rotação). Usa OCR;
    se indisponível ou não encontrar, usa os padrões (50 mm/s, 10 mm/mV).

    O texto "Exame: ... 25.0 mm/s 10 mm/mV" fica entre ~200 e ~300 px do topo
    em alguns modelos de laudo, então o cabeçalho é lido nos 400 px iniciais
    (ler só 150 px devolvia texto vazio e a velocidade caía no padrão de 50
    mm/s, dobrando a FC das páginas de 25 mm/s). Decimais ("25.0") e as
    leituras ruins de "mV" pelo OCR ("mYV", "mvV") são aceitos."""
    speed, sens = None, None
    try:
        import pytesseract
        for y1 in (150, 400):
            header_up = cv2.resize(img_rotated[:y1, :], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            try:
                text = pytesseract.image_to_string(header_up, lang="por")
            except Exception:
                text = pytesseract.image_to_string(header_up, lang="eng")
            m_speed = re.search(r"(\d+(?:[.,]\d+)?)\s*mm\s*/\s*s\b", text, re.IGNORECASE)
            m_sens = re.search(r"(\d+(?:[.,]\d+)?)\s*mm\s*/\s*m[A-Za-z]", text, re.IGNORECASE)
            if m_speed and speed is None:
                speed = float(m_speed.group(1).replace(",", "."))
            if m_sens and sens is None:
                sens = float(m_sens.group(1).replace(",", "."))
            if speed is not None and sens is not None:
                break
    except Exception:
        pass
    if speed is None or speed <= 0:
        speed = SPEED_MM_S_DEFAULT
    if sens is None or sens <= 0:
        sens = SENS_MM_MV_DEFAULT
    return speed, sens


def scale_px_to_mv(signal_px, baseline_px, speed_mm_s, sens_mm_mv):
    px_per_mm = DPI / 25.4
    return (baseline_px - signal_px) / (px_per_mm * sens_mm_mv)


def is_ecg_signal_page(mask):
    """Distingue páginas de traçado real de páginas de gráficos/histogramas
    (cobertura alta de colunas + clusters finos = traçado de ECG)."""
    total_px = int(np.sum(mask > 0))
    if total_px < 3000:
        return False
    h, w = mask.shape
    cols_with_signal = 0
    cluster_sizes = []
    for x in range(0, w, 5):
        px = np.where(mask[:, x] > 0)[0]
        if len(px) == 0:
            continue
        cols_with_signal += 1
        start = prev = px[0]
        for p in px[1:]:
            if p - prev > 3:
                cluster_sizes.append(prev - start + 1)
                start = p
            prev = p
        cluster_sizes.append(prev - start + 1)
    if not cluster_sizes:
        return False
    coverage = cols_with_signal / (w / 5)
    mean_cluster_sz = float(np.mean(cluster_sizes))
    return coverage > 0.55 and mean_cluster_sz < 30


def infer_expected_n(ocr_names):
    if not ocr_names:
        return None
    identified = {n for n in ocr_names if not n.startswith("Lead_")}
    has_precordial = any(re.match(r"^V\d", n, re.IGNORECASE) for n in identified)
    has_limb = any(re.match(r"^(D[123]|aV[RLF])", n, re.IGNORECASE) for n in identified)
    if has_precordial:
        return 12
    if has_limb and len(identified) >= 2:
        return 6
    return None


def resample_signal(signal_mv, sr_orig, sr_target):
    if abs(sr_orig - sr_target) < 1.0 or len(signal_mv) == 0:
        return signal_mv
    n_target = max(1, int(round(len(signal_mv) * sr_target / sr_orig)))
    nan_mask = np.isnan(signal_mv)
    filled = signal_mv.copy()
    if np.any(nan_mask) and not np.all(nan_mask):
        idx = np.where(~nan_mask)[0]
        filled[nan_mask] = np.interp(np.where(nan_mask)[0], idx, signal_mv[idx])
    elif np.all(nan_mask):
        return np.full(n_target, np.nan, dtype=np.float32)
    resampled = sp_resample(filled, n_target).astype(np.float32)
    nan_resampled = sp_resample(nan_mask.astype(float), n_target) > 0.5
    resampled[nan_resampled] = np.nan
    return resampled


def extract_waveform_from_pdf(pdf_path: str, poppler_path: str = None, progress_cb=None):
    """Ponto de entrada principal. Converte o PDF inteiro (páginas 2+, a
    página 1 é só texto clínico) em um array consolidado [12, N] em mV +
    máscara de qualidade [12, N] bool — mesmo formato dos .npy do dataset.

    progress_cb(msg: str), se fornecido, é chamado a cada página processada
    (útil para mostrar progresso no Streamlit).

    Retorna: (signal [12,N] float32, quality [12,N] bool, patient_id str,
              sr_final float, n_leads int) ou None se nenhuma página com
              traçado de ECG foi encontrada.
    """
    from pdf2image import convert_from_path

    patient_id = generate_file_hash(pdf_path)
    kwargs = {"dpi": DPI}
    if poppler_path:
        kwargs["poppler_path"] = poppler_path
    pages = convert_from_path(pdf_path, **kwargs)

    segments = {}
    all_srs = []

    for i in range(1, len(pages)):
        if progress_cb:
            progress_cb(f"Processando página {i + 1} de {len(pages)}...")
        img_raw = cv2.cvtColor(np.array(pages[i]), cv2.COLOR_RGB2BGR)
        img = cv2.rotate(img_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)

        speed, sens = read_page_params(img)
        sr = speed * (DPI / 25.4)

        mask = create_red_mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        mask[:100, :] = 0
        mask[-100:, :] = 0
        mask[:, :250] = 0
        mask[:, -150:] = 0

        if not is_ecg_signal_page(mask):
            continue

        bands_preview = detect_bands(mask)
        ocr_names = identify_lead_names(img, bands_preview)

        if ocr_names and not all(n.startswith("Lead_") for n in ocr_names):
            expected_n = infer_expected_n(ocr_names)
            bands = detect_bands(mask, expected_n=expected_n)
            names = fill_lead_names(identify_lead_names(img, bands) or ocr_names)
        else:
            expected_n = None
            bands = bands_preview
            raw_names = identify_lead_names(img, bands)
            names = fill_lead_names(raw_names) if raw_names else [f"D2_{k + 1}" for k in range(len(bands))]

        factor = 0.75 if (expected_n or 0) >= 10 else 0.40
        jump = max(15, int(np.mean([y2 - y1 for y1, y2 in bands]) * factor)) if bands else 30

        all_srs.append(sr)
        for b_idx, (y1, y2) in enumerate(bands):
            if b_idx >= len(names):
                break
            b_mask = mask[y1:y2, :]
            bl = estimate_baseline(b_mask)
            sig, overlap_mask = extract_signal_from_band(b_mask, max_jump=jump, baseline=bl)
            if np.any(overlap_mask):
                dilated = np.convolve(overlap_mask.astype(int), np.ones(5), mode="same") > 0
                sig[dilated] = np.nan
            sig_mv = scale_px_to_mv(sig, bl, speed, sens)
            base_lead = names[b_idx].split("_")[0]
            segments.setdefault(base_lead, []).append((sig_mv, sr))

    if not segments:
        return None

    consolidated = {}
    sr_final_lead = {}
    for lead, segs in segments.items():
        sr_alvo = max(segs, key=lambda x: len(x[0]))[1]
        sr_final_lead[lead] = sr_alvo
        arrays = [resample_signal(sig_mv, sr_orig, sr_alvo) for sig_mv, sr_orig in segs]
        consolidated[lead] = np.concatenate(arrays)

    # Uma única taxa por exame: páginas com velocidades diferentes (D2 longo a
    # 25 mm/s, demais a 50 mm/s) deixavam cada derivação em uma taxa, mas só a
    # moda era devolvida. Reamostra tudo para a maior taxa.
    sr_final = float(max(sr_final_lead.values()))
    for lead in list(consolidated.keys()):
        consolidated[lead] = resample_signal(consolidated[lead], sr_final_lead[lead], sr_final)
    max_len = max(len(s) for s in consolidated.values())

    matrix = np.full((len(STANDARD_LEADS), max_len), np.nan, dtype=np.float32)
    quality = np.zeros((len(STANDARD_LEADS), max_len), dtype=bool)
    for i, lead in enumerate(STANDARD_LEADS):
        if lead in consolidated:
            sig = consolidated[lead]
            matrix[i, :len(sig)] = sig
            quality[i, :len(sig)] = ~np.isnan(sig)

    n_leads = int(np.sum(~np.all(np.isnan(matrix), axis=1)))
    return matrix, quality, patient_id, sr_final, n_leads

"""
pdf_extractor.py
Extrai os campos clínicos estruturados de um laudo de ECG em PDF.

Portado do motor de extração original (extracaov2.py, função
`extract_clinical_intelligence`) que gerou o dataset — mesma lógica de
busca por rótulo, mesmas regras de parada de campo (FIELD_STOPS), mesmo
parser de idade ("7 anos e 2 meses" → 7.17). A diferença é a fonte do
texto: aqui tentamos primeiro a camada de texto do PDF (via pdfplumber,
mais rápido e preciso quando existe) e só caímos para OCR se a página
não tiver texto extraível (PDF escaneado).

IMPORTANTE — privacidade: os campos "Paciente" (nome do animal) e
"Proprietário" (nome do tutor) são DELIBERADAMENTE ignorados — nunca são
buscados nem extraídos, para manter o mesmo padrão de anonimização do
pipeline original.
"""
import re
import pdfplumber

from .data_loader import _parse_numeric_range

_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿ"

FIELD_STOPS = (
    r"(?:Ra[çc]a|Breed|Propriet[aá]rio|Solicitante|"
    r"Data|Idade|Sexo|Peso|Paciente|"
    r"Esp[ée]cie|Identifica[çc][ãa]o|"
    r"FC\s|Eixo|Dura[çc][ãa]o|Amplitude|Intervalo|Segmento|"
    r"Desn[ií]vel|Onda\s|Conclus|"
    r"Coment[aá]rios|Par[aâ]metros|"
    r"Observados|Eletrocardiograma)"
)


def _wb(label):
    """Word-boundary manual (\\b não separa bem acentos)."""
    return rf"(?<![{_LETTER}]){label}(?![{_LETTER}])"


def _clean_value(val):
    stop = re.search(FIELD_STOPS, val, re.IGNORECASE)
    if stop:
        val = val[: stop.start()]
    val = re.split(r"\s*[|]\s*", val)[0]
    return val.strip().rstrip(".,;").strip()


class _LaudoParser:
    def __init__(self, text_raw: str):
        self.text_raw = text_raw
        self.lines = [l.strip() for l in text_raw.splitlines()]
        self.lines_noe = [l for l in self.lines if l.strip()]

    def find_field(self, label_variants, max_len=40):
        for line in self.lines_noe:
            for label in label_variants:
                m = re.search(rf"{_wb(label)}\s*[:\-–]?\s*(.+)", line, re.IGNORECASE)
                if m:
                    raw = m.group(1).strip()
                    stop = re.search(FIELD_STOPS, raw, re.IGNORECASE)
                    val = raw[: stop.start()].strip() if stop else raw
                    val = val.rstrip(".,;").strip()
                    if 1 <= len(val) <= max_len:
                        return val
        return None

    def find_measure(self, label_variants):
        """Reconhece faixas ('44 a 54 ms'), valores únicos ('60 ms') e
        prefixos como 'aproximadamente'/'até'. Devolve string bruta com
        '~' como separador de faixa, pronta para _parse_numeric_range."""
        NUM = r"[+\-]?[\d]+[.,]?[\d]*"
        UNITS = r"(?:mV|mv|ms|bpm|°|graus?)?"
        for i, line in enumerate(self.lines_noe):
            for label in label_variants:
                if not re.search(_wb(label), line, re.IGNORECASE):
                    continue
                nxt = self.lines_noe[i + 1].strip() if i + 1 < len(self.lines_noe) else ""
                if re.search(FIELD_STOPS, nxt, re.IGNORECASE) or re.match(r"^[\w\s]{2,30}:", nxt) or "|" in nxt:
                    nxt = ""
                combined = line + (" " + nxt if nxt else "")
                m_label = re.search(rf"{_wb(label)}\s*[:\-–]?\s*(.+)", combined, re.IGNORECASE)
                if not m_label:
                    continue
                segment = _clean_value(m_label.group(1))
                m = re.search(rf"({NUM})\s*°?\s+a\s+({NUM})\s*({UNITS})", segment, re.IGNORECASE)
                if m:
                    return f"{m.group(1)}~{m.group(2)}".replace(",", ".")
                m = re.search(
                    rf"(?:aproximadamente|até|ate|menor\s+que|maior\s+que)?\s*({NUM})\s*({UNITS})",
                    segment, re.IGNORECASE,
                )
                if m and m.group(1):
                    return m.group(1).replace(",", ".")
        return None

    def find_qualitative(self, label_variants):
        CONJUNCTIONS = re.compile(r"\b(e|ou|de|que|com|sem|mas)\s*$", re.IGNORECASE)
        MAX_CONT = 35
        VALID_START = re.compile(
            r"^(menor|maior|negativ|positiv|bif[aá]sic|assim[ée]tric|sim[ée]tric|"
            r"achatad|invertid|até|ate|aproxim|plana|isoel[ée]tric)", re.IGNORECASE,
        )

        def is_valid_continuation(t):
            return bool(re.search(r"[\d]", t)) or bool(VALID_START.match(t))

        for i, line in enumerate(self.lines_noe):
            for label in label_variants:
                if not re.search(_wb(label), line, re.IGNORECASE):
                    continue
                m = re.search(rf"{_wb(label)}\s*[:\-–]?\s*(.+)", line, re.IGNORECASE)
                if not m:
                    continue
                initial = _clean_value(m.group(1))
                if not initial:
                    continue
                if CONJUNCTIONS.search(initial):
                    for j in range(i + 1, min(i + 20, len(self.lines_noe))):
                        nxt = self.lines_noe[j].strip()
                        if not nxt or nxt.startswith("-"):
                            continue
                        if re.search(FIELD_STOPS, nxt, re.IGNORECASE):
                            continue
                        if re.match(r"^[\w\s]{2,30}:", nxt):
                            continue
                        if len(nxt) > MAX_CONT or not is_valid_continuation(nxt):
                            continue
                        initial = f"{initial} {nxt.rstrip('.,;')}".strip()
                        break
                if not CONJUNCTIONS.search(initial):
                    return initial

        # Nível 2: fallback no texto bruto (span multi-linha via regex DOTALL) —
        # cobre casos em que colunas vizinhas se misturam na mesma linha visual.
        for label in label_variants:
            m = re.search(
                rf"{_wb(label)}\s*[:\-–]?\s*(.+?)(?={FIELD_STOPS}|\Z)",
                self.text_raw, re.IGNORECASE | re.DOTALL,
            )
            if m:
                raw = m.group(1)
                kept_lines = []
                for l in raw.splitlines():
                    l = l.strip()
                    if not l or l.startswith("-"):
                        continue
                    if re.search(FIELD_STOPS, l, re.IGNORECASE):
                        break
                    kept_lines.append(l)
                val = " ".join(kept_lines).strip().rstrip(".,;")
                if val and len(val) <= 120:
                    return val
        return None


def converter_idade_para_anos(texto):
    """'7 anos e 2 meses' -> 7.17. Portado de limparNomesUnidades.py."""
    if not isinstance(texto, str):
        return None
    t = texto.lower().strip().replace("ê", "e").replace("é", "e").replace("â", "a")
    if t in ("", "—", "não identificado", "nao identificado", "nan", "-"):
        return None
    anos = meses = 0.0
    m_anos = re.search(r"(\d+[.,]?\d*)\s*an?o?s?\b", t)
    if m_anos:
        anos = float(m_anos.group(1).replace(",", "."))
    m_meses = re.search(r"(\d+[.,]?\d*)\s*me?s?e?s?\b", t)
    if m_meses:
        meses = float(m_meses.group(1).replace(",", "."))
    if meses > 0 and anos == 0:
        total = meses / 12.0
    else:
        total = anos + meses / 12.0
    if total == 0.0 and not m_anos and not m_meses:
        return None
    return round(total, 2)


def extract_text(pdf_path: str, page_index: int = 0) -> str:
    """Extrai texto da página `page_index` (0 = primeira, onde ficam os
    dados clínicos). Usa a camada de texto do PDF quando existe."""
    with pdfplumber.open(pdf_path) as pdf:
        if page_index >= len(pdf.pages):
            return ""
        return pdf.pages[page_index].extract_text() or ""


def parse_laudo_text(text: str) -> dict:
    """Aplica o motor de extração e devolve valores BRUTOS (strings) —
    nunca inclui 'paciente'/'proprietário', propositalmente."""
    p = _LaudoParser(text)
    raw = {
        "especie": p.find_field(["Esp[ée]cie", "Especie", "Species"], max_len=20),
        "raca": p.find_field(["Ra[çc]a", "Breed"], max_len=30),
        "sexo": p.find_field(["Sexo", "Sex"], max_len=10),
        "peso_kg": p.find_measure(["Peso", "Weight"]),
        "idade": p.find_field(["Idade", "Age"], max_len=25),
        "duracao_p_ms": p.find_measure(["Dura[çc][ãa]o de P", "Duracao de P"]),
        "intervalo_pr_ms": p.find_measure(["Intervalo PR"]),
        "duracao_qrs_ms": p.find_measure(["Dura[çc][ãa]o de QRS", "Dura[çc][ãa]o do QRS"]),
        "intervalo_qt_ms": p.find_measure(["Intervalo QT"]),
        "amp_p_mv": p.find_measure(["Amplitude de P"]),
        "amp_q_mv": p.find_measure(["Amplitude de Q"]),
        "amp_r_mv": p.find_measure(["Amplitude de R"]),
        "amp_s_mv": p.find_measure(["Amplitude de S"]),
        "segmento_st": p.find_qualitative(["Desn[ií]vel de ST", "Segmento ST"]),
        "onda_t": p.find_qualitative(["Onda T"]),
        "fc_min_bpm": p.find_measure(["FC M[íi]nima"]),
        "fc_media_bpm": p.find_measure(["FC M[ée]dia"]),
        "fc_max_bpm": p.find_measure(["FC M[áa]xima"]),
        "eixo_p": p.find_measure(["Eixo P"]),
        "eixo_qrs": p.find_measure(["Eixo QRS"]),
    }
    return {k: v for k, v in raw.items() if v is not None}


def to_form_values(raw_fields: dict) -> dict:
    """Converte valores brutos extraídos em tipos prontos para o formulário."""
    out = {}
    if "especie" in raw_fields:
        v = raw_fields["especie"].lower()
        out["especie"] = "Cão" if v.startswith(("c", "can")) else "Gato"
    if "sexo" in raw_fields:
        v = raw_fields["sexo"].lower()
        out["sexo"] = "Fêmea" if v.startswith("f") else "Macho"
    if "peso_kg" in raw_fields:
        out["peso_kg"] = _parse_numeric_range(raw_fields["peso_kg"])
    if "idade" in raw_fields:
        out["idade_anos"] = converter_idade_para_anos(raw_fields["idade"])
    for f in ["duracao_qrs_ms", "intervalo_pr_ms", "intervalo_qt_ms", "eixo_p", "eixo_qrs",
              "fc_min_bpm", "fc_media_bpm", "fc_max_bpm"]:
        if f in raw_fields:
            out[f] = _parse_numeric_range(raw_fields[f])
    for f in ["segmento_st", "onda_t"]:
        if f in raw_fields:
            out[f] = raw_fields[f]
    return {k: v for k, v in out.items() if v is not None}


def parse_laudo_pdf(pdf_path: str):
    text = extract_text(pdf_path, page_index=0)
    if len(text.strip()) < 30:
        # Página sem camada de texto (provável PDF escaneado) — tenta OCR.
        try:
            from .ocr_fallback import ocr_page_text
            text = ocr_page_text(pdf_path, page_index=0)
        except Exception:
            text = text  # segue com o pouco texto que houver
    raw = parse_laudo_text(text)
    form_values = to_form_values(raw)
    return form_values, raw, text

"""
ECG Vet Advisor — Streamlit app
Treina um modelo multi-rótulo sobre um dataset veterinário de ECG e
sugere orientações clínicas de apoio à decisão a partir de um laudo +
sinal novo (inclusive extraído diretamente de um PDF).
"""
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import load_clinical_database
from src.features import build_feature_table, signal_features, KEYWORDS, FEATURE_GROUPS
from src.labels import categorize_labels, build_label_matrix, build_grouped_flag, GROUPED_LABEL
from src.model import train_multilabel, predict_multilabel
from src.orientations import get_orientation, DISCLAIMER
from src import model_registry, dataset_manager
from src.categorize import categorize_diagnosis

st.set_page_config(page_title="ECG Vet Advisor", layout="wide")

DATASET_DIR_DEFAULT = "data/ecg_professional_dataset"
MODELS_DIR_DEFAULT = "models"

if "trained" not in st.session_state:
    st.session_state.trained = False

st.title("🐾 ECG Vet Advisor — Apoio à decisão em ECG veterinário")
st.caption(
    "Sugestão de orientações clínicas com base em medidas de ECG de cães e "
    "gatos. Ferramenta de apoio — não substitui avaliação especializada."
)

tab_train, tab_predict, tab_about = st.tabs(["📊 Treinar modelo", "🔎 Analisar novo exame", "ℹ️ Sobre"])

poppler_path = r".\poppler\Library\bin"


def _run_waveform_extraction(tmp_path):
    """Wrapper único para extract_waveform_from_pdf que já injeta o
    poppler_path configurado na sidebar e traduz o erro de Poppler
    ausente em uma mensagem acionável."""
    from src.waveform_extractor import extract_waveform_from_pdf
    try:
        return extract_waveform_from_pdf(tmp_path, poppler_path=poppler_path)
    except Exception as e:
        if "poppler" in str(e).lower() or "PDFInfoNotInstalledError" in type(e).__name__:
            st.error(
                "Poppler não encontrado. Instale o Poppler para Windows e informe "
                "o caminho da pasta `bin` no campo '⚙️ Configuração' na barra "
                "lateral (ex: `poppler\\Library\\bin` dentro do zip do extrator "
                "original), ou adicione essa pasta à variável de ambiente PATH "
                "do Windows e reinicie o terminal."
            )
            return None
        raise


def _save_upload_to_tmp(uploaded_file) -> str:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        return tmp.name


# ---------------------------------------------------------------- TREINAR
with tab_train:
    st.subheader("1. Dataset")
    dataset_dir = st.text_input("Pasta do dataset", DATASET_DIR_DEFAULT)
    models_dir = st.text_input("Pasta para salvar modelos treinados", MODELS_DIR_DEFAULT)

    if not os.path.isdir(dataset_dir):
        st.error(f"Pasta não encontrada: {dataset_dir}")
    else:
        # ---------------------------------------------------- ADICIONAR PDF
        with st.expander("➕ Adicionar novo exame ao dataset a partir de um PDF"):
            st.caption(
                "Extrai os campos clínicos E o traçado do ECG (convertido para "
                ".npy, do mesmo jeito que gerou o dataset original) a partir de "
                "um PDF de laudo, e adiciona esse exame ao dataset de treinamento."
            )
            add_pdf = st.file_uploader("PDF do laudo completo (com páginas de traçado)", type=["pdf"], key="add_pdf")

            if add_pdf is not None and st.session_state.get("last_add_pdf_name") != add_pdf.name:
                tmp_path = _save_upload_to_tmp(add_pdf)
                st.session_state["last_add_pdf_name"] = add_pdf.name
                st.session_state["add_pdf_tmp_path"] = tmp_path

                from src.pdf_extractor import parse_laudo_pdf
                form_values, raw_fields, raw_text = parse_laudo_pdf(tmp_path)
                st.session_state["add_form_values"] = form_values
                st.session_state["add_raw_fields"] = raw_fields

                with st.spinner("Extraindo traçado do ECG (visão computacional)... pode levar ~30s por exame."):
                    from src.waveform_extractor import generate_file_hash
                    wf_result = _run_waveform_extraction(tmp_path)
                st.session_state["add_waveform_result"] = wf_result
                st.session_state["add_patient_id"] = generate_file_hash(tmp_path)

            if st.session_state.get("add_pdf_tmp_path"):
                form_values = st.session_state.get("add_form_values", {})
                wf_result = st.session_state.get("add_waveform_result")
                patient_id = st.session_state.get("add_patient_id", "")

                st.write(f"**ID gerado:** `{patient_id}`")
                if wf_result is not None:
                    matrix, quality, _, sr_final, n_leads = wf_result
                    st.success(f"Traçado extraído: {n_leads} derivações, {matrix.shape[1]} amostras, ~{sr_final:.0f} Hz.")
                else:
                    st.warning("Nenhum traçado de ECG foi reconhecido nas páginas do PDF — apenas os campos clínicos serão salvos.")

                st.markdown("**Campos clínicos reconhecidos** (revise antes de salvar):")
                fc1, fc2, fc3 = st.columns(3)
                with fc1:
                    a_especie = st.selectbox("Espécie", ["Cão", "Gato"],
                                              index=0 if form_values.get("especie", "Cão") == "Cão" else 1)
                    a_peso = st.number_input("Peso (kg)", 0.0, 100.0, float(form_values.get("peso_kg", 10.0)))
                    a_idade = st.number_input("Idade (anos)", 0.0, 30.0, float(form_values.get("idade_anos", 5.0)))
                with fc2:
                    a_sexo = st.selectbox("Sexo", ["Fêmea", "Macho"],
                                           index=0 if form_values.get("sexo", "Fêmea") == "Fêmea" else 1)
                    a_fc_min = st.number_input("FC mín. (bpm)", 0.0, 400.0, float(form_values.get("fc_min_bpm", 70.0)))
                    a_fc_media = st.number_input("FC média (bpm)", 0.0, 400.0, float(form_values.get("fc_media_bpm", 90.0)))
                with fc3:
                    a_fc_max = st.number_input("FC máx. (bpm)", 0.0, 400.0, float(form_values.get("fc_max_bpm", 110.0)))
                    a_qrs = st.number_input("Duração QRS (ms)", 0.0, 300.0, float(form_values.get("duracao_qrs_ms", 55.0)))
                    a_eixo_qrs = st.number_input("Eixo QRS (°)", -180.0, 180.0, float(form_values.get("eixo_qrs", 60.0)))

                st.markdown("**Diagnóstico (conclusão do laudo)** — usado para gerar a categoria de treinamento:")
                a_conclusao = st.text_area(
                    "Cole aqui o texto da conclusão do laudo",
                    value=st.session_state.get("add_raw_fields", {}).get("conclusao", ""),
                    height=100,
                )
                categoria_sugerida = categorize_diagnosis(a_conclusao) if a_conclusao.strip() else ""
                a_categoria = st.text_input(
                    "Categoria(s) tokenizada(s) — separadas por '|' (auto-sugerida a partir da conclusão acima, editável)",
                    value=categoria_sugerida,
                )

                if st.button("💾 Adicionar este exame ao dataset", type="primary"):
                    clinical_fields = {
                        "especie": a_especie, "sexo": a_sexo,
                        "peso_kg": a_peso, "idade": f"{a_idade} anos", "idade_anos": a_idade,
                        "fc_min_bpm": a_fc_min, "fc_media_bpm": a_fc_media, "fc_max_bpm": a_fc_max,
                        "duracao_qrs_ms": a_qrs, "eixo_qrs": a_eixo_qrs,
                        "segmento_st": form_values.get("segmento_st", ""),
                        "onda_t": form_values.get("onda_t", ""),
                        "conclusao": a_conclusao or "N/A",
                    }
                    if wf_result is not None:
                        matrix, quality, _, sr_final, n_leads = wf_result
                    else:
                        matrix = np.full((12, 1), np.nan, dtype=np.float32)
                        quality = np.zeros((12, 1), dtype=bool)
                        sr_final = 0.0

                    try:
                        dataset_manager.append_record(
                            dataset_dir, patient_id, clinical_fields,
                            a_categoria or "nao_classificado", matrix, quality, sr_final,
                            overwrite=True,
                        )
                        st.success(f"Exame {patient_id} adicionado ao dataset. Recarregue a página ou role para cima para retreinar.")
                        for k in ["last_add_pdf_name", "add_pdf_tmp_path", "add_form_values",
                                  "add_raw_fields", "add_waveform_result", "add_patient_id"]:
                            st.session_state.pop(k, None)
                    except Exception as e:
                        st.error(f"Erro ao salvar: {e}")

        # ------------------------------------------------------- DATASET INFO
        df = load_clinical_database(dataset_dir)
        st.write(f"**{len(df)} exames** carregados — {df['especie'].value_counts().to_dict()}")

        tier1, tier2, tier3, counts = categorize_labels(df)

        def _tier_table(cats):
            t = counts[cats].rename("n_exames").reset_index()
            t.columns = ["Categoria", "N. exames"]
            return t

        st.markdown("**Nível 1** — rótulo próprio (amostras suficientes para classificador individual)")
        st.dataframe(_tier_table(tier1), width='stretch', hide_index=True,
                     column_config={"Categoria": st.column_config.TextColumn(width="large")})
        st.markdown("**Nível 2** — agrupadas em sinalizador de achado raro")
        st.dataframe(_tier_table(tier2), width='stretch', hide_index=True,
                     column_config={"Categoria": st.column_config.TextColumn(width="large")})
        st.markdown("**Nível 3** — dados insuficientes (excluídas do treinamento)")
        st.dataframe(_tier_table(tier3), width='stretch', hide_index=True,
                     column_config={"Categoria": st.column_config.TextColumn(width="large")})

        # ---------------------------------------------------- SELEÇÃO DE FEATURES
        st.subheader("2. Quais dados usar no treinamento")
        selected_groups = []
        for key, description in FEATURE_GROUPS.items():
            checked = st.checkbox(description, value=True, key=f"fg_{key}")
            if checked:
                selected_groups.append(key)
        if not selected_groups:
            st.warning("Selecione ao menos um grupo de features para treinar.")

        run_label = st.text_input("Nome/etiqueta para este treinamento (opcional)", "")

        if st.button("🚀 Treinar modelo", type="primary", disabled=not selected_groups):
            with st.spinner("Extraindo features e treinando... isso pode levar alguns minutos."):
                X = build_feature_table(df, dataset_dir, feature_groups=selected_groups)
                Y = build_label_matrix(df, tier1)
                if tier2:
                    Y[GROUPED_LABEL] = build_grouped_flag(df, tier2)
                X, Y = X.align(Y, join="inner", axis=0)

                models, metrics, imputer = train_multilabel(X, Y)

            st.session_state.trained = True
            st.session_state.models = models
            st.session_state.imputer = imputer
            st.session_state.feature_cols = list(X.columns)
            st.session_state.feature_groups = selected_groups
            st.session_state.dataset_dir = dataset_dir

            run_id = model_registry.save_run(
                models_dir, models, imputer, list(X.columns), selected_groups,
                metrics, len(df), tier1, tier2, label=run_label,
            )
            st.session_state["last_run_id"] = run_id

            st.success(f"Modelo treinado e salvo (run `{run_id}`).")
            st.subheader("3. Métricas por categoria (validação cruzada)")
            metrics_df = pd.DataFrame(metrics).T.reset_index()
            metrics_df.columns = ["Categoria", "N. positivos", "Precisão", "Recall", "F1", "Aviso"]
            st.dataframe(
                metrics_df, width='stretch', hide_index=True,
                column_config={
                    "Categoria": st.column_config.TextColumn(width="large"),
                    "Precisão": st.column_config.NumberColumn(format="%.2f"),
                    "Recall": st.column_config.NumberColumn(format="%.2f"),
                    "F1": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.caption(
                "Precisão/recall vêm de validação cruzada estratificada. "
                "Categorias com poucos positivos têm métricas instáveis — "
                "trate-as com cautela, não como desempenho garantido."
            )

        # ---------------------------------------------------- HISTÓRICO
        st.subheader("4. Histórico de treinamentos")
        runs = model_registry.list_runs(models_dir)
        if not runs:
            st.caption("Nenhum treinamento salvo ainda.")
        else:
            hist_rows = [{
                "Treinamento": r["label"],
                "Data": r["timestamp"][:16].replace("T", " "),
                "Exames": r["dataset_size"],
                "Features": ", ".join(FEATURE_GROUPS.get(g, g) for g in r["feature_groups"]),
                "N. features": r["n_features"],
                "run_id": r["run_id"],
            } for r in runs]
            hist_df = pd.DataFrame(hist_rows)
            st.dataframe(
                hist_df.drop(columns=["run_id"]), width='stretch', hide_index=True,
                column_config={"Features": st.column_config.TextColumn(width="large")},
            )
            options = {f'{r["label"]} — {r["timestamp"][:16].replace("T", " ")}': r["run_id"] for r in runs}
            chosen_label = st.selectbox("Carregar um treinamento salvo (sem retreinar)", list(options.keys()))
            if st.button("📂 Carregar este modelo"):
                run_id = options[chosen_label]
                models, imputer, meta = model_registry.load_run(models_dir, run_id)
                st.session_state.trained = True
                st.session_state.models = models
                st.session_state.imputer = imputer
                st.session_state.feature_cols = meta["feature_cols"]
                st.session_state.feature_groups = meta["feature_groups"]
                st.session_state.dataset_dir = dataset_dir
                st.session_state["last_run_id"] = run_id
                st.success(f"Modelo `{run_id}` carregado — {meta['n_features']} features, {meta['dataset_size']} exames no treino.")

# --------------------------------------------------------------- PREVER
with tab_predict:
    if not st.session_state.trained:
        st.info("Treine (ou carregue) um modelo na aba anterior antes de analisar um novo exame.")
    else:
        st.caption(
            f"Modelo ativo: `{st.session_state.get('last_run_id', '?')}` — "
            f"features: {', '.join(FEATURE_GROUPS.get(g, g) for g in st.session_state.get('feature_groups', []))}"
        )
        _model_needs_signal = bool({"signal_stats", "signal_hrv"} & set(st.session_state.get("feature_groups", [])))

        defaults = {
            "especie": "Cão", "sexo": "Fêmea", "peso_kg": 10.0, "idade_anos": 5.0,
            "fc_min_bpm": 70.0, "fc_media_bpm": 90.0, "fc_max_bpm": 110.0,
            "eixo_qrs": 60.0, "duracao_qrs_ms": 55.0, "intervalo_pr_ms": 90.0,
            "intervalo_qt_ms": 200.0, "eixo_p": 0.0, "segmento_st": "", "onda_t": "",
        }
        for k, v in defaults.items():
            st.session_state.setdefault(f"form_{k}", v)

        st.subheader("Carregar laudo em PDF (opcional)")
        st.caption("Escolha o que extrair do PDF — cada etapa pode ser desligada, do mesmo jeito que na aba de treinamento.")
        cb1, cb2 = st.columns(2)
        with cb1:
            extract_laudo = st.checkbox("Coletar campos do laudo (texto)", value=True, key="pred_extract_laudo")
        with cb2:
            extract_signal_cb = st.checkbox("Coletar sinal do ECG (traçado → forma de onda)", value=True, key="pred_extract_signal")
        if _model_needs_signal and not extract_signal_cb:
            st.caption(" O modelo ativo usa features de sinal — sem extrair o traçado, essas colunas ficarão vazias (imputadas) na previsão.")
        elif not _model_needs_signal and extract_signal_cb:
            st.caption("ℹ O modelo ativo não usa features de sinal — extrair o traçado aqui não vai mudar a previsão, mas fica salvo caso você troque de modelo.")

        uploaded_pdf = st.file_uploader("PDF do laudo do novo exame", type=["pdf"])
        process_clicked = st.button("📄 Processar PDF", disabled=uploaded_pdf is None)

        if process_clicked and uploaded_pdf is not None:
            tmp_path = _save_upload_to_tmp(uploaded_pdf)
            st.session_state["last_pdf_name"] = uploaded_pdf.name

            if extract_laudo:
                from src.pdf_extractor import parse_laudo_pdf
                with st.spinner("Lendo PDF e reconhecendo campos..."):
                    form_values, raw_fields, raw_text = parse_laudo_pdf(tmp_path)
                st.session_state["last_pdf_text"] = raw_text
                for k, v in form_values.items():
                    if v is not None and v == v:
                        st.session_state[f"form_{k}"] = v
                if form_values:
                    st.success(f"{len(form_values)} campos clínicos reconhecidos no PDF. Confira abaixo — o reconhecimento é heurístico.")
                else:
                    st.warning("Nenhum campo clínico reconhecido — preencha manualmente abaixo.")
                with st.expander("Texto extraído do PDF (para conferência)"):
                    st.text(raw_text[:4000] if raw_text else "(nenhum texto extraído)")
            else:
                st.session_state.pop("last_pdf_text", None)

            if extract_signal_cb:
                with st.spinner("Extraindo traçado do ECG (visão computacional)... pode levar ~30s."):
                    wf_result = _run_waveform_extraction(tmp_path)
                if wf_result is not None:
                    matrix, quality, _, sr_final, n_leads = wf_result
                    st.session_state["pred_signal_matrix"] = matrix
                    st.session_state["pred_signal_quality"] = quality
                    st.session_state["pred_signal_sr"] = sr_final
                    st.success(f"Traçado extraído: {n_leads} derivações, ~{sr_final:.0f} Hz.")
                else:
                    st.session_state.pop("pred_signal_matrix", None)
                    st.session_state.pop("pred_signal_sr", None)
                    st.warning("Nenhum traçado de ECG reconhecido nas páginas do PDF.")
            else:
                st.session_state.pop("pred_signal_matrix", None)
                st.session_state.pop("pred_signal_quality", None)

        st.subheader("Dados do novo exame (laudo estruturado)")
        st.caption("Revise os campos — pré-preenchidos pelo PDF quando reconhecidos, mas continuam editáveis.")
        c1, c2, c3 = st.columns(3)
        with c1:
            especie = st.selectbox("Espécie", ["Cão", "Gato"], key="form_especie")
            peso = st.number_input("Peso (kg)", 0.0, 100.0, key="form_peso_kg")
            idade = st.number_input("Idade (anos)", 0.0, 30.0, key="form_idade_anos")
            sexo = st.selectbox("Sexo", ["Fêmea", "Macho"], key="form_sexo")
        with c2:
            fc_min = st.number_input("FC mínima (bpm)", 0.0, 400.0, key="form_fc_min_bpm")
            fc_media = st.number_input("FC média (bpm)", 0.0, 400.0, key="form_fc_media_bpm")
            fc_max = st.number_input("FC máxima (bpm)", 0.0, 400.0, key="form_fc_max_bpm")
            eixo_qrs = st.number_input("Eixo QRS (graus)", -180.0, 180.0, key="form_eixo_qrs")
        with c3:
            duracao_qrs = st.number_input("Duração QRS (ms)", 0.0, 300.0, key="form_duracao_qrs_ms")
            intervalo_pr = st.number_input("Intervalo PR (ms)", 0.0, 300.0, key="form_intervalo_pr_ms")
            intervalo_qt = st.number_input("Intervalo QT (ms)", 0.0, 500.0, key="form_intervalo_qt_ms")
            eixo_p = st.number_input("Eixo P (graus)", -180.0, 180.0, key="form_eixo_p")

        segmento_st = st.text_input("Segmento ST (descrição livre)", key="form_segmento_st")
        onda_t = st.text_input("Onda T (descrição livre)", key="form_onda_t")

        has_pred_signal = "pred_signal_matrix" in st.session_state
        if not has_pred_signal:
            st.subheader("Sinal (opcional, se não subiu PDF com traçado)")
            record_id = st.text_input(
                "ID de um registro já presente no dataset para reutilizar o sinal "
                "(ex: ECG_D125CDFABC82)", "",
            )
        else:
            record_id = ""
            st.caption(" Usando o traçado extraído do PDF acima para as features de sinal.")

        #Threshold
        #threshold = st.slider("Limiar de sugestão (probabilidade mínima)", 0.1, 0.9, 0.0)
        threshold = 0.0
        if st.button(" Sugerir orientações", type="primary"):
            row = {
                "peso_kg_num": peso, "idade_anos": idade,
                "duracao_p_ms_num": np.nan, "intervalo_pr_ms_num": intervalo_pr,
                "duracao_qrs_ms_num": duracao_qrs, "intervalo_qt_ms_num": intervalo_qt,
                "amp_p_mv_num": np.nan, "amp_q_mv_num": np.nan,
                "amp_r_mv_num": np.nan, "amp_s_mv_num": np.nan,
                "fc_min_bpm_num": fc_min, "fc_media_bpm_num": fc_media, "fc_max_bpm_num": fc_max,
                "eixo_p_num": eixo_p, "eixo_qrs_num": eixo_qrs,
                "especie_cao": int(especie == "Cão"), "sexo_femea": int(sexo == "Fêmea"),
            }
            for kw in KEYWORDS:
                row[f"segmento_st_{kw}"] = int(kw in segmento_st.lower())
                row[f"onda_t_{kw}"] = int(kw in onda_t.lower())

            plot_matrix, plot_quality, plot_sr = None, None, 591.0
            model_feature_groups = set(st.session_state.get("feature_groups", []))
            if has_pred_signal:
                from src.features import LEAD_NAMES
                from scipy.signal import find_peaks
                matrix = st.session_state["pred_signal_matrix"]
                quality = st.session_state["pred_signal_quality"]
                plot_matrix, plot_quality = matrix, quality
                plot_sr = st.session_state.get("pred_signal_sr", 591.0) or 591.0
                for i, lead in enumerate(LEAD_NAMES):
                    if i >= matrix.shape[0]:
                        continue
                    vals = matrix[i][quality[i]] if quality[i].any() else matrix[i][~np.isnan(matrix[i])]
                    if vals.size:
                        row[f"sig_{lead}_mean"] = float(np.mean(vals))
                        row[f"sig_{lead}_std"] = float(np.std(vals))
                d2_idx = LEAD_NAMES.index("D2")
                if d2_idx < matrix.shape[0]:
                    d2 = matrix[d2_idx][~np.isnan(matrix[d2_idx])]
                    if d2.size > 50:
                        height = np.nanmean(d2) + 1.5 * np.nanstd(d2)
                        peaks, _ = find_peaks(d2, height=height, distance=30)
                        if len(peaks) > 2:
                            rr = np.diff(peaks)
                            row["hrv_rr_mean"] = float(np.mean(rr))
                            row["hrv_rr_std"] = float(np.std(rr))
                            row["hrv_n_peaks"] = len(peaks)
                if "signal_delineation" in model_feature_groups:
                    from src.delineation import delineation_features_from_matrix
                    with st.spinner("Delineando ondas P/QRS/T por batimento..."):
                        row.update(delineation_features_from_matrix(matrix, quality, plot_sr, LEAD_NAMES))
            elif record_id:
                row.update(signal_features(st.session_state.dataset_dir, record_id))
                if "signal_delineation" in model_feature_groups:
                    from src.features import delineation_features
                    try:
                        from src.data_loader import load_clinical_database as _lcd
                        _row = _lcd(st.session_state.dataset_dir).set_index("ID").loc[record_id]
                        sr_for_delin = _row.get("sampling_rate_hz", 591.0)
                    except Exception:
                        sr_for_delin = 591.0
                    with st.spinner("Delineando ondas P/QRS/T por batimento..."):
                        row.update(delineation_features(st.session_state.dataset_dir, record_id, sr_for_delin))
                try:
                    from src.data_loader import load_signal
                    plot_matrix, plot_quality = load_signal(st.session_state.dataset_dir, record_id)
                except FileNotFoundError:
                    pass

            X_new = pd.DataFrame([row])
            X_new = X_new.reindex(columns=st.session_state.feature_cols)

            preds = predict_multilabel(st.session_state.models, st.session_state.imputer, X_new)
            preds = preds.iloc[0].sort_values(ascending=False)

            st.subheader("Resultado")
            st.warning(DISCLAIMER)

            
            found_any = False
            for label, proba in preds.items():
                if proba >= threshold:
                    found_any = True
                    with st.expander(f"**{label}** — probabilidade {proba:.0%}", expanded=True):
                        st.write(get_orientation(label))
            if not found_any:
                st.info("Nenhuma categoria ultrapassou o limiar definido. Traçado sugerido como dentro do padrão, mas revisão manual permanece recomendada.")

            if plot_matrix is not None:
                st.subheader(" Traçado do ECG (evidência visual)")
                use_delin = "signal_delineation" in model_feature_groups
                if use_delin:
                    st.caption(
                        "Sinal usado pelo modelo, com as ondas P (verde), QRS "
                        "(azul) e T (roxo) delineadas por batimento — evidência "
                        "direta do que embasou as durações/intervalos usados na "
                        "previsão. A grade de 12 derivações ajuda a conferir eixo "
                        "elétrico e morfologia além do ritmo."
                    )
                    from src.signal_plots import plot_delineated_beats, plot_lead_grid
                    with st.spinner("Delineando ondas para o gráfico..."):
                        fig_rhythm, beat_tbl = plot_delineated_beats(plot_matrix, plot_quality, lead="D2", sr_hz=plot_sr)
                    if fig_rhythm is not None:
                        st.pyplot(fig_rhythm)
                    if beat_tbl is not None and not beat_tbl.empty:
                        with st.expander("Tabela por batimento (durações/intervalos em ms)"):
                            st.dataframe(beat_tbl, width='stretch', hide_index=True)
                else:
                    st.caption(
                        "Sinal usado pelo modelo, para conferência manual. A tira de "
                        "ritmo com picos R marcados apoia diretamente categorias de "
                        "ritmo/frequência (arritmia sinusal, parada sinusal, "
                        "marcapasso migratório); a grade de 12 derivações ajuda a "
                        "conferir eixo elétrico e morfologia. Ative o grupo de "
                        "features 'Delineação de onda P/QRS/T' no treino para ver "
                        "as ondas marcadas aqui em vez de só os picos R."
                    )
                    from src.signal_plots import plot_rhythm_strip, plot_lead_grid
                    fig_rhythm = plot_rhythm_strip(plot_matrix, plot_quality, lead="D2", sr_hz=plot_sr)
                    if fig_rhythm is not None:
                        st.pyplot(fig_rhythm)
                fig_grid = plot_lead_grid(plot_matrix, plot_quality, sr_hz=plot_sr)
                if fig_grid is not None:
                    with st.expander("Ver as 12 derivações"):
                        st.pyplot(fig_grid)
            elif has_pred_signal is False and not record_id:
                st.caption("Nenhum sinal foi coletado para este exame — sem traçado para exibir como evidência.")

# ------------------------------------------------------------------ SOBRE
with tab_about:
    st.markdown(f"""
### Como funciona

1. **Treinamento**: para cada categoria diagnóstica com amostras suficientes,
   um classificador (Random Forest balanceado) é treinado para prever se
   aquele padrão está presente. Você escolhe quais grupos de dados entram
   no treino (laudo estruturado, palavras-chave de ST/onda T, estatísticas
   do sinal bruto, variabilidade de FC).

2. **Estratégia de três níveis** para lidar com o desbalanceamento do
   dataset (poucos exames por categoria rara):
   - Categorias com amostras suficientes → previsão individual.
   - Categorias raras → agrupadas em um sinalizador genérico de "achado
     pouco frequente".
   - Categorias raríssimas (1–2 exemplos) → excluídas do treinamento por
     não haver base estatística mínima.

3. **Por que o laudo completo (`conclusao`) não é usado como entrada**:
   a coluna de categorias foi originalmente extraída desse texto — usá-lo
   como feature ensinaria o modelo a "ler a resposta" em vez de aprender
   um padrão clínico real.

4. **Adicionar exames via PDF**: além de extrair campos clínicos do
   laudo, o app também converte as páginas de traçado do PDF em sinal
   `.npy` — usando a MESMA lógica de visão computacional (máscara de cor
   vermelha, detecção de faixas, conversão px→mV) que gerou o dataset
   original. Isso permite ampliar o dataset de treinamento com novos
   exames, não só usá-los para uma previsão pontual.

5. **Modelos treinados são salvos em disco** (pasta `models/`), com um
   histórico de quando cada um foi treinado, quantos exames e quais
   grupos de features foram usados — não é necessário retreinar a cada
   vez que o app é reaberto.

6. **Orientações sugeridas** são textos pré-cadastrados por categoria,
   editáveis em `src/orientations.py`, sempre apresentados como apoio à
   decisão do especialista.

{DISCLAIMER}
""")

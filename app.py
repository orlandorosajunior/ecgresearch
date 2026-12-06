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
from src.auth import authenticate, change_password, list_users, users_in_secrets, secrets_toml_entry, ROLES, MIN_PASSWORD_LEN
from src.data_quality import find_possible_duplicate_animals
from src.validation import comparar_laudo_vs_sinal

st.set_page_config(page_title="ECG Vet Advisor", layout="wide")

DATASET_DIR_DEFAULT = "data/ecg_professional_dataset"
MODELS_DIR_DEFAULT = "models"

if "trained" not in st.session_state:
    st.session_state.trained = False


def _activate_signal_companion(registry_dir, run_id):
    """Carrega (se existir) o modelo de duas etapas "sem laudo" que acompanha
    o treinamento `run_id`, para analisar exames SEM laudo."""
    st.session_state.sig_companion = model_registry.load_signal_companion(registry_dir, run_id)

# ------------------------------------------------------------------ LOGIN
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
    st.session_state.auth_role = None
    st.session_state.auth_nome = None

if st.session_state.auth_user is None:
    st.title("ECG Vet Advisor — Login")
    st.caption(
        "Acesso restrito. Peça suas credenciais ao administrador do sistema "
        "(perfil **treinador**, com acesso ao treinamento, ou **usuario**, "
        "que só analisa novos exames com o último modelo treinado)."
    )
    with st.form("login_form"):
        login_user = st.text_input("Usuário")
        login_pass = st.text_input("Senha", type="password")
        login_submitted = st.form_submit_button("Entrar")
    if login_submitted:
        try:
            result = authenticate(login_user, login_pass)
        except RuntimeError as e:
            # st.error mostra o texto; uma exceção não tratada é censurada no Streamlit Cloud
            st.error(str(e))
            st.stop()
        if result:
            st.session_state.auth_user = result["username"]
            st.session_state.auth_role = result["role"]
            st.session_state.auth_nome = result["nome"]
            st.rerun()
        else:
            st.error("Usuário ou senha inválidos.")
    st.stop()

is_treinador = st.session_state.auth_role == "treinador"

with st.sidebar:
    st.caption(f"Versão do código: 2026-12-01 (barra de progresso) — {os.path.dirname(os.path.abspath(__file__))}")
    st.caption(
        f"**{st.session_state.auth_nome}** "
        f"({'treinador' if is_treinador else 'usuário'})"
    )
    if st.button("Sair"):
        for k in ("auth_user", "auth_role", "auth_nome"):
            st.session_state[k] = None
        st.session_state.trained = False
        st.rerun()

st.title("ECG Vet Advisor — Apoio à decisão em ECG veterinário")
st.caption(
    "Sugestão de orientações clínicas com base em medidas de ECG de cães e "
    "gatos. Ferramenta de apoio — não substitui avaliação especializada."
)

# Quem não é treinador nunca treina nada: carregamos automaticamente o
# modelo mais recente do histórico (models/history.json) assim que
# fizer login, para que a aba de análise já funcione de imediato.
if not is_treinador and not st.session_state.trained:
    runs = model_registry.list_runs(MODELS_DIR_DEFAULT)
    if runs:
        latest = runs[0]  # list_runs já ordena do mais recente para o mais antigo
        models, imputer, meta = model_registry.load_run(MODELS_DIR_DEFAULT, latest["run_id"])
        st.session_state.trained = True
        st.session_state.models = models
        st.session_state.imputer = imputer
        st.session_state.feature_cols = meta["feature_cols"]
        st.session_state.feature_groups = meta["feature_groups"]
        st.session_state.metrics = meta.get("metrics", {})
        st.session_state.dataset_dir = DATASET_DIR_DEFAULT
        st.session_state["last_run_id"] = latest["run_id"]
        _activate_signal_companion(MODELS_DIR_DEFAULT, latest["run_id"])

if is_treinador:
    tab_train, tab_predict, tab_users, tab_about = st.tabs(
        ["Treinar modelo", "Analisar novo exame", "Usuários e senhas", "Sobre"])
else:
    tab_train = tab_users = None
    tab_predict, tab_about = st.tabs(["Analisar novo exame", "Sobre"])

# Windows local: usa o Poppler empacotado na pasta do projeto. Em Linux
# (Streamlit Cloud), o poppler-utils do sistema (packages.txt) fica no PATH.
poppler_path = r".\poppler\Library\bin" if (os.name == "nt" and os.path.isdir(r".\poppler\Library\bin")) else None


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
                "o caminho da pasta `bin` no campo 'Configuração' na barra "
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
if is_treinador:
  with tab_train:
    st.subheader("1. Dataset")
    dataset_dir = st.text_input("Pasta do dataset", DATASET_DIR_DEFAULT)
    models_dir = st.text_input("Pasta para salvar modelos treinados", MODELS_DIR_DEFAULT)

    if not os.path.isdir(dataset_dir):
        st.error(f"Pasta não encontrada: {dataset_dir}")
    else:
        # ---------------------------------------------------- ADICIONAR PDF
        with st.expander("Adicionar novo exame ao dataset a partir de um PDF"):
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

                if st.button("Adicionar este exame ao dataset", type="primary"):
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

        # ---------------------------------------------------- QUALIDADE DOS DADOS
        st.subheader("2. Possíveis exames repetidos do mesmo animal")
        st.caption(
            "O dataset não tem um ID de animal — o `ID` é por EXAME (hash do PDF). "
            "Se o mesmo animal fez ECG mais de uma vez, os exames têm IDs diferentes "
            "e nada os liga; se um cair em treino e outro em teste na validação "
            "cruzada, a métrica fica otimista demais. A tabela abaixo é uma "
            "**estimativa heurística** (perfil clínico quase idêntico), não uma "
            "certeza — revise manualmente antes de agir sobre ela."
        )
        duplicados_df = find_possible_duplicate_animals(df)
        if duplicados_df.empty:
            st.caption("Nenhum par de exames com perfil clínico quase idêntico foi encontrado.")
        else:
            st.dataframe(duplicados_df, width='stretch', hide_index=True)

        # ---------------------------------------------------- SELEÇÃO DE FEATURES
        st.subheader("3. Quais dados usar no treinamento")
        selected_groups = []
        for key, description in FEATURE_GROUPS.items():
            checked = st.checkbox(description, value=True, key=f"fg_{key}")
            if checked:
                selected_groups.append(key)
        if not selected_groups:
            st.warning("Selecione ao menos um grupo de features para treinar.")

        run_label = st.text_input("Nome/etiqueta para este treinamento (opcional)", "")

        GRUPOS_SINAL = ("signal_stats", "signal_hrv", "signal_delineation")
        GRUPOS_LAUDO = ("clinical_numeric", "text_st_t")

        def _treinar(feature_groups, sufixo_label="", com_companion=True, barra=None, faixa=(0.0, 1.0)):
            """Monta X/Y para os grupos dados, treina e salva no histórico.
            Usada tanto pelo botão normal quanto pela ablação abaixo, para
            garantir que os dois caminhos fiquem sempre consistentes.
            Mostra uma barra de progresso (própria, ou a recebida em `barra`
            ocupando a `faixa` dela)."""
            import time
            propria = barra is None
            if propria:
                barra = st.progress(0.0, text="Iniciando treinamento...")
            t0 = time.time()

            usa_laudo_ = any(g in GRUPOS_LAUDO for g in feature_groups)
            tem_sinal_ = any(g in GRUPOS_SINAL for g in feature_groups)
            fazer_comp = com_companion and usa_laudo_ and tem_sinal_
            # (nome, peso) — extração de sinal é a etapa mais lenta
            etapas = [("Extraindo features do sinal", 30 if tem_sinal_ else 2),
                      ("Treinando e validando o modelo principal", 12)]
            if fazer_comp:
                etapas += [("Extraindo features para o modelo sem laudo", 30),
                           ("Etapa 1 (estimar medidas do laudo)", 6),
                           ("Treinando e validando o modelo sem laudo", 12)]
            etapas += [("Salvando", 1)]
            tot_w = float(sum(w for _, w in etapas))
            ini_w = {}
            acc = 0.0
            for nome, w in etapas:
                ini_w[nome] = acc
                acc += w
            peso = dict(etapas)

            def _cb(nome):
                def f(feito, total):
                    frac_local = feito / total if total else 1.0
                    frac = (ini_w[nome] + peso[nome] * frac_local) / tot_w
                    dec = time.time() - t0
                    resto = f" — ~{max(dec / frac - dec, 0) / 60:.1f} min restantes" if frac > 0.05 else ""
                    barra.progress(faixa[0] + (faixa[1] - faixa[0]) * min(frac, 1.0),
                                   text=f"{nome}: {feito}/{total} ({frac:.0%} do total){resto}")
                return f

            X = build_feature_table(df, dataset_dir, feature_groups=feature_groups,
                                    progress=_cb("Extraindo features do sinal"))
            Y = build_label_matrix(df, tier1)
            if tier2:
                Y[GROUPED_LABEL] = build_grouped_flag(df, tier2)
            X, Y = X.align(Y, join="inner", axis=0)
            especie_por_id = df.set_index("ID")["especie"].reindex(X.index)

            models, metrics, imputer = train_multilabel(X, Y, species=especie_por_id,
                                                        progress=_cb("Treinando e validando o modelo principal"))

            # Modelo "só sinal" que acompanha este treinamento: permite, depois,
            # analisar um exame novo SEM laudo usando apenas as características
            # medidas no traçado. Só faz sentido quando o treino principal usa
            # laudo E sinal (se já for só sinal, o próprio modelo serve).
            companion = None
            grupos_sinal_sel = [g for g in feature_groups if g in GRUPOS_SINAL]
            usa_laudo = any(g in GRUPOS_LAUDO for g in feature_groups)
            if com_companion and usa_laudo and grupos_sinal_sel:
                from src.two_stage import train_stage1, MEASURE_COLS, DEMOGRAPHIC_COLS
                X_sig = build_feature_table(df, dataset_dir, feature_groups=grupos_sinal_sel,
                                            progress=_cb("Extraindo features para o modelo sem laudo"))
                alvos = df.set_index("ID")[MEASURE_COLS]
                s1_models, s1_metrics, oof = train_stage1(X_sig, alvos, progress=_cb("Etapa 1 (estimar medidas do laudo)"))
                demo = build_feature_table(df, dataset_dir, feature_groups=["clinical_numeric"])[DEMOGRAPHIC_COLS]
                X2 = pd.concat([demo, X_sig, oof], axis=1).reindex(X_sig.index)
                X2, Y2 = X2.align(Y, join="inner", axis=0)
                m2, met2, imp2 = train_multilabel(X2, Y2, species=especie_por_id,
                                                  progress=_cb("Treinando e validando o modelo sem laudo"))
                companion = {
                    "models": m2, "imputer": imp2, "feature_cols": list(X2.columns),
                    "feature_groups": grupos_sinal_sel, "metrics": met2,
                    "stage1_models": s1_models, "stage1_feature_cols": list(X_sig.columns),
                    "stage1_metrics": s1_metrics,
                }

            _cb("Salvando")(0, 1)
            rotulo_final = (run_label + sufixo_label) if run_label else (sufixo_label.strip() or "")
            run_id = model_registry.save_run(
                models_dir, models, imputer, list(X.columns), feature_groups,
                metrics, len(df), tier1, tier2, label=rotulo_final,
                signal_companion=companion,
            )
            _cb("Salvando")(1, 1)
            if propria:
                barra.progress(1.0, text=f"Treinamento concluído em {(time.time() - t0) / 60:.1f} min.")
            return models, metrics, imputer, X, run_id

        def _mostrar_metricas(metrics, titulo):
            from src.model import MACRO_F1_KEY
            macro_f1 = metrics.get(MACRO_F1_KEY, {}).get("f1", float("nan"))
            macro_f1_txt = f"{macro_f1:.2f}" if macro_f1 == macro_f1 else "N/A"
            st.markdown(f"**{titulo}** — macro-F1: `{macro_f1_txt}`")

            linhas = [
                {
                    "Categoria": cat, "N. positivos": m["n_positivos"],
                    "Precisão": m["precisao"], "Sensibilidade": m["sensibilidade"],
                    "Especificidade": m["especificidade"], "F1": m["f1"],
                    "AUC-PR": m["auc_pr"], "Aviso": m["aviso"],
                }
                for cat, m in metrics.items() if cat != MACRO_F1_KEY
            ]
            st.dataframe(
                pd.DataFrame(linhas), width='stretch', hide_index=True,
                column_config={
                    "Categoria": st.column_config.TextColumn(width="large"),
                    "Precisão": st.column_config.NumberColumn(format="%.2f"),
                    "Sensibilidade": st.column_config.NumberColumn(format="%.2f"),
                    "Especificidade": st.column_config.NumberColumn(format="%.2f"),
                    "F1": st.column_config.NumberColumn(format="%.2f"),
                    "AUC-PR": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            linhas_especie = [
                {"Categoria": cat, "Espécie": especie, **vals}
                for cat, m in metrics.items() if cat != MACRO_F1_KEY and "por_especie" in m
                for especie, vals in m["por_especie"].items()
            ]
            if linhas_especie:
                with st.expander("Métricas separadas por espécie (gatos à parte — poucos exames)"):
                    st.dataframe(pd.DataFrame(linhas_especie), width='stretch', hide_index=True)
            st.caption(
                "Sensibilidade/especificidade/F1 vêm de validação cruzada estratificada "
                "no limiar 0,5; AUC-PR não depende de limiar e é a métrica mais "
                "confiável para rótulos raros. Categorias com poucos positivos têm "
                "métricas instáveis — trate-as com cautela, não como desempenho garantido."
            )

        if st.button("Treinar modelo", type="primary", disabled=not selected_groups):
            models, metrics, imputer, X, run_id = _treinar(selected_groups)

            st.session_state.trained = True
            st.session_state.models = models
            st.session_state.imputer = imputer
            st.session_state.feature_cols = list(X.columns)
            st.session_state.feature_groups = selected_groups
            st.session_state.metrics = metrics
            st.session_state.dataset_dir = dataset_dir
            st.session_state["last_run_id"] = run_id
            _activate_signal_companion(models_dir, run_id)

            st.success(f"Modelo treinado e salvo (run `{run_id}`).")
            st.subheader("4. Métricas por categoria (validação cruzada)")
            _mostrar_metricas(metrics, "Treinamento atual (com laudo)")
            _c = st.session_state.get("sig_companion")
            if _c:
                st.markdown("**Modelo sem laudo (duas etapas) treinado junto**")
                st.caption("Etapa 1: quão bem o sinal estima cada medida do laudo (erro vs. chutar a mediana; "
                           "só ajuda se o erro for menor que o da mediana).")
                st.dataframe(pd.DataFrame([
                    {"Medida": k, "N": v["n"], "Erro médio (MAE)": v["mae"],
                     "MAE chutando mediana": v["mae_baseline"], "Correlação": v["correlacao"]}
                    for k, v in _c["stage1_metrics"].items()]),
                    hide_index=True, width='stretch')
                _mostrar_metricas(_c_metrics := model_registry.list_runs(models_dir)[0]["signal_companion"]["metrics"],
                                  "Etapa 2 — diagnóstico sem laudo")

        st.divider()
        st.subheader("Ablação: laudo completo × somente sinal")
        st.caption(
            "A justificativa do projeto é dar apoio quando falta um especialista — "
            "mas o laudo estruturado (FC, eixo, durações, ST/T) já é produzido por "
            "um especialista. Este botão treina duas configurações de controle para "
            "medir o cenário de uso real: **(A)** todos os grupos de features (com "
            "laudo) e **(B)** somente os grupos vindos do sinal bruto "
            "(signal_stats/signal_hrv/signal_delineation), sem nenhum dado do laudo. "
            "Se B tiver desempenho razoável em algum rótulo, isso sustenta a "
            "triagem sem especialista para esse rótulo; se não tiver, o "
            "enquadramento do sistema precisa mudar (ex: apoio ao próprio laudista)."
        )
        if st.button("Rodar ablação (A × B)"):
            grupos_sinal = [g for g in ("signal_stats", "signal_hrv", "signal_delineation") if g in FEATURE_GROUPS]
            if not grupos_sinal:
                st.error("Nenhum grupo de sinal disponível para a ablação.")
            else:
                barra_abl = st.progress(0.0, text="Ablação: configuração A (com laudo)...")
                _, metrics_a, _, _, run_id_a = _treinar(list(FEATURE_GROUPS.keys()), " (ablação A: com laudo)",
                                                        com_companion=False, barra=barra_abl, faixa=(0.0, 0.5))
                _, metrics_b, _, _, run_id_b = _treinar(grupos_sinal, " (ablação B: só sinal)",
                                                        com_companion=False, barra=barra_abl, faixa=(0.5, 1.0))
                barra_abl.progress(1.0, text="Ablação concluída.")
                st.success(f"Ablação concluída — runs `{run_id_a}` (A) e `{run_id_b}` (B) salvos no histórico.")
                col_a, col_b = st.columns(2)
                with col_a:
                    _mostrar_metricas(metrics_a, "A — todos os grupos (com laudo)")
                with col_b:
                    _mostrar_metricas(metrics_b, "B — só sinal (sem especialista)")

        # ---------------------------------------------------- VALIDAÇÃO LAUDO x SINAL
        st.divider()
        st.subheader("Validação: laudo (especialista) × sinal (automático)")
        st.caption(
            "Esta é a peça que sustenta usar o modelo 'B' (só sinal) em produção: "
            "para cada exame, compara o valor que o especialista mediu e escreveu "
            "no laudo com o valor que o sistema estima sozinho a partir do traçado "
            "(FC por variabilidade de picos R, e durações/intervalos pela delineação "
            "P/QRS/T). Quanto mais próximos — maior a correlação, menor o erro "
            "(MAE) — mais forte é o argumento de que o sistema pode 'medir' esse "
            "exame sem um especialista por perto. A comparação é feita grandeza a "
            "grandeza, não substitui a ablação acima (que testa a CATEGORIA final)."
        )
        if st.button("Rodar comparação laudo × sinal"):
            with st.spinner("Extraindo HRV e delineação de cada exame para comparar com o laudo..."):
                tabela_longa, tabela_resumo = comparar_laudo_vs_sinal(df, dataset_dir)
            st.session_state["validacao_tabela_resumo"] = tabela_resumo
            st.session_state["validacao_tabela_longa"] = tabela_longa

        if "validacao_tabela_resumo" in st.session_state:
            st.dataframe(
                st.session_state["validacao_tabela_resumo"], width='stretch', hide_index=True,
                column_config={
                    "Correlação": st.column_config.NumberColumn(format="%.2f"),
                    "MAE": st.column_config.NumberColumn(format="%.1f"),
                    "Viés médio (sinal - laudo)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
            with st.expander("Ver comparação exame a exame (tabela longa)"):
                st.dataframe(st.session_state["validacao_tabela_longa"], width='stretch', hide_index=True)

        # ---------------------------------------------------- HISTÓRICO
        st.subheader("5. Histórico de treinamentos")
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
            if st.button("Carregar este modelo"):
                run_id = options[chosen_label]
                models, imputer, meta = model_registry.load_run(models_dir, run_id)
                st.session_state.trained = True
                st.session_state.models = models
                st.session_state.imputer = imputer
                st.session_state.feature_cols = meta["feature_cols"]
                st.session_state.feature_groups = meta["feature_groups"]
                st.session_state.metrics = meta.get("metrics", {})
                st.session_state.dataset_dir = dataset_dir
                st.session_state["last_run_id"] = run_id
                _activate_signal_companion(models_dir, run_id)
                st.success(f"Modelo `{run_id}` carregado — {meta['n_features']} features, {meta['dataset_size']} exames no treino.")

            st.markdown("**Excluir treinamentos antigos**")
            to_delete = st.multiselect("Treinamentos a excluir (ação permanente)", list(options.keys()), key="runs_to_delete")
            confirma = st.checkbox("Confirmo que quero excluir os treinamentos selecionados", key="confirma_exclusao")
            if st.button("Excluir selecionados", disabled=not (to_delete and confirma)):
                ids = [options[k] for k in to_delete]
                for rid in ids:
                    model_registry.delete_run(models_dir, rid)
                if st.session_state.get("last_run_id") in ids:
                    for k in ("trained", "models", "imputer", "metrics", "sig_companion", "last_run_id"):
                        st.session_state.pop(k, None)
                    st.session_state.trained = False
                st.session_state.pop("runs_to_delete", None)
                st.session_state.pop("confirma_exclusao", None)
                st.success(f"{len(ids)} treinamento(s) excluído(s).")
                st.rerun()

# ---------------------------------------------------------------- USUÁRIOS
if is_treinador:
  with tab_users:
    # ---------------------------------------------------- USUÁRIOS
    st.subheader("Usuários e senhas")
    _usuarios = list_users()
    st.dataframe(
        pd.DataFrame([{"Usuário": u, "Nome": v["nome"], "Perfil": v["role"]} for u, v in _usuarios.items()]),
        hide_index=True, width='stretch',
    )
    if users_in_secrets():
        st.info(
            "Os usuários deste app vêm dos secrets do Streamlit (armazenamento permanente). "
            "Para criar um usuário ou trocar uma senha, gere o trecho abaixo e cole nos secrets "
            "(Manage app > Settings > Secrets), substituindo a seção [users.<login>] correspondente."
        )
        with st.form("form_gerar_toml"):
            g_user = st.text_input("Login")
            g_nome = st.text_input("Nome")
            g_role = st.selectbox("Perfil", list(ROLES))
            g_pass = st.text_input(f"Senha (mín. {MIN_PASSWORD_LEN} caracteres)", type="password")
            if st.form_submit_button("Gerar trecho para os secrets"):
                if not g_user.strip() or len(g_pass) < MIN_PASSWORD_LEN:
                    st.error(f"Informe o login e uma senha com pelo menos {MIN_PASSWORD_LEN} caracteres.")
                else:
                    st.code(secrets_toml_entry(g_user.strip(), g_pass, g_role, g_nome), language="toml")
                    st.caption("O trecho contém apenas o hash da senha, não a senha. Depois de salvar os secrets, o app reinicia com a nova configuração.")
    else:
        st.caption("Usuários gravados em config/users.json. Em hospedagem com disco temporário (Streamlit Cloud), "
                   "esse arquivo volta ao padrão a cada reinício; use os secrets (veja o README).")
        with st.form("form_trocar_senha", clear_on_submit=True):
            alvo = st.selectbox("Usuário", list(_usuarios.keys()))
            nova = st.text_input(f"Nova senha (mín. {MIN_PASSWORD_LEN} caracteres)", type="password")
            nova2 = st.text_input("Repita a nova senha", type="password")
            if st.form_submit_button("Trocar senha"):
                if nova != nova2:
                    st.error("As senhas não coincidem.")
                else:
                    try:
                        change_password(alvo, nova)
                        st.success(f"Senha de `{alvo}` alterada. O usuário deve entrar com a nova senha no próximo acesso.")
                    except ValueError as e:
                        st.error(str(e))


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
        # Um modelo treinado só com grupos de sinal (ex: ablação "B" da aba de
        # treino) não usa NENHUM campo do laudo estruturado — é o cenário real
        # de triagem sem especialista disponível: o laudo deixa de ser entrada
        # e passa a ser o que o sistema está tentando reproduzir (a saída).
        # Para esse modelo, não faz sentido exigir laudo nem mostrar o
        # formulário clínico como obrigatório.
        _model_needs_laudo = bool({"clinical_numeric", "text_st_t"} & set(st.session_state.get("feature_groups", [])))

        defaults = {
            "especie": "Cão", "sexo": "Fêmea", "peso_kg": 10.0, "idade_anos": 5.0,
            "fc_min_bpm": 70.0, "fc_media_bpm": 90.0, "fc_max_bpm": 110.0,
            "eixo_qrs": 60.0, "duracao_qrs_ms": 55.0, "intervalo_pr_ms": 90.0,
            "intervalo_qt_ms": 200.0, "eixo_p": 0.0, "segmento_st": "", "onda_t": "",
        }
        for k, v in defaults.items():
            st.session_state.setdefault(f"form_{k}", v)
        st.session_state.setdefault("pred_laudo_loaded_for", None)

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
            st.caption("O modelo ativo não usa features de sinal — extrair o traçado aqui não vai mudar a previsão, mas fica salvo caso você troque de modelo.")

        uploaded_pdf = st.file_uploader("PDF do laudo do novo exame", type=["pdf"])
        process_clicked = st.button("Processar PDF", disabled=uploaded_pdf is None)

        if process_clicked and uploaded_pdf is not None:
            tmp_path = _save_upload_to_tmp(uploaded_pdf)
            st.session_state["last_pdf_name"] = uploaded_pdf.name
            # Cada "Processar PDF" reavalia se os dados clínicos vêm de um
            # laudo real — evita que a suspeita de dados carregados sobreviva
            # de um exame anterior quando o usuário desmarca a coleta do laudo.
            st.session_state["pred_laudo_loaded_for"] = None
            # A confirmação manual valia para o paciente ANTERIOR: não pode
            # sobreviver a um novo PDF (senão dados velhos seriam usados).
            st.session_state["pred_manual_confirmado"] = False

            if extract_laudo:
                from src.pdf_extractor import parse_laudo_pdf
                with st.spinner("Lendo PDF e reconhecendo campos..."):
                    form_values, raw_fields, raw_text = parse_laudo_pdf(tmp_path)
                st.session_state["last_pdf_text"] = raw_text
                for k, v in form_values.items():
                    if v is not None and v == v:
                        st.session_state[f"form_{k}"] = v
                if form_values:
                    st.session_state["pred_laudo_loaded_for"] = uploaded_pdf.name
                    st.success(f"{len(form_values)} campos clínicos reconhecidos no PDF. Confira abaixo — o reconhecimento é heurístico.")
                else:
                    st.warning("Nenhum campo clínico reconhecido — preencha manualmente abaixo.")
                with st.expander("Texto extraído do PDF (para conferência)"):
                    st.text(raw_text[:4000] if raw_text else "(nenhum texto extraído)")
            else:
                st.session_state.pop("last_pdf_text", None)
                # Limpa o formulário: valores de um exame anterior não podem
                # ficar na tela como se fossem deste paciente.
                for k, v in defaults.items():
                    st.session_state[f"form_{k}"] = v
                st.warning(
                    "Você optou por **não** coletar os campos do laudo (texto) deste PDF. "
                    "Os campos do laudo foram limpos e serão **ignorados**: a análise usará "
                    "só o traçado do ECG (modo sem laudo). Para usar o laudo, preencha-o e "
                    "marque a confirmação no formulário."
                )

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

        if not _model_needs_laudo:
            st.info(
                "O modelo ativo foi treinado **só com grupos de sinal** — não usa "
                "nenhum campo do laudo estruturado. Este é o cenário de triagem sem "
                "especialista: o formulário clínico abaixo fica **recolhido e é "
                "ignorado** na previsão; o laudo aqui é a saída do sistema, não a "
                "entrada."
            )
        _form_em_uso = (st.session_state.get("pred_laudo_loaded_for") is not None
                        or bool(st.session_state.get("pred_manual_confirmado")))
        with st.expander("Dados do novo exame (laudo estruturado)", expanded=_model_needs_laudo and _form_em_uso):
            st.caption("Estes campos só são usados se o laudo foi carregado do PDF ou se você confirmar o "
                       "preenchimento manual abaixo. Caso contrário, são ignorados.")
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

            laudo_carregado = st.session_state.get("pred_laudo_loaded_for") is not None
            if laudo_carregado:
                st.caption(f"Dados clínicos carregados do laudo: `{st.session_state['pred_laudo_loaded_for']}`.")
            manual_confirmado = st.checkbox(
                "Confirmo que preenchi/revisei manualmente os dados clínicos acima para **este** paciente",
                key="pred_manual_confirmado",
                value=laudo_carregado,
                disabled=not _model_needs_laudo,
            )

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


        # Escolha do modelo a usar nesta análise:
        #  - com laudo (carregado do PDF ou confirmado manualmente) -> modelo completo;
        #  - sem laudo -> modelo "só sinal" que acompanha o treinamento, que lê
        #    apenas as características medidas no traçado e sugere o diagnóstico.
        tem_companion = st.session_state.get("sig_companion") is not None
        usar_laudo = _model_needs_laudo and (laudo_carregado or manual_confirmado)
        modo_sinal = (not _model_needs_laudo) or (not usar_laudo)
        if modo_sinal and _model_needs_laudo and not tem_companion:
            laudo_ok = False
            st.error(
                "Este treinamento foi feito com dados de laudo e não tem modelo "
                "'só sinal' acompanhante (foi treinado sem grupos de sinal, ou é um "
                "treinamento antigo). Para analisar um exame sem laudo, retreine "
                "marcando ao menos um grupo de sinal junto com os do laudo."
            )
        else:
            laudo_ok = True
            if modo_sinal and _model_needs_laudo:
                st.info(
                    "**Modo sem laudo:** as medidas do laudo (FC, QRS, PR, QT, eixos) serão "
                    "estimadas a partir do traçado e o diagnóstico sugerido a partir delas e "
                    "do sinal (modelo de duas etapas, treinado com os laudos). Os campos do laudo "
                    "são ignorados; informe abaixo, se souber, espécie, sexo, peso e idade. "
                    "Se tiver o laudo, processe o PDF com a coleta de laudo marcada para usar o modelo completo."
                )
        if modo_sinal and not has_pred_signal and not record_id:
            laudo_ok = False
            st.warning("Sem laudo, é preciso um traçado de ECG: processe um PDF com 'Coletar sinal do ECG' marcado.")

        usando_companion = modo_sinal and _model_needs_laudo and tem_companion
        demo_sinal = {}
        if usando_companion:
            st.markdown("**Dados do paciente (opcionais no modo sem laudo)**")
            st.caption("Deixe em 'Não informado' / 0 o que não souber — o modelo preenche com o valor típico do treino, "
                       "e a sugestão fica menos específica. Os campos do laudo acima são ignorados neste modo.")
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                demo_sinal["especie"] = st.selectbox("Espécie", ["Não informado", "Cão", "Gato"], key="sig_especie")
            with d2:
                demo_sinal["sexo"] = st.selectbox("Sexo", ["Não informado", "Fêmea", "Macho"], key="sig_sexo")
            with d3:
                demo_sinal["peso"] = st.number_input("Peso (kg) — 0 = não informado", 0.0, 100.0, 0.0, key="sig_peso")
            with d4:
                demo_sinal["idade"] = st.number_input("Idade (anos) — 0 = não informado", 0.0, 30.0, 0.0, key="sig_idade")
        if usando_companion:
            _comp = st.session_state.sig_companion
            ativo_models = _comp["models"]
            ativo_imputer = _comp["imputer"]
            ativo_cols = _comp["feature_cols"]
            ativo_groups = list(_comp["feature_groups"])
        else:
            ativo_models = st.session_state.models
            ativo_imputer = st.session_state.imputer
            ativo_cols = st.session_state.feature_cols
            ativo_groups = list(st.session_state.get("feature_groups", []))

        if st.button(" Sugerir orientações", type="primary", disabled=not laudo_ok):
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
            model_feature_groups = set(ativo_groups)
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
                from src.heart_rate import estimate_heart_rate
                _fc = estimate_heart_rate(matrix, quality, plot_sr, LEAD_NAMES)
                row["hrv_fc_media"] = _fc["fc_media_bpm"]
                row["hrv_fc_min"] = _fc["fc_min_bpm"]
                row["hrv_fc_max"] = _fc["fc_max_bpm"]
                d2_idx = LEAD_NAMES.index("D2")
                if d2_idx < matrix.shape[0]:
                    d2 = matrix[d2_idx][~np.isnan(matrix[d2_idx])]
                    if d2.size > 50:
                        height = np.nanmean(d2) + 1.5 * np.nanstd(d2)
                        # distância mínima em ms (120ms), não em amostras fixas
                        # — mesma correção aplicada em features.signal_features.
                        distancia_amostras = max(1, int(0.12 * plot_sr))
                        peaks, _ = find_peaks(d2, height=height, distance=distancia_amostras)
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

            medidas_estimadas = None
            medidas_diretas = set()
            if usando_companion:
                nan = float("nan")
                row["peso_kg_num"] = demo_sinal["peso"] or nan
                row["idade_anos"] = demo_sinal["idade"] or nan
                row["especie_cao"] = nan if demo_sinal["especie"] == "Não informado" else int(demo_sinal["especie"] == "Cão")
                row["sexo_femea"] = nan if demo_sinal["sexo"] == "Não informado" else int(demo_sinal["sexo"] == "Fêmea")
                # Etapa 1: estima, a partir do sinal, as medidas que o laudo traria.
                # Sobrescreve os valores do formulário (padrões genéricos) — em
                # modo sem laudo, só peso/idade/espécie/sexo vêm do formulário.
                from src.two_stage import predict_stage1
                X_s1 = pd.DataFrame([row]).reindex(columns=_comp["stage1_feature_cols"])
                medidas_estimadas = predict_stage1(_comp["stage1_models"], X_s1)
                from src.two_stage import aplicar_fc_direta
                medidas_estimadas, medidas_diretas = aplicar_fc_direta(
                    medidas_estimadas, row, colunas_etapa1=_comp["stage1_feature_cols"])
                row.update(medidas_estimadas)

            X_new = pd.DataFrame([row])
            X_new = X_new.reindex(columns=ativo_cols)

            preds = predict_multilabel(ativo_models, ativo_imputer, X_new)
            preds = preds.iloc[0].sort_values(ascending=False)

            st.subheader("Resultado")
            st.warning(DISCLAIMER)
            if medidas_estimadas:
                with st.expander("Medidas estimadas a partir do sinal (no lugar do laudo) — confira"):
                    nomes = {"fc_min_bpm_num": "FC mín (bpm)", "fc_media_bpm_num": "FC média (bpm)",
                             "fc_max_bpm_num": "FC máx (bpm)", "eixo_p_num": "Eixo P (°)",
                             "eixo_qrs_num": "Eixo QRS (°)", "duracao_qrs_ms_num": "Duração QRS (ms)",
                             "intervalo_pr_ms_num": "Intervalo PR (ms)", "intervalo_qt_ms_num": "Intervalo QT (ms)"}
                    st.dataframe(pd.DataFrame({"Medida": [nomes.get(k, k) for k in medidas_estimadas],
                                               "Valor": [round(v, 1) for v in medidas_estimadas.values()],
                                               "Origem": ["medida no traçado" if k in medidas_diretas else "estimada pelo modelo"
                                                          for k in medidas_estimadas]}),
                                 hide_index=True)
                    st.caption("A FC é medida direto no traçado quando há batimentos suficientes. As demais medidas são "
                               "estimativas aprendidas dos laudos do treino e têm erro grande (aproximam-se da média do "
                               "treino); confira com o traçado.")

            
            from src.model import LIMIAR_PADRAO, LIMIAR_MIN, LIMIAR_MAX
            metricas_ativas = _comp["metrics"] if usando_companion else st.session_state.get("metrics", {})
            sem_limiar = False
            linhas = []
            for label, proba in preds.items():
                lim = metricas_ativas.get(label, {}).get("limiar")
                if lim is None or lim != lim:
                    lim, sem_limiar = LIMIAR_PADRAO, True
                lim = float(np.clip(lim, LIMIAR_MIN, 0.95))
                nivel = "alta" if proba >= lim else ("média" if proba >= 0.5 * lim else "baixa")
                linhas.append({"Categoria": label, "Probabilidade": float(proba), "Limiar da categoria": lim, "Nível": nivel})
            tabela = pd.DataFrame(linhas)
            st.markdown("**Probabilidade por categoria** — o nível compara cada probabilidade com o limiar da PRÓPRIA categoria "
                        "(alta ≥ limiar; média ≥ metade do limiar). As escalas diferem entre categorias.")
            st.dataframe(tabela, hide_index=True, width='stretch', column_config={
                "Probabilidade": st.column_config.ProgressColumn(format="%.0f%%", min_value=0.0, max_value=1.0),
                "Limiar da categoria": st.column_config.NumberColumn(format="%.2f")})
            if sem_limiar:
                st.caption("Algumas categorias não têm limiar calibrado (treinamento antigo ou poucas amostras): usado 0,30. Retreine para calibrar.")
            for _, r in tabela.iterrows():
                if r["Nível"] in ("alta", "média"):
                    with st.expander(f"**{r['Categoria']}** — {r['Nível']} ({r['Probabilidade']:.0%})", expanded=(r["Nível"] == "alta")):
                        st.write(get_orientation(r["Categoria"]))
            if not (tabela["Nível"] != "baixa").any():
                st.info("Nenhuma categoria atingiu nível médio ou alto. Isso não descarta achados: revisão manual permanece recomendada.")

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

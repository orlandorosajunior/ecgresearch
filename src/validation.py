"""
validation.py
Compara as medidas registradas no laudo (especialista) com as mesmas
medidas estimadas automaticamente a partir do sinal bruto (HRV por picos
R + delineação P/QRS/T via neurokit2), exame a exame.

POR QUE ISSO IMPORTA — resolve a contradição entre a justificativa do
projeto (apoiar a triagem quando falta especialista) e o fato de o
modelo treinar sobre valores que só o especialista mede: a saída é
separar DUAS coisas que hoje estão misturadas.

  1) TREINAMENTO: usa tudo o que existir — laudo estruturado (padrão-
     ouro medido pelo especialista) + sinal bruto — para aprender a
     melhor associação possível com a categoria diagnóstica. É o
     treinamento "A" (todos os grupos) já existente na aba de treino.
  2) IMPLANTAÇÃO REAL (quando falta especialista): um novo exame chega
     só com o sinal medido (traçado), sem laudo nenhum. Nesse caso, o
     laudo deixa de ser ENTRADA do sistema e passa a ser o que o
     sistema tenta reproduzir — a SAÍDA. É o treinamento "B" (só sinal)
     já existente na aba de treino, usado com a aba "Analisar novo
     exame" sem marcar "Coletar campos do laudo".

Esta comparação quantifica quão perto a extração automática (sinal)
chega da medida humana (laudo) para as mesmas grandezas clínicas — é a
evidência que sustenta (ou não, grandeza a grandeza) usar o sinal
sozinho em produção. Não substitui a ablação de desempenho (A × B na
aba de treino); ela testa cada MEDIDA isoladamente, a ablação testa a
CATEGORIA final.
"""
import numpy as np
import pandas as pd

from .features import signal_features, delineation_features

# (nome de exibição, coluna do laudo estruturado, coluna derivada da delineação)
_COMPARACOES_DELINEACAO = [
    ("Duração QRS (ms)", "duracao_qrs_ms_num", "delin_duracao_qrs_ms_mean"),
    ("Duração P (ms)", "duracao_p_ms_num", "delin_duracao_p_ms_mean"),
    ("Intervalo PR (ms)", "intervalo_pr_ms_num", "delin_intervalo_pr_ms_mean"),
    ("Intervalo QT (ms)", "intervalo_qt_ms_num", "delin_intervalo_qt_ms_mean"),
]

N_MIN_PARA_RESUMO = 3


def comparar_laudo_vs_sinal(df: pd.DataFrame, dataset_dir: str):
    """Para cada exame com sinal válido, calcula os valores derivados do
    sinal (HRV + delineação) e devolve (tabela_longa, tabela_resumo):
      - tabela_longa: uma linha por (exame, grandeza), com o valor do
        laudo, o valor estimado do sinal e a diferença — para inspeção
        ou gráfico de dispersão.
      - tabela_resumo: uma linha por grandeza, com quantos exames deram
        para comparar, correlação, erro absoluto médio (MAE) e viés
        médio (sinal - laudo)."""
    has_sr = "sampling_rate_hz" in df.columns
    linhas = []
    for _, row in df.iterrows():
        rid = row["ID"]
        sr_hz = row["sampling_rate_hz"] if has_sr else 591.0
        if not sr_hz or sr_hz != sr_hz:
            sr_hz = 591.0

        sig_feats = signal_features(dataset_dir, rid, sr_hz)
        delin_feats = delineation_features(dataset_dir, rid, sr_hz)

        # FC estimada por HRV (picos R na derivação D2) -- hrv_rr_mean
        # está em AMOSTRAS (distância entre picos), converte para bpm.
        fc_estimada = np.nan
        rr_amostras = sig_feats.get("hrv_rr_mean")
        if rr_amostras and rr_amostras > 0:
            rr_ms = rr_amostras / sr_hz * 1000.0
            fc_estimada = 60000.0 / rr_ms
        linhas.append({
            "ID": rid, "grandeza": "FC média (bpm)",
            "laudo": row.get("fc_media_bpm_num"), "sinal": fc_estimada,
        })

        for nome, col_laudo, col_sinal in _COMPARACOES_DELINEACAO:
            linhas.append({
                "ID": rid, "grandeza": nome,
                "laudo": row.get(col_laudo), "sinal": delin_feats.get(col_sinal),
            })

    tabela_longa = pd.DataFrame(linhas)
    tabela_longa["diferenca"] = tabela_longa["sinal"] - tabela_longa["laudo"]

    resumo_linhas = []
    for grandeza, sub in tabela_longa.groupby("grandeza"):
        valido = sub.dropna(subset=["laudo", "sinal"])
        n = len(valido)
        if n < N_MIN_PARA_RESUMO:
            resumo_linhas.append({
                "Grandeza": grandeza, "N comparável": n, "Correlação": np.nan,
                "MAE": np.nan, "Viés médio (sinal - laudo)": np.nan,
                "Aviso": "poucos exames com as duas medidas disponíveis",
            })
            continue
        correlacao = valido["laudo"].corr(valido["sinal"])
        mae = valido["diferenca"].abs().mean()
        vies = valido["diferenca"].mean()
        resumo_linhas.append({
            "Grandeza": grandeza, "N comparável": n,
            "Correlação": correlacao, "MAE": mae,
            "Viés médio (sinal - laudo)": vies, "Aviso": None,
        })

    tabela_resumo = pd.DataFrame(resumo_linhas)
    return tabela_longa, tabela_resumo

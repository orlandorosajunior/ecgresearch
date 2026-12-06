# ECG Vet Advisor

Aplicação Streamlit que treina um classificador multi-rótulo sobre um
dataset de ECG veterinário (cães e gatos) e sugere orientações clínicas
de apoio à decisão a partir de um laudo estruturado (+ sinal bruto,
opcional). Também extrai campos clínicos e o traçado do ECG diretamente
de PDFs de laudo, e permite ampliar o dataset de treinamento com novos
exames.

## Como rodar

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Dependências de sistema (fora do pip)

A extração de forma de onda a partir de PDF (visão computacional) e o
OCR precisam de dois binários instalados no sistema, além dos pacotes
Python:

- **Poppler** (`pdftoppm` etc.) — necessário para `pdf2image` converter
  páginas de PDF em imagem. Se aparecer o erro `PDFInfoNotInstalledError:
  Unable to get page count. Is poppler installed and in PATH?`, é porque
  o Poppler não está no PATH do Windows. Duas soluções:
  1. **Mais rápida**: você já tem uma cópia do Poppler dentro do zip do
     extrator original (`extratorDadosDataset/poppler/Library/bin`).
     Abra o app, vá na barra lateral "⚙️ Configuração" e cole o caminho
     completo dessa pasta `bin` no campo "Caminho do Poppler" — não
     precisa mexer no PATH do sistema nem reinstalar nada.
  2. Ou instale o Poppler para Windows e adicione a pasta `bin` dele ao
     PATH do sistema permanentemente (requer reiniciar o terminal/IDE).
  No Linux/Mac, instale via `apt install poppler-utils` ou
  `brew install poppler` (nesse caso o campo da barra lateral pode ficar
  em branco).
- **Tesseract OCR** — usado para ler o nome de cada derivação impressa
  no traçado (D1, V2...) e o cabeçalho de velocidade/sensibilidade da
  página. Sem ele, a extração do SINAL continua funcionando normalmente
  — só os nomes das derivações ficam genéricos (`Lead_1`, `Lead_2`...).
  Para melhor leitura de rótulos em português, instale também o pacote
  de idioma: `tesseract-ocr-por` (Linux) ou o componente Portuguese do
  instalador Windows.

O dataset já vem incluso em `data/ecg_professional_dataset/` (mesmo que
foi enviado). Se quiser usar outro, aponte o campo "Pasta do dataset" na
aba de treinamento para a pasta correspondente — ele espera a mesma
estrutura (`clinical_database.csv`, `lead_quality.csv`, `records/*.npy`).

## Estrutura

```
app.py                       ← interface Streamlit (abas: treinar / analisar / sobre)
src/
  data_loader.py              ← leitura do CSV clínico e dos sinais .npy
  features.py                  ← engenharia de features, com seleção por grupo
  labels.py                     ← estratégia de rótulos em 3 níveis (desbalanceamento)
  model.py                       ← treino multi-rótulo (Random Forest) + validação cruzada
  orientations.py                 ← textos de orientação por categoria (editável)
  pdf_extractor.py                 ← extrai campos clínicos de um PDF de laudo
  waveform_extractor.py             ← extrai o traçado do ECG de um PDF → array .npy
  categorize.py                      ← extrai categoria diagnóstica do texto de conclusão
  dataset_manager.py                  ← adiciona novos exames ao dataset de treinamento
  model_registry.py                    ← salva/carrega modelos treinados + histórico
data/ecg_professional_dataset/  ← dataset enviado (não incluído neste pacote de código)
models/                          ← gerado ao treinar — modelos salvos + histórico (não versionado)
```

## Funcionalidades

### 1. Seleção de quais dados usar no treinamento

Na aba "Treinar modelo", quatro grupos de features podem ser ligados ou
desligados independentemente:
- Dados numéricos do laudo (durações, amplitudes, eixos, FC, peso, idade)
- Palavras-chave do segmento ST / onda T (texto do laudo)
- Estatísticas por derivação do sinal bruto (`.npy`) — média/desvio
- Variabilidade de FC estimada do sinal bruto (`.npy`) — picos R em D2

Cada combinação treina um conjunto de modelos diferente, com sua própria
lista de features salva no histórico (veja abaixo).

### 2. Adicionar novos exames ao dataset via PDF

Dentro da aba "Treinar modelo", o expansor "➕ Adicionar novo exame ao
dataset a partir de um PDF" faz duas coisas com o PDF que você subir:

- **Extrai os campos clínicos** (mesmo motor descrito abaixo).
- **Converte o traçado do ECG em `.npy`** — usando a MESMA lógica de
  visão computacional (máscara de cor vermelha, detecção de faixas por
  derivação, conversão pixel→mV via velocidade/sensibilidade lidas do
  cabeçalho) que gerou o dataset original (`extracaov2.py`). A fidelidade
  foi validada comparando a saída com um `.npy` já existente no dataset:
  diferença média da ordem de 10⁻¹⁸ mV, correlação ~1.0.

Você revisa os campos extraídos, cola a conclusão do laudo (o app
sugere automaticamente a(s) categoria(s) diagnóstica(s) a partir dela,
via `src/categorize.py`, mas o campo é editável) e confirma. O exame é
então gravado em `clinical_database.csv` + `lead_quality.csv` +
`records/*.npy`, ficando disponível no próximo treinamento — não é usado
apenas para uma previsão pontual.

**Importante — privacidade**: o extrator NUNCA busca ou grava nome do
animal ("Paciente") nem nome do tutor ("Proprietário"), propositalmente,
mantendo o mesmo padrão de anonimização do pipeline original.

### 3. Analisar novo exame via PDF (com traçado)

Na aba "Analisar novo exame", dois checkboxes deixam você escolher o
que coletar do PDF — campos do laudo e/ou traçado do ECG — de forma
independente, do mesmo jeito que a seleção de grupos de features no
treino. Não é mais necessário digitar o ID de um registro já existente
no dataset para reaproveitar um sinal.

### 4. Modelos treinados são salvos, com histórico

Cada treinamento é salvo em disco (`models/run_<timestamp>/`) via
`joblib`, junto com metadados: data, tamanho do dataset, quais grupos de
features foram usados, lista completa de colunas de features, e as
métricas por categoria. A aba "Treinar modelo" mostra uma tabela com o
histórico de todos os treinamentos e permite carregar qualquer um deles
de volta (botão "📂 Carregar este modelo") sem precisar retreinar.

### 5. Evidência visual do traçado junto com cada sugestão

Depois de gerar as sugestões, se um sinal foi coletado (via PDF ou via
ID de registro existente), o app mostra:
- A **tira de ritmo** da derivação D2 com os picos R detectados marcados
  — suporte direto para categorias de ritmo/frequência (arritmia
  sinusal, parada sinusal, marcapasso migratório).
- Um expansor com a **grade das 12 derivações**, útil para conferir
  categorias de eixo elétrico e morfologia.

Isso é evidência visual GERAL do sinal usado pelo modelo — não uma
marcação automática de qual trecho exato gerou cada sugestão específica
(o pipeline atual não faz delineação de onda P/QRS/T por batimento, só
detecção de picos R para variabilidade de FC).

## Decisões de design importantes

- **`conclusao` (texto integral do laudo) não é usado como feature de
  previsão.** A coluna de categorias (`categoria`) foi extraída desse
  texto — usá-lo como entrada de previsão ensinaria o modelo a "ler a
  resposta" em vez de aprender um padrão clínico real (vazamento de
  rótulo). O modelo usa apenas o que o especialista mede *antes* de
  fechar a conclusão: durações, amplitudes, eixos, FC, descrições de
  ST/onda T e características do sinal bruto. A conclusão só é usada
  como ENTRADA MANUAL ao adicionar um exame ao dataset (função 2 acima),
  para gerar a categoria-alvo — nunca como feature de X.

- **Estratégia de três níveis para rótulos**, porque o dataset é pequeno
  e desbalanceado (`arritmia_sinusal` aparece em bem mais exames que a
  maioria das outras categorias):
  - Nível 1 (≥10 amostras): classificador binário próprio.
  - Nível 2 (3–9 amostras): agrupadas em um sinalizador genérico de
    "achado pouco frequente" — o modelo avisa que algo raro apareceu,
    sem tentar apontar qual.
  - Nível 3 (<3 amostras): excluídas do treinamento (sem base
    estatística mínima), listadas na interface apenas como nota.

- **As "orientações médicas" sugeridas são textos gerais de apoio à
  decisão**, pré-cadastrados por categoria em `src/orientations.py` —
  não são geradas pelo modelo nem incluem posologia ou prescrição.
  Ajuste esses textos para refletir o protocolo da sua clínica.

- **Métricas por categoria** (não uma métrica global única) são
  mostradas após o treino, porque uma acurácia agregada esconderia o
  fato de que categorias raras têm desempenho muito menos confiável.

- **O extrator de PDF é heurístico.** Laudos de fontes diferentes têm
  layouts diferentes (já observamos dois formatos bem distintos nos
  exemplos usados para calibrar). Por isso todo campo extraído sempre
  cai em um formulário editável antes de alimentar o modelo ou o
  dataset — nunca é usado "às cegas".

### 6. Delineação de onda P/QRS/T por batimento

Um sexto grupo de feature ("Delineação de onda P/QRS/T por batimento")
usa a biblioteca `neurokit2` para identificar, em CADA batimento da
derivação D2, o início e fim da onda P, do complexo QRS e da onda T —
não apenas a posição do pico R. A partir disso, calcula durações e
intervalos reais medidos no sinal (duração de P, PR, QRS, QT, duração de
T), agregados em média/desvio-padrão por exame.

Isso também melhora a evidência visual: quando esse grupo está ativo no
modelo carregado, o gráfico da aba "Analisar novo exame" passa a mostrar
as ondas P (verde), QRS (azul) e T (roxo) sombreadas sobre o traçado,
batimento a batimento — em vez de só os picos R — e uma tabela com as
medidas de cada batimento fica disponível para conferência.

**Limitação**: como veterinário, cães/gatos têm frequência cardíaca bem
mais alta que humanos (para quem o `neurokit2` foi originalmente
desenhado), então parte dos batimentos pode não ser delineada com
sucesso — nesses casos o valor fica como `NaN` e é ignorado no cálculo
da média, sem tentar forçar um resultado. Além disso, esse grupo é
sensivelmente mais lento (delineação de todo o dataset leva alguns
minutos, contra segundos dos outros grupos).

## Limitações conhecidas (leia antes de usar clinicamente)

- Um dataset pequeno é uma amostra pequena para aprendizado estatístico
  robusto, especialmente nas categorias com poucos casos — trate as
  sugestões como hipóteses a verificar, não como diagnóstico.
- A extração de HRV "simples" (grupo `signal_hrv`) usa detecção de picos
  na derivação D2, sem delineação de onda — para isso, use o grupo
  `signal_delineation` (item 6 acima).
- A extração de traçado (visão computacional) foi calibrada para o
  padrão de PDF gerado pelo software de ECG usado na origem do dataset
  (traço vermelho sobre papel milimetrado, cabeçalho com mm/s e mm/mV).
  Traçados de outros equipamentos/softwares podem não ser reconhecidos
  corretamente — sempre confira a contagem de derivações e a duração
  mostradas após a extração.
- O app não faz diagnóstico nem prescrição — está desenhado como
  ferramenta de triagem/apoio para o especialista revisar.

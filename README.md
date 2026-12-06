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
     Abra o app, vá na barra lateral "Configuração" e cole o caminho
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

## Controle de acesso (login e perfis)

O app agora pede login antes de mostrar qualquer aba. Existem dois
perfis:

- **treinador** — vê as três abas (Treinar modelo / Analisar novo exame
  / Sobre). Pode adicionar exames ao dataset, escolher features, treinar
  e carregar qualquer modelo salvo no histórico.
- **usuario** — vê só "Analisar novo exame" e "Sobre". Não tem acesso à
  aba de treinamento (nem ao botão "Sair" some o acesso a ela — ela
  simplesmente não é renderizada para esse perfil). Ao fazer login, o
  **último modelo treinado** (mais recente em `models/history.json`) é
  carregado automaticamente, então esse perfil já consegue analisar
  exames novos sem precisar treinar nada.

Na primeira execução, o app cria `config/users.json` com duas contas de
exemplo — **troque as senhas antes de usar com dados reais**:

| usuário   | senha        | perfil     |
|-----------|--------------|------------|
| `admin`   | `admin123`   | treinador  |
| `usuario` | `usuario123` | usuario    |

As senhas nunca ficam em texto puro (hash PBKDF2-HMAC-SHA256 + salt por
usuário). Para administrar contas, use o script de linha de comando:

```bash
python manage_users.py list
python manage_users.py add --username joana --password "senhaForte123" --role treinador --nome "Joana Silva"
python manage_users.py add --username pedro  --password "outraSenha456" --role usuario  --nome "Pedro Souza"
python manage_users.py passwd --username joana --password "novaSenha789"
python manage_users.py remove --username pedro
```

`config/users.json` não deve ser versionado/compartilhado (contém os
hashes de senha) — está fora deste pacote de código por esse motivo;
ele é recriado automaticamente (com as credenciais de exemplo acima) na
primeira vez que o app ou o `manage_users.py` rodar em uma pasta nova.

## Estrutura

```
app.py                       ← interface Streamlit (login + abas: treinar / analisar / sobre)
manage_users.py              ← CLI para criar/editar/remover usuários e senhas
src/
  auth.py                      ← login e perfis (treinador / usuario), senhas com hash+salt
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
  data_quality.py                       ← detecta possíveis exames repetidos do mesmo animal
  two_stage.py                           ← diagnóstico sem laudo (estima medidas do sinal + classifica)
  validation.py                          ← compara medidas do laudo (especialista) × sinal (automático)
config/users.json            ← credenciais (hash+salt) — gerado automaticamente, não versionar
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

Dentro da aba "Treinar modelo", o expansor "Adicionar novo exame ao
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

**Trava de segurança:** se você desmarcar "Coletar campos do laudo
(texto)" (ou nunca processar um PDF), o app agora avisa explicitamente
que os campos clínicos exibidos **não** vieram deste paciente e
**bloqueia** o botão "Sugerir orientações" até que você processe um PDF
com a coleta de laudo ligada ou marque manualmente a confirmação
"Confirmo que preenchi/revisei manualmente os dados clínicos acima para
este paciente". Antes, desmarcar essa opção ainda gerava uma sugestão
silenciosa com valores clínicos genéricos/antigos, sem nenhum aviso.

### 4. Modelos treinados são salvos, com histórico

Cada treinamento é salvo em disco (`models/run_<timestamp>/`) via
`joblib`, junto com metadados: data, tamanho do dataset, quais grupos de
features foram usados, lista completa de colunas de features, e as
métricas por categoria. A aba "Treinar modelo" mostra uma tabela com o
histórico de todos os treinamentos e permite carregar qualquer um deles
de volta (botão "Carregar este modelo") sem precisar retreinar.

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

### 7. Correções metodológicas (revisão do artigo)

Uma revisão do artigo que documenta este projeto apontou pontos que uma
banca ou avaliador pegaria — os que dependiam de rodar o modelo de novo
(não só de reescrever texto) foram corrigidos no código:

- **Vazamento do imputer na validação cruzada.** Antes, a mediana usada
  para preencher valores faltantes era calculada no dataset inteiro
  ANTES da validação cruzada — ou seja, a mediana de um fold de teste já
  "via" os próprios dados de teste. Agora cada fold reajusta seu próprio
  imputer (dentro de um `Pipeline`), e só o modelo final (para uso em
  produção) usa o imputer ajustado no dataset inteiro — isso é correto,
  pois não há "futuro" a proteger na hora de implantar.
- **Métricas que faltavam.** O treino agora reporta, por categoria:
  sensibilidade (recall), especificidade, F1, AUC-PR (a métrica certa
  para rótulo raro, porque não depende de um limiar fixo) e o número de
  positivos — além de um **macro-F1** agregando todos os rótulos. Uma
  tabela separada quebra as métricas por espécie, porque os poucos
  exames felinos (n=18) não devem ser confundidos com o desempenho geral
  dos cães.
- **Distância entre picos R em amostras, não em milissegundos.** O
  `find_peaks(distance=30)` usava uma contagem fixa de amostras — o
  significado real (em tempo) mudava conforme a taxa de amostragem do
  exame (varia entre ~295 Hz e ~591 Hz no dataset). Agora a distância é
  calculada a partir de um piso fisiológico de 120ms, convertido para
  amostras pela taxa de CADA exame.
- **Possíveis exames repetidos do mesmo animal.** O dataset não tem um
  identificador de animal/paciente — o `ID` é um hash do PDF, ou seja, é
  por EXAME. Se o mesmo animal fez ECG mais de uma vez, os dois exames
  têm IDs diferentes e nada os liga; se um cair em treino e outro em
  teste na validação cruzada, a métrica fica otimista. A aba de
  treinamento agora mostra uma tabela heurística (perfil clínico
  estruturado quase idêntico) de pares candidatos a "mesmo animal", para
  revisão manual (`src/data_quality.py`). `train_multilabel` já aceita
  um parâmetro `groups` para trocar a validação cruzada por
  `StratifiedGroupKFold` no dia em que um identificador real existir.
- **Ablação laudo completo × só sinal.** A justificativa do projeto é
  dar apoio quando falta um especialista, mas o modelo treina sobre um
  laudo estruturado que o especialista já produziu — uma contradição
  real apontada na revisão. Um botão novo ("Rodar ablação (A × B)")
  treina duas configurações de controle lado a lado: **(A)** todos os
  grupos de features (com laudo) e **(B)** somente os grupos vindos do
  sinal bruto (`signal_stats`/`signal_hrv`/`signal_delineation`), sem
  nenhum dado do laudo — o cenário de uso real sem especialista. Se B
  tiver desempenho razoável em algum rótulo, isso sustenta a triagem sem
  especialista para esse rótulo; se não tiver, o enquadramento do
  sistema precisa mudar (por exemplo, para "apoio ao próprio laudista").

**A saída para a contradição "laudo é entrada, mas a justificativa é a
falta de especialista"**: treinar com tudo (laudo + sinal), implantar só
com sinal. Na aba de treino, o treinamento "B" da ablação acima usa
somente os grupos derivados do sinal — nenhum campo do laudo entra como
feature. Na aba "Analisar novo exame", quando o modelo ativo é desse
tipo, o formulário de laudo estruturado fica recolhido e **não é mais
exigido** para liberar a sugestão (antes, mesmo um modelo só-sinal
pedia confirmação de dados de laudo que ele nem usa) — o laudo deixa de
ser entrada e passa a ser a SAÍDA do sistema: o app recebe só o traçado
e sugere a categoria que, num fluxo normal, um especialista escreveria.
Para sustentar isso com evidência (e não só a promessa), a nova seção
"Validação: laudo (especialista) × sinal (automático)" (mesma aba)
compara, exame a exame, cada medida que o laudo registra (FC, duração de
QRS, intervalo PR/QT) com a mesma medida estimada automaticamente do
sinal (HRV + delineação) — reportando correlação, erro médio (MAE) e
viés. É a peça que falta no artigo para justificar numericamente o uso
do modelo "B" em produção; rodar essa comparação com o dataset completo
é recomendado antes de escrever a seção de Resultados.

**Diagnóstico sem laudo — modelo de duas etapas (`src/two_stage.py`).**
Ao treinar com grupos de laudo E de sinal, o app treina também, no mesmo
treinamento, um modelo para exames novos sem laudo (médico acabou de
fazer o ECG): *etapa 1* aprende a estimar, do sinal, as medidas que o
especialista registrou (FC, eixos, QRS, PR, QT) usando o laudo como
gabarito; *etapa 2* diagnostica a partir de peso/idade/espécie/sexo +
sinal + medidas estimadas (no treino, as estimativas são fora-da-amostra,
para imitar o ruído de produção). Na aba de análise, sem laudo, o app usa
esse modelo e mostra as medidas estimadas para conferência. Resultado no
dataset de 252 exames: a etapa 1 estima bem a **FC** (MAE ~12 bpm contra
~25 chutando a mediana, correlação 0,85), mas **eixos, PR e QT não
ficam melhores que a mediana**; o ganho no diagnóstico é pequeno
(macro-F1 0,389 → 0,398). Espécie, sexo, peso e idade são opcionais nesse modo: se não informados, o
modelo usa o valor típico do treino (macro-F1 0,424 com eles, ~0,414 sem). Treinamentos antigos não têm esse modelo —
retreine.

**O que NÃO foi corrigido aqui** (fica para quando houver mais dados ou
for uma decisão do pesquisador, não um bug): o pequeno número de felinos
continua pequeno (agora pelo menos visível nas métricas por espécie); a
calibração de delineação permanece pensada para ECG humano (neurokit2);
e os pontos de redação/estrutura do artigo em si (números inconsistentes
no texto, citações, referências faltando) são edição de texto do
`.docx`, fora do escopo deste repositório de código.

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
- A detecção de "possíveis exames repetidos do mesmo animal" é uma
  heurística sobre o perfil clínico (não há identificador real de
  animal no dataset) — trate os pares sinalizados como candidatos a
  revisar manualmente, não como certeza.
- As métricas por espécie para gatos (n=18) continuam estatisticamente
  frágeis mesmo depois de separadas — poucos exames é poucos exames;
  separar só evita que o resultado dos cães esconda isso.

## Limiar por categoria e níveis de alerta

- No treinamento, cada categoria recebe um **limiar próprio**, escolhido nas previsões fora-da-amostra da validação cruzada (maximiza o F1, limitado a 0,05–0,90) e salvo com o modelo (`limiar` nas métricas).
- Na análise, **todas as categorias** aparecem com a probabilidade e um nível: **alta** (≥ limiar da categoria), **média** (≥ metade do limiar) ou **baixa**. O texto de orientação é exibido para alta/média.
- Não há controle manual de sensibilidade: os limiares calibrados no treinamento são os únicos usados.
- Modelos treinados antes desta versão não têm limiar salvo: usa-se 0,30 (aviso na tela). Retreine para calibrar.
- Limitação: com poucos positivos, o limiar é instável; probabilidades do RF não são calibradas, por isso o nível é relativo à categoria.

## Excluir treinamentos
Na aba de treinamento, seção "Histórico", é possível selecionar um ou mais treinamentos e excluí-los (com caixa de confirmação). A exclusão remove a pasta `models/run_<id>` e o registro no histórico; é permanente. Se o modelo ativo for excluído, ele é descarregado. Usuários do perfil "usuario" passam a usar o treinamento mais recente restante.

## Barra de progresso do treinamento
Ao treinar (e na ablação), a aba mostra uma barra com a etapa atual (extração de features do sinal, treino/validação do modelo principal, modelo sem laudo, salvamento), o contador de exames/categorias e uma estimativa de tempo restante. A porcentagem é ponderada pelo custo típico de cada etapa (a extração do sinal é a mais lenta), então é uma aproximação, não um cronômetro exato.

## Trocar senhas (tela do treinador)
Na aba própria "Usuários e senhas" (separada do treinamento, visível só ao treinador), o treinador vê a lista de usuários e perfis e pode trocar a senha de qualquer um (mínimo de 6 caracteres, com confirmação). Nome e perfil são mantidos; só o hash/salt mudam em `config/users.json`. Pela linha de comando, `python manage_users.py passwd <usuario>` continua valendo.

## Usuários nos secrets do Streamlit Cloud (persistentes)
No Streamlit Cloud o disco é temporário: `config/users.json` volta ao padrão a cada reinício. Para manter usuários e senhas, defina-os nos secrets (Manage app > Settings > Secrets). Se houver uma seção `[users.<login>]`, o app usa SOMENTE os secrets e ignora `config/users.json` (e as contas padrão admin/admin123 deixam de existir).

1. Gere o trecho de cada usuário, no seu computador: `python manage_users.py toml --username joana --password "senha" --role treinador --nome "Joana"`, ou na aba "Usuários e senhas" do próprio app (modo secrets).
2. Cole os trechos nos secrets, por exemplo:

```
[users.joana]
nome = "Joana"
role = "treinador"
hash = "..."
salt = "..."
```

3. Salve. O app reinicia com os usuários novos. Os secrets guardam só o hash, não a senha.

Para trocar uma senha nesse modo, gere um trecho novo e substitua a seção do usuário. Garanta que ao menos um usuário tenha perfil "treinador", senão ninguém acessa o treinamento. Atenção: os modelos treinados também ficam no disco temporário; no Streamlit Cloud, treine localmente e inclua a pasta `models/` no repositório se quiser que persistam.

## Implantação no Streamlit Cloud
- `requirements.txt` usa `opencv-python-headless` (a versão comum exige a biblioteca gráfica `libGL`, ausente no servidor).
- `packages.txt` instala `poppler-utils` (leitura de PDF) e `tesseract-ocr` (OCR do cabeçalho). Deve ficar na raiz do repositório, ao lado do `app.py`.
- O caminho `poppler\Library\bin` só é usado no Windows, e só se a pasta existir; em Linux vale o Poppler do sistema.
- Modelos salvos em `models/` com outra versão do scikit-learn geram avisos de "InconsistentVersionWarning". Para evitar, treine com a mesma versão do servidor ou fixe a versão no `requirements.txt` (por exemplo `scikit-learn==1.9.1`).

## Frequência cardíaca medida no traçado (src/heart_rate.py)
O detector antigo (picos acima de média + 1,5 desvio na D2) contava ondas T, ruído e o pulso de calibração como batimentos, e chegava a estimar 400 bpm. O novo estimador:
- trabalha por trecho contínuo do sinal (as faixas do PDF vêm separadas por NaN; intervalos nunca cruzam uma emenda);
- usa passa-banda 5-30 Hz e envelope do QRS (estilo Pan-Tompkins), limiar relativo ao pico típico, e descarta picos muito maiores que o típico (calibração, artefato);
- descarta intervalos RR fora de 30-300 bpm e usa a mediana entre as derivações;
- devolve NaN quando não há batimentos suficientes (melhor sem número que com número errado).

Validação nos 253 exames do dataset (FC média do laudo): erro médio de 8,5 bpm e correlação 0,98 (detector antigo: 30,2 bpm e 0,57; baseline "chutar a mediana": 24,8 bpm). Dentro de 15% do laudo: 93% dos exames (antigo: 54%). No exame de teste "Suzi" (laudo: média 87, mínima 44), a estimativa foi média 84,5.

Uso: as colunas `hrv_fc_media/min/max` entram no grupo de sinal "HRV". Em treinamentos NOVOS, a etapa 1 do modelo sem laudo as usa como entrada e calibra contra o laudo (erro 5,7 bpm na FC média). Treinamentos ANTIGOS não as conhecem: na análise sem laudo, a FC é então tomada direto do traçado (tabela "Medidas estimadas", coluna "Origem"). Retreine para o ganho completo.

Limitações: as demais medidas (eixos, QRS, PR, QT) continuam sendo estimativas que se aproximam da média do treino; a delineação de ondas é fraca em cão e gato. No exame de teste, o eixo QRS foi estimado em ~38 graus contra -22 graus no laudo.

## Leitura do cabeçalho do PDF (velocidade e sensibilidade)
Em alguns modelos de laudo, o texto "25.0 mm/s 10 mm/mV" fica a ~200-300 px do topo da página rotacionada. A leitura antiga olhava só os 150 px iniciais, não achava nada e assumia 50 mm/s em silêncio, dobrando a escala de tempo (e a FC) das páginas de 25 mm/s. Agora o cabeçalho é lido em 400 px, aceita decimais ("25.0") e as leituras ruins de "mV" pelo OCR, e as derivações de páginas com velocidades diferentes são reamostradas para uma única taxa por exame. O gerador de dataset (`extracaov2.py`) recebeu as mesmas correções.

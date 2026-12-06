# ECG Dataset — Medicina Veterinária

## Estrutura
```
ecg_professional_dataset/
├── README.md
├── clinical_database.csv    ← metadados clínicos (1 linha/paciente)
├── lead_quality.csv         ← % de amostras válidas por lead
└── records/
    ├── ECG_XXXX.npy         ← sinal [12, N] float32, mV
    └── ECG_XXXX_quality.npy ← máscara [12, N] bool (True = confiável)
```

## Sinais (.npy)
- Shape: `(12, N)` onde 12 = número de derivações padrão
- Unidade: **mV** (convertido via sensibilidade mm/mV de cada página)
- Leads (índices 0-11): D1, D2, D3, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
- `NaN` = amostra ilegível (sobreposição de traços) ou lead ausente
- Derivações com tiras longas (D2 repetido) são **concatenadas** em sequência

## Taxa de Amostragem
- Varia por exame e por página (25 mm/s ≈ 295 Hz; 50 mm/s ≈ 591 Hz)
- Sinais de páginas com SR diferente são reamostrados para a SR dominante do lead
- Campo `sampling_rate_hz`: SR usada no .npy final
- Campo `sampling_rate_media_hz`: média das SRs originais por página

## Máscara de Qualidade (_quality.npy)
- Shape: `(12, N)` bool
- `True`  = amostra confiável (não NaN no sinal)
- `False` = ilegível (sobreposição) ou ausente

## clinical_database.csv
| Campo | Descrição |
|---|---|
| ID | Hash SHA-256 do PDF (anonimização) |
| especie | Espécie do animal |
| raca | Raça |
| peso_kg | Peso em kg |
| idade | Idade |
| sexo | Sexo |
| fc_min/media/max_bpm | Frequência cardíaca |
| eixo_p/qrs | Eixos elétricos |
| duracao_*/intervalo_* | Durações e intervalos em ms |
| amp_* | Amplitudes em mV (range: min~max ou valor único) |
| segmento_st | Descrição do segmento ST |
| onda_t | Descrição da onda T |
| conclusao | Texto integral do laudo |
| categoria | Categorias diagnósticas tokenizadas (separadas por pipe) |
| sampling_rate_hz | SR usada no arquivo .npy (Hz) |
| sampling_rate_media_hz | Média das SRs originais por página |
| duration_sec | Duração total do sinal em segundos |
| n_leads | Número de leads com pelo menos 1 amostra válida |

## lead_quality.csv
Percentual de amostras válidas por lead por paciente.
Útil para filtrar leads de baixa qualidade antes de treinar modelos.

## Gerado por
Extrator automático de ECG veterinário — baseado em OCR + visão computacional.

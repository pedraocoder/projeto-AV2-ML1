# OvoCast Recife

Previsão da infestação por *Aedes aegypti* no Recife a partir das ovitrampas da GEVACZ e do clima.
O projeto reproduz o método de Steindorf et al. (2025) com os dados do Recife.

- **Disciplina:** Machine Learning I (2026.2)
- **Instituição:** CESAR School
- **Integrantes:** Pedro Soares Pereira ([@pedraocoder](https://github.com/pedraocoder))
- **Google Sites:** _(link a incluir)_

## O problema

A Gerência de Vigilância Ambiental e Controle de Zoonoses (GEVACZ) da Prefeitura do Recife monitora o
*Aedes aegypti* com cerca de 2.900 ovitrampas, lidas a cada 15 dias. O projeto pergunta se o Índice de
Densidade de Ovos (IDO) do próximo ciclo pode ser previsto a partir da temperatura, da umidade, da chuva e
da própria contagem defasada. A base é **Steindorf et al. (2025)**, *Forecasting invasive mosquito abundance in
the Basque Country, Spain using machine learning techniques*, Parasites & Vectors 18:109.

Como extensão, o projeto investiga se a distância às Estações Disseminadoras de Larvicida (EDL) melhora a
previsão e se a infestação é menor perto delas.

## Dados

| Fonte | Conteúdo | No Git? |
|---|---|---|
| GEVACZ (Prefeitura do Recife) | leituras de ovitrampa 2024, 2025 e 2026 (até o ciclo 12), georreferenciamento e EDLs | **não**: as planilhas têm endereço de imóveis |
| APAC | chuva diária dos postos convencionais do Recife | sim, `data/clima/` |
| Open-Meteo | temperatura, umidade e chuva horárias (reanálise), ponto -8,05 / -34,92 | sim, `data/clima/` |

As séries **agregadas por ciclo** (cidade, distrito sanitário e bairro) estão em `data/processed/`, então
os notebooks e os modelos rodam sem as planilhas originais. Para regenerar tudo do zero, copie a pasta da
GEVACZ para `data/raw/gevacz/` (ou aponte a variável `GEVACZ_DIR` para ela).

## Estrutura

```
data/
  raw/gevacz/      planilhas da GEVACZ (fora do Git)
  clima/           APAC e Open-Meteo
  interim/         leituras por armadilha e coordenadas (fora do Git)
  processed/       séries por ciclo, base com defasagens, correlações
notebooks/
  01_eda.ipynb     análise exploratória
src/
  ingestao_ovt.py  leitura, correção de datas, classificação e agregação das ovitrampas
  geo.py           coordenadas das armadilhas e das EDLs, distância à EDL mais próxima
  ingestao_clima.py  clima diário (APAC + Open-Meteo)
  features.py      junção por ciclo, defasagens e seleção de defasagens por Spearman
  pipeline.py      orquestra as etapas
  estilo.py        estilo único dos gráficos
app/               dashboard (em construção)
mlruns/            rastreamento do MLflow (em construção)
reports/figures/   figuras usadas no relatório
```

## Como executar

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.pipeline             # ovt -> geo -> clima -> features
python -m src.pipeline clima features   # só algumas etapas
jupyter notebook notebooks/01_eda.ipynb
```

Sem as planilhas da GEVACZ, as etapas `ovt` e `geo` são puladas e o pipeline usa as séries agregadas
de `data/processed/`. A execução com Docker será documentada quando o contêiner estiver pronto.

## Decisões de preparação

| Etapa do artigo | No Recife | Por quê |
|---|---|---|
| Janelas de 14 dias | ciclo da GEVACZ (15 dias), carimbado pela data mediana de coleta | é a unidade de coleta; intervalo médio entre ciclos de 15,4 dias |
| Média das 20 maiores contagens | IDO: média de todas as palhetas lidas | só 1,4% das palhetas têm zero ovo; há cerca de 2 mil leituras por ciclo |
| Ciclos sem coleta preenchidos com zero | nenhum preenchimento; F/E/R/D ficam fora da média | o *Ae. aegypti* é ativo o ano todo; palheta não lida não é zero ovo |
| Média móvel centrada no alvo | winsorização das palhetas no P99,5 de cada ano | a média centrada usa ciclos futuros e vaza informação do teste |
| Defasagem de maior \|ρ\| de Spearman | mesma regra, escolhida só com o período de treino (2024) | evita que o teste influencie a seleção |
| Estações da Euskalmet | chuva da APAC; temperatura e umidade do Open-Meteo | o portal do INMET estava em manutenção |

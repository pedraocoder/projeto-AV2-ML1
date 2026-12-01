# OvoCast Recife

Previsão da infestação por *Aedes aegypti* no Recife a partir das ovitrampas da GEVACZ e do clima.
O projeto reproduz o método de Steindorf et al. (2025) com os dados do Recife.

- **Disciplina:** Machine Learning I (2026.2)
- **Instituição:** CESAR School
- **Integrantes:**
  - Pedro Soares ([@pedraocoder](https://github.com/pedraocoder))
  - Thiago Alves ([@thiago1187](https://github.com/thiago1187))
  - Alana Cavalcanti ([@accc-wq](https://github.com/accc-wq))
  - Vitor Argay ([@Vla19](https://github.com/Vla19))
- **Relatório:** `reports/relatorio/main.pdf` (formato SBC; fonte LaTeX na mesma pasta)
- **Site do projeto:** https://sites.google.com/cesar.school/ovocastrecife/home (Google Sites, integra o processo de Projeto 2 / MIRAVEC)
- **Painel online:** https://ovocast-recife.streamlit.app (Streamlit Community Cloud; a página MLflow mostra o registro versionado, e a interface completa do MLflow roda no Docker)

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
  01_eda.ipynb         análise exploratória
  02_modelagem.ipynb   resultados dos modelos, validação e previsão de 2026
  03_edl.ipynb         extensão: estações disseminadoras de larvicida
src/
  ingestao_ovt.py  leitura, correção de datas, classificação e agregação das ovitrampas
  geo.py           coordenadas das armadilhas e das EDLs, distância à EDL mais próxima
  ingestao_clima.py  clima diário (APAC + Open-Meteo)
  features.py      junção por ciclo, defasagens e seleção de defasagens por Spearman
  pipeline.py      orquestra as etapas
  modelagem.py     modelos, espaços de busca, validação temporal e métricas
  treino.py        holdout 2024→2025, busca de hiperparâmetros e leave-one-DS-out, tudo no MLflow
  previsao.py      retreino em 2024–2025 e previsão de 2026
  edl.py           extensão das EDLs no nível da armadilha (corte, previsão, antes e depois)
  comparacao.py    teste de Diebold-Mariano: modelos contra a persistência
  estilo.py        estilo único dos gráficos
app/dashboard.py   dashboard em Streamlit
mlruns/            banco e artefatos do MLflow (versionados, para abrir sem retreinar)
reports/figures/   figuras usadas no relatório
reports/relatorio/ relatório em LaTeX (template SBC) e PDF
Dockerfile, docker-compose.yml
```

## Como executar

### Com Docker (recomendado)

```bash
docker compose up --build
```

- MLflow: http://localhost:5000 (experimentos e modelo registrado `ovocast-ido`)
- Dashboard: http://localhost:8501

Para refazer todo o processamento e o treino dentro do contêiner (registrando novas execuções no MLflow):

```bash
docker compose run --rm treino
```

Sem as planilhas da GEVACZ em `data/raw/gevacz`, o treino usa as séries agregadas versionadas. A extensão das
EDLs (`src.edl`) trabalha no nível da armadilha e só roda com as planilhas.

### Sem Docker

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.pipeline             # ovt -> geo -> clima -> features
mlflow server --backend-store-uri sqlite:///mlruns/mlflow.db --artifacts-destination mlruns/artifacts --port 5000
python -m src.treino               # em outro terminal
python -m src.previsao
python -m src.edl                  # precisa de data/interim (gerado a partir das planilhas da GEVACZ)
python -m src.comparacao           # teste de Diebold-Mariano a partir das previsões salvas
streamlit run app/dashboard.py

pip install -r requirements-notebooks.txt
jupyter notebook notebooks/
```

Sem as planilhas da GEVACZ, as etapas `ovt` e `geo` são puladas e o pipeline usa as séries agregadas
de `data/processed/`.

## Decisões de preparação

| Etapa do artigo | No Recife | Por quê |
|---|---|---|
| Janelas de 14 dias | ciclo da GEVACZ (15 dias), carimbado pela data mediana de coleta | é a unidade de coleta; intervalo médio entre ciclos de 15,4 dias |
| Média das 20 maiores contagens | IDO: média de todas as palhetas lidas | só 1,4% das palhetas têm zero ovo; há cerca de 2 mil leituras por ciclo |
| Ciclos sem coleta preenchidos com zero | nenhum preenchimento; F/E/R/D ficam fora da média | o *Ae. aegypti* é ativo o ano todo; palheta não lida não é zero ovo |
| Média móvel centrada no alvo | winsorização das palhetas no P99,5 de cada ano | a média centrada usa ciclos futuros e vaza informação do teste |
| Defasagem de maior \|ρ\| de Spearman | mesma regra, escolhida só com o período de treino (2024) | evita que o teste influencie a seleção |
| Estações da Euskalmet | chuva da APAC; temperatura e umidade do Open-Meteo | o portal do INMET estava em manutenção |

## Modelagem e validação

- **Modelos:** KNN, Árvore de Decisão, Random Forest, AdaBoost e XGBoost (disciplina) + SARIMAX (modelo extra, do artigo).
- **Variáveis:** só clima; clima + IDO do ciclo anterior (as duas versões do artigo); e clima + IDO anterior
  prevendo a **variação** do IDO (extensão deste trabalho).
- **Validação:** holdout temporal (treino 2024, teste 2025 inteiro); validação cruzada em janela crescente
  dentro do treino com Grid Search (KNN, Árvore) e Random Search (RF, AdaBoost, XGBoost); leave-one-DS-out
  (treina em 7 distritos, testa no 8º) no lugar do LOO clássico, que vazaria o futuro numa série temporal.
- **Referências:** persistência (IDO do ciclo anterior), média do treino e mesmo ciclo do ano anterior.

### MLflow

| Experimento | Conteúdo |
|---|---|
| `holdout-2025-cidade` | 20 execuções: 5 modelos × 3 conjuntos, SARIMAX × 2, 3 referências |
| `holdout-2025-painel-ds` | o mesmo no painel dos 8 distritos |
| `leave-one-ds-out` | 15 execuções com o MAE de cada distrito deixado de fora |
| `previsao-2026` | modelos retreinados em 2024–2025 e previsão de 2026 |
| `edl-corte-transversal` | contagem relativa ao bairro por faixa de distância à EDL |
| `edl-previsao-armadilha` | 14 execuções: previsão por armadilha com e sem as variáveis de EDL, mais 2 referências |
| `edl-antes-depois` | diferença em diferenças da instalação de abril de 2024 no DS VI (raios de 500 e 300 m) |

Cada execução registra hiperparâmetros, variáveis, métricas de treino, validação cruzada e teste, as previsões
(CSV) e o modelo (as execuções das EDLs não salvam o modelo, que guardaria dados de armadilha). O campeão está no Model Registry como `ovocast-ido`: alias `campeao` (treino em 2024) e
`producao` (o mesmo modelo retreinado com 2024–2025).

### Resultados (MAE no teste de 2025, ovos por palheta, série da cidade)

| Configuração | Melhor modelo | MAE |
|---|---|---|
| Persistência (referência) | — | 32,6 |
| Só clima | SARIMAX | 37,2 |
| Clima + IDO anterior | KNN | 38,9 |
| Clima + IDO anterior, prevendo a variação | **KNN** | **30,3** |

Prevendo a quinzena seguinte em 2026 (12 ciclos observados), o campeão erra 25,0 contra 32,3 da persistência.
Com tão poucos ciclos de teste, esses ganhos ainda não são estatisticamente significativos: o teste de
Diebold-Mariano (`python -m src.comparacao`) dá p = 0,57 em 2025 e p = 0,09 em 2026.
Os detalhes e a comparação com o artigo estão em `notebooks/02_modelagem.ipynb`.

## Extensão: estações disseminadoras de larvicida (EDL)

A EDL é um pote com piriproxifeno num ponto estratégico; a fêmea que pousa nele leva o larvicida para os
criadouros vizinhos. Só 187 dos 351 pontos com EDL têm coordenada, e só uma instalação (DS VI, 9 e 10/04/2024,
4 pontos, 31 EDLs) tem data e coordenada.

| Pergunta | Resultado |
|---|---|
| Armadilhas perto de EDL têm menos ovos que as vizinhas do bairro? | Não: em todas as faixas de distância a contagem fica perto da média do bairro (ρ = −0,02) |
| A distância à EDL melhora a previsão? | Não: o MAE por armadilha muda entre −0,6 e +1,0 ovo (menos de 1%) |
| A contagem caiu depois da instalação de abril de 2024? | Não: as armadilhas a até 500 m passaram a ter 46% mais ovos nos 6 ciclos seguintes que as a mais de 1 km. O placebo em 2025 e 2026, que deveria dar zero, deu negativo e significativo: a diferença entre os grupos oscila mesmo sem instalação nova, então o aumento é indício, não efeito medido |

A ovitrampa mede postura de ovos, não emergência de adultos, e a própria EDL atrai a fêmea grávida; por isso o
aumento não mostra que as EDLs falham. Achado lateral: as previsões por armadilha do Random Forest, somadas para a
cidade, erram cerca de 28 ovos por palheta contra 32,5 da persistência. Detalhes em `notebooks/03_edl.ipynb` e no
relatório.

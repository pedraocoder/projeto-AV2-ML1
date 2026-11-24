# Dados de clima

Período: 01/10/2023 a 31/10/2026 (começa três meses antes da primeira ovitrampa para cobrir as defasagens).

## `apac_chuva_recife_diaria.csv` — chuva diária, APAC

Colunas: `codigo`, `posto`, `data`, `chuva_mm` (vazio = sem leitura).

Fonte: Agência Pernambucana de Águas e Clima (APAC), postos pluviométricos convencionais (leitura diária às 9h).
Coletado em 24/11/2026 na consulta de monitoramento pluviométrico:

1. Abrir `http://old.apac.pe.gov.br/meteorologia/monitoramento-pluvio.php` (o link novo do site da APAC,
   Monitoramento → Dados Históricos, leva até ela).
2. Visualização **Diária**; mesorregião **Metropolitana do Recife**; postos com "Recife" no nome
   (códigos 30, 196, 263, 264, 265, 307, 344, 378, 381, 480).
3. Consultar um ano por vez (out–dez/2023, 2024, 2025, jan–out/2026) e copiar a tabela. O sistema não exporta
   e o total "Acumulado" que ele mostra está errado (aviso da própria APAC), por isso só os valores diários
   foram usados.

Dos 10 postos, só **Recife (Alto da Brasileira)** tem série quase completa (97% dos dias; o dia 10 de cada mês
vem sempre vazio). **Recife (Codecipe / Santo Amaro)** é completo até meados de 2025. Os demais não têm dados
no período.

## `openmeteo_recife_horario.csv` — temperatura, umidade e chuva horárias, Open-Meteo

Colunas: `hora`, `temp_c`, `ur_pct`, `chuva_mm`.

Fonte: Open-Meteo Historical Weather API (reanálise; ERA5 e modelos operacionais), ponto -8,05 / -34,92:

```
https://archive-api.open-meteo.com/v1/archive?latitude=-8.05&longitude=-34.92&start_date=2023-10-01&end_date=2026-10-31&hourly=temperature_2m,relative_humidity_2m,precipitation&timezone=America%2FRecife&format=csv
```

O portal do INMET estava em manutenção na coleta. A chuva do Open-Meteo só preenche os dias sem leitura nos
dois postos da APAC (12 dias): ela acompanha o ritmo da APAC (Spearman 0,83 por quinzena), mas subestima o
volume anual em 32% (2024) e 42% (2025).

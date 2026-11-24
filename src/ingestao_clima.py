"""Clima diário do Recife a partir de duas fontes.

- Chuva: APAC, postos pluviométricos convencionais (leitura diária às 9h).
  Alto da Brasileira é o posto principal; Santo Amaro cobre os dias em que ele está vazio.
  Dias sem nenhum dos dois recebem a chuva do Open-Meteo (marcados em `chuva_fonte`).
- Temperatura e umidade relativa: Open-Meteo (reanálise), dados horários agregados por dia,
  porque o portal do INMET estava em manutenção e as estações da APAC têm lacunas em 2024.
"""
from __future__ import annotations

import logging

import pandas as pd

from src import config

log = logging.getLogger(__name__)


def ler_openmeteo() -> pd.DataFrame:
    hor = pd.read_csv(config.CLIMA / "openmeteo_recife_horario.csv", parse_dates=["hora"])
    dia = hor.set_index("hora").resample("D").agg(
        {"temp_c": ["mean", "min", "max"], "ur_pct": "mean", "chuva_mm": "sum"})
    dia.columns = ["temp_media", "temp_min", "temp_max", "ur_media", "chuva_openmeteo"]
    dia.index.name = "data"
    return dia


def ler_apac() -> pd.DataFrame:
    apac = pd.read_csv(config.CLIMA / "apac_chuva_recife_diaria.csv", parse_dates=["data"])
    tab = apac.pivot_table(index="data", columns="posto", values="chuva_mm", aggfunc="first")
    return pd.DataFrame({
        "chuva_principal": tab.get(config.POSTO_CHUVA_PRINCIPAL),
        "chuva_reserva": tab.get(config.POSTO_CHUVA_RESERVA),
    })


def clima_diario() -> pd.DataFrame:
    om, apac = ler_openmeteo(), ler_apac()
    df = om.join(apac, how="left")
    df["chuva_mm"] = df["chuva_principal"]
    df["chuva_fonte"] = "apac_alto_brasileira"
    sem = df["chuva_mm"].isna() & df["chuva_reserva"].notna()
    df.loc[sem, "chuva_mm"] = df.loc[sem, "chuva_reserva"]
    df.loc[sem, "chuva_fonte"] = "apac_santo_amaro"
    sem = df["chuva_mm"].isna()
    df.loc[sem, "chuva_mm"] = df.loc[sem, "chuva_openmeteo"]
    df.loc[sem, "chuva_fonte"] = "openmeteo"
    df["chuva_mm"] = df["chuva_mm"].astype(float)
    log.info("Fonte da chuva diária: %s", df["chuva_fonte"].value_counts().to_dict())
    return df


def executar() -> pd.DataFrame:
    df = clima_diario()
    config.PROCESSADOS.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(config.PROCESSADOS / "clima_diario.csv")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    executar()

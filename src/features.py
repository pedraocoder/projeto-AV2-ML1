"""Junta clima e ovitrampas por ciclo e cria as defasagens (lags), como em Steindorf et al. (2025).

Clima de um ciclo = 15 dias que terminam na data mediana de coleta (o tempo que a palheta
ficou em campo). Defasagem k = a mesma janela deslocada k ciclos (15·k dias) para trás.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config

log = logging.getLogger(__name__)

VARS_CLIMA = ["temp_media", "temp_min", "temp_max", "ur_media", "chuva_mm"]
SOMA = {"chuva_mm"}  # as demais variáveis entram como média da janela


def janela(clima: pd.DataFrame, fim: pd.Timestamp, dias: int = config.JANELA_DIAS) -> dict:
    trecho = clima.loc[fim - pd.Timedelta(days=dias - 1): fim, VARS_CLIMA]
    if len(trecho) < dias:
        return {v: np.nan for v in VARS_CLIMA}
    return {v: (trecho[v].sum() if v in SOMA else trecho[v].mean()) for v in VARS_CLIMA}


def adicionar_clima(serie: pd.DataFrame, clima: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for data in serie["data"]:
        reg = {}
        for k in range(config.MAX_DEFASAGEM + 1):
            fim = data - pd.Timedelta(days=config.JANELA_DIAS * k)
            reg.update({f"{v}_lag{k}": x for v, x in janela(clima, fim).items()})
        linhas.append(reg)
    return pd.concat([serie.reset_index(drop=True), pd.DataFrame(linhas)], axis=1)


def adicionar_defasagens_ovos(base: pd.DataFrame, grupo: str | None = None, n: int = 2) -> pd.DataFrame:
    base = base.sort_values(([grupo] if grupo else []) + ["t"]).copy()
    alvo = base.groupby(grupo)["ido"] if grupo else base["ido"]
    for k in range(1, n + 1):
        base[f"ido_lag{k}"] = alvo.shift(k)
    return base


def adicionar_calendario(base: pd.DataFrame) -> pd.DataFrame:
    dia_ano = base["data"].dt.dayofyear
    base["mes"] = base["data"].dt.month
    base["sen_ano"] = np.sin(2 * np.pi * dia_ano / 365.25)
    base["cos_ano"] = np.cos(2 * np.pi * dia_ano / 365.25)
    return base


def correlacao_defasada(base: pd.DataFrame, alvo: str = "ido") -> pd.DataFrame:
    """Spearman entre o alvo e cada variável climática em cada defasagem (Fig. 5 do artigo)."""
    linhas = []
    for v in VARS_CLIMA:
        for k in range(config.MAX_DEFASAGEM + 1):
            par = base[[alvo, f"{v}_lag{k}"]].dropna()
            r, p = spearmanr(par[alvo], par[f"{v}_lag{k}"])
            linhas.append({"variavel": v, "lag": k, "rho": r, "p_valor": p, "n": len(par)})
    return pd.DataFrame(linhas)


def escolher_defasagens(corr: pd.DataFrame) -> dict[str, int]:
    """Para cada variável, a defasagem de maior |rho| (critério do artigo)."""
    idx = corr.assign(abs_rho=corr["rho"].abs()).groupby("variavel")["abs_rho"].idxmax()
    return {r.variavel: int(r.lag) for r in corr.loc[idx].itertuples()}


def executar() -> dict[str, pd.DataFrame]:
    clima = pd.read_csv(config.PROCESSADOS / "clima_diario.csv", parse_dates=["data"]).set_index("data")
    cidade = pd.read_csv(config.PROCESSADOS / "ovt_cidade_ciclo.csv", parse_dates=["data"])
    ds = pd.read_csv(config.PROCESSADOS / "ovt_ds_ciclo.csv", parse_dates=["data"])

    base_cidade = adicionar_calendario(adicionar_defasagens_ovos(adicionar_clima(cidade, clima)))
    base_ds = adicionar_calendario(adicionar_defasagens_ovos(adicionar_clima(ds, clima), grupo="ds"))

    # As defasagens são escolhidas só com o período de treino (2024), para não vazar o teste
    corr_treino = correlacao_defasada(base_cidade[base_cidade["ano"] == 2024])
    corr_total = correlacao_defasada(base_cidade)
    lags = escolher_defasagens(corr_treino)

    base_cidade.to_csv(config.PROCESSADOS / "base_cidade.csv", index=False)
    base_ds.to_csv(config.PROCESSADOS / "base_ds.csv", index=False)
    pd.concat([corr_treino.assign(periodo="treino_2024"), corr_total.assign(periodo="2024_2026")]).to_csv(
        config.PROCESSADOS / "correlacao_defasada.csv", index=False)
    (config.PROCESSADOS / "lags_escolhidos.json").write_text(json.dumps(lags, indent=2))
    log.info("Defasagens escolhidas (treino 2024): %s", lags)
    return {"cidade": base_cidade, "ds": base_ds}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    executar()

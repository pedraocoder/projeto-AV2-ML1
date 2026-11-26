"""Teste de Diebold-Mariano: os modelos superam a persistência de forma estatisticamente distinguível?

O teste compara as perdas de duas previsões ciclo a ciclo (d_t = perda_modelo - perda_referência) e pergunta
se a média de d_t é diferente de zero. Usa a correção de Harvey, Leybourne e Newbold (1997) para amostras
pequenas e a distribuição t com n - 1 graus de liberdade, porque os conjuntos de teste têm 24 ciclos (2025)
e 12 ciclos (2026). Horizonte de um passo, então a variância de d_t não precisa de termos de autocovariância.

Saída: data/processed/diebold_mariano.csv. Lê só as previsões já salvas pelo treino e pela previsão de 2026.

Uso: python -m src.comparacao
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def diebold_mariano(erro_modelo, erro_ref, h: int = 1, perda: str = "abs") -> dict[str, float]:
    """Estatística DM com a correção HLN. Negativa quando o modelo erra menos que a referência."""
    e1, e2 = np.asarray(erro_modelo, float), np.asarray(erro_ref, float)
    ok = ~(np.isnan(e1) | np.isnan(e2))
    e1, e2 = e1[ok], e2[ok]
    f = np.abs if perda == "abs" else np.square
    d = f(e1) - f(e2)
    n = len(d)
    media = d.mean()
    dc = d - media
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = media / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    estat = dm * hln
    p = 2 * stats.t.sf(np.abs(estat), df=n - 1)
    return {"n": n, "dif_media_perda": media, "estatistica": estat, "p_valor": p}


def _holdout_2025() -> list[dict]:
    p = pd.read_csv(config.PROCESSADOS / "previsoes_holdout.csv")
    p = p[(p["nivel"] == "cidade") & (p["conjunto_dados"] == "teste")]
    p["erro"] = p["previsto"] - p["observado"]
    ref = p[p["modelo"] == "referencia_persistencia"].set_index("t")["erro"]
    linhas = []
    for (modelo, conjunto), g in p[~p["modelo"].str.startswith("referencia")].groupby(["modelo", "conjunto"]):
        e = g.set_index("t")["erro"].reindex(ref.index)
        for perda in ("abs", "quad"):
            linhas.append({"teste": "holdout 2025", "modelo": modelo, "conjunto": conjunto, "perda": perda,
                           "mae_modelo": e.abs().mean(), "mae_persistencia": ref.abs().mean(),
                           **diebold_mariano(e, ref, perda=perda)})
    return linhas


def _previsao_2026() -> list[dict]:
    """Um passo em 2026, modelos retreinados em 2024-2025. A persistência é o IDO observado no ciclo anterior."""
    prev = pd.read_csv(config.PROCESSADOS / "previsao_2026.csv").dropna(subset=["observado", "um_passo"])
    cidade = pd.read_csv(config.PROCESSADOS / "ovt_cidade_ciclo.csv").sort_values("t")
    anterior = cidade.set_index("t")["ido"].shift(1)
    linhas = []
    for (modelo, conjunto), g in prev.groupby(["modelo", "conjunto"]):
        g = g.set_index("t")
        e = g["um_passo"] - g["observado"]
        ref = anterior.reindex(g.index) - g["observado"]
        for perda in ("abs", "quad"):
            linhas.append({"teste": "2026 um passo", "modelo": modelo, "conjunto": conjunto, "perda": perda,
                           "mae_modelo": e.abs().mean(), "mae_persistencia": ref.abs().mean(),
                           **diebold_mariano(e, ref, perda=perda)})
    return linhas


def executar() -> pd.DataFrame:
    res = pd.DataFrame(_holdout_2025() + _previsao_2026())
    res = res.sort_values(["teste", "perda", "mae_modelo"]).reset_index(drop=True)
    res.to_csv(config.PROCESSADOS / "diebold_mariano.csv", index=False)
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    r = executar()
    print(r[r["perda"] == "abs"].round(3).to_string(index=False))

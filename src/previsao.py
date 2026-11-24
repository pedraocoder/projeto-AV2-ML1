"""Previsão do ano seguinte (2026) com os modelos retreinados em 2024–2025.

Dois modos, porque respondem a perguntas diferentes:
- um_passo: a cada ciclo o modelo recebe o IDO observado do ciclo anterior. É o uso operacional
  (prever a próxima quinzena com a leitura mais recente). Só existe onde há 2026 observado (ciclos 1–12).
- recursivo: o modelo só conhece o último ciclo de 2025 e usa a própria previsão como IDO anterior
  dali em diante. É a "previsão do ano seguinte" do artigo, sem ver nenhuma palheta de 2026.

O clima de 2026 é o observado até 31/10/2026; para as janelas depois disso usa-se a climatologia
(média de 2024–2025 no mesmo ciclo do ano), marcada na coluna `clima_fonte`.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone

from src import config, features
from src.modelagem import catalogo, conjuntos, metricas, montar
from src.treino import NOME_MODELO_REGISTRADO, _converter, agregar_para_cidade

log = logging.getLogger(__name__)
ANO = 2026
CICLOS_ANO = 24


def _base_completa(nivel: str) -> pd.DataFrame:
    painel = nivel != "cidade"
    df = pd.read_csv(config.PROCESSADOS / ("base_ds.csv" if painel else "base_cidade.csv"), parse_dates=["data"])
    clima = pd.read_csv(config.PROCESSADOS / "clima_diario.csv", parse_dates=["data"]).set_index("data")
    obs = df[df["ano"] == ANO]
    ultimo = obs["ciclo"].max()
    data_ultima = obs.groupby("ciclo")["data"].median().loc[ultimo]
    futuros = pd.DataFrame({"ano": ANO, "ciclo": range(ultimo + 1, CICLOS_ANO + 1)})
    futuros["data"] = [data_ultima + pd.Timedelta(days=config.JANELA_DIAS * k) for k in range(1, len(futuros) + 1)]
    if painel:
        futuros = futuros.merge(pd.DataFrame({"ds": sorted(df["ds"].unique())}), how="cross")
        pesos = obs.groupby("ds")["n_lidas"].mean()
        futuros["n_lidas"] = futuros["ds"].map(pesos)
    futuros = features.adicionar_clima(futuros, clima)
    futuros["clima_fonte"] = "observado"
    # Janelas que passam de 31/10/2026: climatologia do mesmo ciclo em 2024–2025
    cols_clima = [c for c in futuros.columns if any(c.startswith(v) for v in features.VARS_CLIMA)]
    normal = df[df["ano"].isin([2024, 2025])].groupby("ciclo")[cols_clima].mean()
    falta = futuros[cols_clima].isna().any(axis=1)
    for c in cols_clima:
        futuros.loc[futuros[c].isna(), c] = futuros.loc[futuros[c].isna(), "ciclo"].map(normal[c])
    futuros.loc[falta, "clima_fonte"] = "climatologia"
    t0 = df["t"].max()
    futuros["t"] = t0 + futuros["ciclo"] - ultimo
    df["clima_fonte"] = "observado"
    return pd.concat([df, futuros], ignore_index=True).sort_values(["t"] + (["ds"] if painel else [])).reset_index(drop=True)


def _ajustar(nome: str, conjunto: str, nivel: str, params: dict, treino: pd.DataFrame):
    colunas, alvo = conjuntos()[conjunto]
    cols = colunas + (["ds"] if nivel != "cidade" else [])
    est, _, _ = montar(nome, cols, nivel != "cidade", alvo)
    prefixo = "estimador__modelo__" if alvo == "variacao" else "modelo__"
    est = clone(est).set_params(**{f"{prefixo}{k}": _converter(v) for k, v in params.items()})
    return est.fit(treino[cols], treino["ido"]), cols


def _recursivo(modelo, cols, df26: pd.DataFrame, ultimo_obs: pd.Series | float, painel: bool) -> np.ndarray:
    """Prevê ciclo a ciclo, alimentando ido_lag1 com a previsão anterior (por distrito, no painel)."""
    df26 = df26.copy()
    prev = np.empty(len(df26))
    anterior = ultimo_obs.copy() if painel else ultimo_obs
    for t in sorted(df26["t"].unique()):
        idx = np.where(df26["t"].values == t)[0]
        bloco = df26.iloc[idx].copy()
        bloco["ido_lag1"] = bloco["ds"].map(anterior).values if painel else anterior
        p = modelo.predict(bloco[cols])
        prev[idx] = p
        anterior = pd.Series(p, index=bloco["ds"].values) if painel else float(p[0])
    return prev


def executar():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    campeao = pd.read_csv(config.PROCESSADOS / "campeao.csv").iloc[0]
    resultados = pd.read_csv(config.PROCESSADOS / "resultados_holdout.csv")
    nivel, conjunto = campeao["nivel"], campeao["conjunto"]
    painel = nivel != "cidade"
    df = _base_completa(nivel)
    treino = df[df["ano"].isin([2024, 2025]) & df["ido_lag1"].notna()]
    df26 = df[df["ano"] == ANO]
    ultimo = df[(df["ano"] == 2025) & (df["ciclo"] == df[df["ano"] == 2025]["ciclo"].max())]
    ultimo_obs = ultimo.set_index("ds")["ido"] if painel else float(ultimo["ido"].iloc[0])

    mlflow.set_experiment("previsao-2026")
    saidas = []
    for nome in catalogo(conjuntos()[conjunto][0] + (["ds"] if painel else []), painel):
        run_holdout = resultados[(resultados.nivel == nivel) & (resultados.modelo == nome) &
                                 (resultados.conjunto == conjunto)].iloc[0]
        params = {k: v for k, v in mlflow.get_run(run_holdout.run_id).data.params.items()
                  if k not in {"variaveis", "busca", "cv", "n_treino", "n_teste", "alvo"}}
        modelo, cols = _ajustar(nome, conjunto, nivel, params, treino)

        obs = df26[df26["ido"].notna()]
        um_passo = modelo.predict(obs[cols])
        recursivo = _recursivo(modelo, cols, df26, ultimo_obs, painel)

        prev = df26[["t", "data", "ano", "ciclo", "clima_fonte"] + (["ds", "n_lidas"] if painel else []) + ["ido"]].copy()
        prev = prev.rename(columns={"ido": "observado"})
        prev["recursivo"] = recursivo
        prev["um_passo"] = np.nan
        prev.loc[obs.index, "um_passo"] = um_passo
        prev["modelo"], prev["nivel"], prev["conjunto"] = nome, nivel, conjunto
        saidas.append(prev)

        met = {}
        for modo in ("um_passo", "recursivo"):
            base_m = prev.dropna(subset=["observado"])
            if painel:
                cid = agregar_para_cidade(base_m.rename(columns={modo: "previsto"}).assign(conjunto_dados="2026"))
                met.update(metricas(cid["observado"], cid["previsto"], f"2026_{modo}"))
            else:
                met.update(metricas(base_m["observado"], base_m[modo], f"2026_{modo}"))
        e_campeao = nome == campeao["modelo"]
        with mlflow.start_run(run_name=f"{nome}-{conjunto}-2026"):
            mlflow.set_tags({"nivel": nivel, "modelo": nome, "conjunto": conjunto, "treino": "2024–2025",
                             "campeao": str(e_campeao)})
            mlflow.log_params({**params, "variaveis": str(cols)[:500], "ciclos_observados_2026": int(obs["ciclo"].nunique())})
            mlflow.log_metrics({k: float(v) for k, v in met.items() if pd.notna(v)})
            with tempfile.TemporaryDirectory() as tmp:
                arq = Path(tmp) / "previsao_2026.csv"
                prev.to_csv(arq, index=False)
                mlflow.log_artifact(str(arq))
            info = mlflow.sklearn.log_model(modelo, name="modelo", serialization_format="cloudpickle",
                                            input_example=treino[cols].head(3))
            if e_campeao:  # versão de produção: mesmo modelo campeão, retreinado com 2024 e 2025
                versao = mlflow.register_model(info.model_uri, NOME_MODELO_REGISTRADO)
                cli = mlflow.MlflowClient()
                cli.set_registered_model_alias(NOME_MODELO_REGISTRADO, "producao", versao.version)
                cli.update_model_version(NOME_MODELO_REGISTRADO, versao.version,
                                         description=f"{nome} · {conjunto} · {nivel} · retreinado em 2024–2025")
        log.info("2026 %s: MAE um passo %.1f | recursivo %.1f", nome, met["mae_2026_um_passo"], met["mae_2026_recursivo"])

    out = pd.concat(saidas, ignore_index=True)
    out.to_csv(config.PROCESSADOS / "previsao_2026.csv", index=False)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    executar()

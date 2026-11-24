"""Treina e compara os modelos, registrando tudo no MLflow.

Experimentos:
- holdout-2025-cidade: série da cidade, treino 2024, teste 2025 inteiro (desenho do artigo);
- holdout-2025-painel-ds: painel dos 8 distritos, mesmo corte temporal;
- leave-one-ds-out: treina em 7 distritos (2024) e testa no distrito deixado de fora (2025).

Cada modelo roda com e sem a defasagem do IDO (`clima` × `clima_ido`), como no artigo, e numa terceira
formulação que prevê a variação do IDO (`clima_ido_var`), extensão deste trabalho.
Hiperparâmetros: Grid Search (KNN, Árvore) ou Random Search (RF, AdaBoost, XGBoost), sempre com
validação cruzada temporal dentro do treino.

Uso: python -m src.treino   (MLFLOW_TRACKING_URI define o servidor; padrão http://127.0.0.1:5000)
"""
from __future__ import annotations

import logging
import os
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src import config, estilo
from src.modelagem import (DS_ORDEM, DivisaoTemporal, SEMENTE, ajustar_sarimax, catalogo, conjuntos, limpar_nome_param,
                           metricas, montar, prever_sarimax_um_passo)

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

ANO_TREINO, ANO_TESTE = 2024, 2025
N_ITER_RANDOM = 30
NOME_MODELO_REGISTRADO = "ovocast-ido"


def base(nivel: str) -> pd.DataFrame:
    arq = "base_cidade.csv" if nivel == "cidade" else "base_ds.csv"
    df = pd.read_csv(config.PROCESSADOS / arq, parse_dates=["data"])
    df = df[df["ido_lag1"].notna()]  # mesmas linhas para os dois conjuntos de variáveis
    ordem = ["t"] + (["ds"] if nivel != "cidade" else [])
    return df.sort_values(ordem).reset_index(drop=True)


def _figura_real_previsto(datas, y, yhat_tr, yhat_te, n_tr, titulo) -> plt.Figure:
    estilo.aplicar()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(datas, y, color=estilo.TEXTO_2, marker="o", ms=3, lw=1.2, label="observado")
    ax.plot(datas[:n_tr], yhat_tr, color=estilo.AZUL, label="ajuste (treino)")
    ax.plot(datas[n_tr:], yhat_te, color=estilo.LARANJA, ls="--", label="previsão (teste)")
    ax.axvline(datas[n_tr], color=estilo.EIXO, lw=1)
    ax.set_ylabel("IDO"); ax.set_title(titulo); ax.legend(ncol=3, loc="upper left")
    return fig


def _registrar_run(nome_run: str, tags: dict, params: dict, met: dict, previsoes: pd.DataFrame,
                   modelo=None, X_exemplo: pd.DataFrame | None = None, figura: plt.Figure | None = None) -> str:
    with mlflow.start_run(run_name=nome_run) as run:
        mlflow.set_tags(tags)
        mlflow.log_params({k: (str(v)[:500]) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in met.items() if pd.notna(v)})
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "previsoes.csv"
            previsoes.to_csv(caminho, index=False)
            mlflow.log_artifact(str(caminho))
            if figura is not None:
                fig_path = Path(tmp) / "real_vs_previsto.png"
                figura.savefig(fig_path); plt.close(figura)
                mlflow.log_artifact(str(fig_path))
        if modelo is not None:
            mlflow.sklearn.log_model(modelo, name="modelo", serialization_format="cloudpickle",
                                     input_example=X_exemplo.head(3) if X_exemplo is not None else None)
        return run.info.run_id


def agregar_para_cidade(prev: pd.DataFrame) -> pd.DataFrame:
    """Média ponderada pelas palhetas lidas: transforma a previsão por distrito em previsão da cidade."""
    g = prev.assign(p=prev["previsto"] * prev["n_lidas"], o=prev["observado"] * prev["n_lidas"])
    out = g.groupby(["t", "data", "conjunto_dados"]).agg(p=("p", "sum"), o=("o", "sum"), n=("n_lidas", "sum")).reset_index()
    return out.assign(previsto=out.p / out.n, observado=out.o / out.n)[["t", "data", "conjunto_dados", "observado", "previsto"]]


# ------------------------------------------------------------------ holdout
def holdout(nivel: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    painel = nivel != "cidade"
    df = base(nivel)
    tr, te = df[df["ano"] == ANO_TREINO], df[df["ano"] == ANO_TESTE]
    mlflow.set_experiment(f"holdout-2025-{'cidade' if not painel else 'painel-ds'}")
    resultados, todas_prev = [], []

    def guardar(modelo_nome, conjunto, yhat_tr, yhat_te, params, extra_met=None, modelo=None, X_ex=None):
        met = {**metricas(tr["ido"], yhat_tr, "treino"), **metricas(te["ido"], yhat_te, "teste"), **(extra_met or {})}
        prev = pd.concat([
            tr.assign(conjunto_dados="treino", previsto=yhat_tr), te.assign(conjunto_dados="teste", previsto=yhat_te)
        ])[["t", "data", "ano", "ciclo"] + (["ds", "n_lidas"] if painel else []) + ["ido", "previsto", "conjunto_dados"]]
        prev = prev.rename(columns={"ido": "observado"})
        if painel:  # métrica no nível da cidade, comparável com os modelos da série única
            cid = agregar_para_cidade(prev)
            c_te = cid[cid.conjunto_dados == "teste"]
            met.update({k.replace("teste", "teste_cidade"): v for k, v in metricas(c_te.observado, c_te.previsto, "teste").items()})
        tt = pd.concat([tr, te])
        fig = None if painel else _figura_real_previsto(tt["data"].values, tt["ido"].values, yhat_tr, yhat_te, len(tr),
                                                         f"{modelo_nome} · {conjunto}")
        run_id = _registrar_run(f"{modelo_nome}-{conjunto}",
                                {"nivel": nivel, "modelo": modelo_nome, "conjunto": conjunto, "validacao": "holdout 2024→2025"},
                                {**params, "n_treino": len(tr), "n_teste": len(te)}, met, prev, modelo, X_ex, fig)
        resultados.append({"nivel": nivel, "modelo": modelo_nome, "conjunto": conjunto, "run_id": run_id, **met})
        todas_prev.append(prev.assign(nivel=nivel, modelo=modelo_nome, conjunto=conjunto))

    # Referências simples: sem elas não dá para saber se um modelo aprendeu algo
    chave = ["ds"] if painel else []
    sazonal = df.assign(ano=df["ano"] + 1)[["ano", "ciclo"] + chave + ["ido"]].rename(columns={"ido": "ido_ano_anterior"})
    te_s = te.merge(sazonal, on=["ano", "ciclo"] + chave, how="left")
    media_tr = tr.groupby(chave)["ido"].transform("mean") if painel else pd.Series(tr["ido"].mean(), index=tr.index)
    media_te = te[chave].merge(tr.groupby(chave)["ido"].mean().rename("m").reset_index(), on=chave,
                               how="left")["m"].values if painel else np.full(len(te), tr["ido"].mean())
    guardar("referencia_persistencia", "ido_lag1", tr["ido_lag1"].values, te["ido_lag1"].values, {"regra": "ŷ(t) = IDO(t-1)"})
    guardar("referencia_media_treino", "-", media_tr.values, media_te, {"regra": "média de 2024"})
    guardar("referencia_sazonal", "-", np.full(len(tr), np.nan), te_s["ido_ano_anterior"].values,
            {"regra": "ŷ(t) = IDO do mesmo ciclo no ano anterior (sem valor no treino)"})

    for conjunto, (colunas, alvo) in conjuntos().items():
        cols = colunas + (["ds"] if painel else [])
        X_tr, X_te = tr[cols], te[cols]
        cv = DivisaoTemporal(tr["t"], n_splits=4)
        for nome in catalogo(cols, painel):
            est, espaco, tipo = montar(nome, cols, painel, alvo)
            Busca = GridSearchCV if tipo == "grid" else RandomizedSearchCV
            kw = {} if tipo == "grid" else {"n_iter": N_ITER_RANDOM, "random_state": SEMENTE}
            busca = Busca(est, espaco, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1, **kw)
            busca.fit(X_tr, tr["ido"])
            m = busca.best_estimator_
            params = {**{limpar_nome_param(k): v for k, v in busca.best_params_.items()},
                      "alvo": alvo, "variaveis": cols, "busca": tipo, "cv": "janela crescente, 4 dobras"}
            guardar(nome, conjunto, m.predict(X_tr), m.predict(X_te), params, {"mae_cv": -busca.best_score_}, m, X_tr)
            log.info("%s %s %s: MAE teste %.1f", nivel, nome, conjunto, resultados[-1]["mae_teste"])

        if alvo != "nivel":
            continue
        # SARIMAX: na cidade, uma série; no painel, uma série por distrito
        com_ar = "ido_lag1" in colunas
        exog = [c for c in colunas if c != "ido_lag1"]  # no SARIMAX, o termo AR faz o papel de ido_lag1
        yhat_tr, yhat_te, ordens = np.empty(len(tr)), np.empty(len(te)), {}
        grupos = df.groupby("ds") if painel else [("cidade", df)]
        for g, sub in grupos:
            sub_tr = sub[sub["ano"] == ANO_TREINO]
            ordem, res = ajustar_sarimax(sub_tr["ido"], sub_tr[exog], com_ar)
            alvo = sub[sub["ano"].isin([ANO_TREINO, ANO_TESTE])]
            um_passo = prever_sarimax_um_passo(res, alvo["ido"], alvo[exog], len(sub_tr))
            idx_tr = tr.index[tr["ds"] == g] if painel else tr.index
            idx_te = te.index[te["ds"] == g] if painel else te.index
            yhat_tr[tr.index.get_indexer(idx_tr)] = res.fittedvalues
            yhat_te[te.index.get_indexer(idx_te)] = um_passo
            ordens[g] = ordem
        guardar("sarimax", conjunto, yhat_tr, yhat_te, {"ordem": ordens, "exog": exog, "selecao": "menor AIC"})
        log.info("%s sarimax %s: MAE teste %.1f", nivel, conjunto, resultados[-1]["mae_teste"])

    return pd.DataFrame(resultados), pd.concat(todas_prev)


# ------------------------------------------------------------------ leave-one-DS-out
def deixa_um_distrito_fora(res_painel: pd.DataFrame) -> pd.DataFrame:
    """Generalização espacial: os hiperparâmetros vêm do holdout do painel; o distrito testado nunca é visto."""
    df = base("painel")
    mlflow.set_experiment("leave-one-ds-out")
    linhas = []
    for conjunto, (colunas, alvo) in conjuntos().items():
        prefixo = "estimador__modelo__" if alvo == "variacao" else "modelo__"
        for nome in catalogo(colunas, painel=False):
            est, _, _ = montar(nome, colunas, False, alvo)
            run = res_painel[(res_painel.modelo == nome) & (res_painel.conjunto == conjunto)].iloc[0]
            params = {k: v for k, v in mlflow.get_run(run.run_id).data.params.items()
                      if k not in {"variaveis", "busca", "cv", "n_treino", "n_teste", "alvo"}}
            modelo = clone(est).set_params(**{f"{prefixo}{k}": _converter(v) for k, v in params.items()})
            maes, prev = {}, []
            for ds in DS_ORDEM:
                tr = df[(df.ds != ds) & (df.ano == ANO_TREINO)]
                te = df[(df.ds == ds) & (df.ano == ANO_TESTE)]
                m = clone(modelo).fit(tr[colunas], tr["ido"])
                yhat = m.predict(te[colunas])
                maes[f"mae_ds_{ds}"] = float(np.mean(np.abs(te["ido"].values - yhat)))
                prev.append(te[["t", "data", "ds", "ido"]].assign(previsto=yhat))
            met = {**maes, "mae_medio": float(np.mean(list(maes.values())))}
            run_id = _registrar_run(f"{nome}-{conjunto}", {"modelo": nome, "conjunto": conjunto,
                                                          "validacao": "leave-one-DS-out"},
                                    {**params, "variaveis": colunas}, met, pd.concat(prev))
            linhas.append({"modelo": nome, "conjunto": conjunto, "run_id": run_id, **met})
            log.info("LODO %s %s: MAE médio %.1f", nome, conjunto, met["mae_medio"])
    return pd.DataFrame(linhas)


def _converter(v: str):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return None if v == "None" else v


# ------------------------------------------------------------------ campeão
def registrar_campeao(res: pd.DataFrame) -> pd.Series:
    """Menor MAE de teste no nível da cidade entre os modelos de aprendizado (exclui referências)."""
    cand = res[~res.modelo.str.startswith("referencia") & (res.modelo != "sarimax")].copy()
    cand["mae_cidade"] = cand["mae_teste_cidade"].fillna(cand["mae_teste"])
    melhor = cand.sort_values("mae_cidade").iloc[0]
    versao = mlflow.register_model(f"runs:/{melhor.run_id}/modelo", NOME_MODELO_REGISTRADO)
    cliente = mlflow.MlflowClient()
    cliente.set_registered_model_alias(NOME_MODELO_REGISTRADO, "campeao", versao.version)
    cliente.update_model_version(NOME_MODELO_REGISTRADO, versao.version,
                                 description=f"{melhor.modelo} · {melhor.conjunto} · nível {melhor.nivel} · "
                                             f"MAE teste (cidade) {melhor.mae_cidade:.1f}")
    log.info("Campeão: %s %s (%s), MAE cidade %.1f -> %s v%s", melhor.modelo, melhor.conjunto, melhor.nivel,
             melhor.mae_cidade, NOME_MODELO_REGISTRADO, versao.version)
    return melhor


def executar():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    res_c, prev_c = holdout("cidade")
    res_p, prev_p = holdout("painel")
    lodo = deixa_um_distrito_fora(res_p)
    res = pd.concat([res_c, res_p], ignore_index=True)
    res.to_csv(config.PROCESSADOS / "resultados_holdout.csv", index=False)
    pd.concat([prev_c, prev_p]).to_csv(config.PROCESSADOS / "previsoes_holdout.csv", index=False)
    lodo.to_csv(config.PROCESSADOS / "resultados_lodo.csv", index=False)
    campeao = registrar_campeao(res)
    campeao.to_frame().T.to_csv(config.PROCESSADOS / "campeao.csv", index=False)
    return res, lodo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    executar()

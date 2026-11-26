"""Extensão: estações disseminadoras de larvicida (EDL).

A EDL é um pote com água e larvicida (piriproxifeno) instalado num ponto estratégico (PE): a fêmea que pousa
nele leva o produto para os criadouros vizinhos. A extensão pergunta se as EDLs mudam a contagem de ovos das
ovitrampas e se a distância até elas ajuda a prever essa contagem. Tudo no nível da armadilha:

1. corte transversal: armadilhas mais perto de uma EDL têm menos ovos que as outras do mesmo bairro,
   no mesmo ciclo?
2. previsão: a distância à EDL mais próxima e o número de EDLs num raio de 500 m melhoram a previsão
   da contagem da armadilha no ciclo seguinte? Treino 2024, teste 2025, com e sem essas variáveis;
3. antes e depois (tempo desde a instalação): a única instalação com data e coordenada é a do DS VI
   (9 e 10/04/2024, 4 pontos, 31 EDLs). Diferença em diferenças entre as armadilhas a até 500 m desses
   pontos e as do mesmo distrito a mais de 1 km de qualquer EDL, ciclo a ciclo (estudo de evento).

Limitações: 164 dos 351 PEs não têm coordenada (o DS III quase todo), então a distância é medida com erro;
as EDLs vão para os pontos de maior risco (confusão por indicação); só uma instalação tem data e coordenada.

Só resultados agregados vão para data/processed (edl_*.csv). As execuções vão para o MLflow sem o modelo
salvo, porque os modelos treinados no nível da armadilha guardariam dados de armadilha.

Uso: python -m src.edl            (precisa de data/interim, da pasta da GEVACZ e do servidor MLflow)
     python -m src.edl figuras    (refaz só as figuras a partir de data/processed)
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
from scipy.stats import randint, spearmanr, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src import config, estilo, geo
from src.ingestao_ovt import pasta_gevacz, sem_acento, winsorizar
from src.modelagem import SEMENTE, DivisaoTemporal, ModeloVariacao, metricas, variaveis_clima

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

RAIO_VIZINHANCA_M = 500       # vizinhança usada na contagem de EDLs e no grupo "perto"
RAIO_SENSIBILIDADE_M = 300    # raio alternativo do grupo "perto"
RAIO_CONTROLE_M = 1000        # grupo "longe": sem EDL conhecida a menos de 1 km
FAIXAS_M = [0, 200, 400, 600, 1000, np.inf]
ROTULOS_FAIXA = ["até 200 m", "200–400 m", "400–600 m", "600 m–1 km", "mais de 1 km"]
MIN_LEITURAS = 12             # meio ano de leituras para a média da armadilha no corte transversal
VARS_EDL = ["dist_edl_m", "edl_500m"]
ANO_TREINO, ANO_TESTE = 2024, 2025
N_BOOT = 1000
N_ITER_RANDOM = 6


# ---------------------------------------------------------------- dados
def edl_no_raio(arm: pd.DataFrame, pes: pd.DataFrame, raio_m: float) -> pd.Series:
    """Número de EDLs (soma de qt_edl dos PEs com coordenada) a até `raio_m` de cada armadilha."""
    alvo = pes.dropna(subset=["lat", "lon"])
    alvo = alvo[alvo["qt_edl"].fillna(0) > 0]
    dist = geo.haversine_m(arm["lat"].values[:, None], arm["lon"].values[:, None],
                           alvo["lat"].values[None, :], alvo["lon"].values[None, :])
    return pd.Series((dist <= raio_m).astype(float) @ alvo["qt_edl"].to_numpy(), index=arm.index)


def instalacoes_datadas() -> pd.DataFrame:
    """PEs com data de instalação e coordenada: aba "Disseminadoras" do monitoramento do DS VI (jul/2025).

    A planilha do DS VII também tem datas (jan e mar/2026), mas esses pontos não têm coordenada.
    """
    arq = next(pasta_gevacz().glob("ESTA*DISSEMINADORAS*/DS 6/MONITORAMENTO*.xlsx"))
    bruto = pd.read_excel(arq, sheet_name="Disseminadoras", header=None)
    cab = next(i for i in range(len(bruto)) if any("DATA DA INSTALA" in sem_acento(v) for v in bruto.iloc[i].dropna()))
    nomes = [sem_acento(v) if isinstance(v, str) else "" for v in bruto.iloc[cab]]
    df = bruto.iloc[cab + 1:]
    col = lambda trecho: next(j for j, n in enumerate(nomes) if trecho in n)
    pares = [geo.ler_par(a, b) for a, b in zip(df[col("LATITUDE")], df[col("LONGITUDE")])]
    out = pd.DataFrame({"lat": [p[0] for p in pares], "lon": [p[1] for p in pares],
                        "qt_edl": pd.to_numeric(df[col("DISSEMINADORAS")], errors="coerce").to_numpy(),
                        "data_instalacao": pd.to_datetime(df[col("DATA DA INSTALA")], errors="coerce").to_numpy()})
    out = out.dropna(subset=["lat", "lon", "data_instalacao"]).reset_index(drop=True)
    log.info("Instalações com data e coordenada: %d pontos, %d EDLs, %s a %s", len(out), int(out["qt_edl"].sum()),
             out["data_instalacao"].min().date(), out["data_instalacao"].max().date())
    return out


def painel_armadilhas() -> pd.DataFrame:
    """Uma linha por leitura válida (armadilha × ciclo) com distância à EDL, clima e defasagens."""
    leit = pd.read_parquet(config.INTERMEDIARIOS / "leituras_ovt.parquet")
    leit["n_ovos_w"] = winsorizar(leit)  # mesmo tratamento das séries agregadas
    leit = leit[(leit["situacao"] == "lida") & leit["dt_coleta"].notna()]

    arm = pd.read_parquet(config.INTERMEDIARIOS / "armadilhas_geo.parquet").dropna(subset=["lat", "lon"])
    pes = pd.read_parquet(config.INTERMEDIARIOS / "pontos_edl.parquet")
    arm["edl_500m"] = edl_no_raio(arm, pes, RAIO_VIZINHANCA_M)

    base = pd.read_csv(config.PROCESSADOS / "base_cidade.csv", parse_dates=["data"])
    clima = variaveis_clima()
    df = (leit.merge(arm[["id_ovt", "lat", "lon", "dist_edl_m", "edl_500m"]], on="id_ovt", how="inner")
              .merge(base[["ano", "ciclo", "t", "data"] + clima], on=["ano", "ciclo"], how="inner")
              .drop_duplicates(["id_ovt", "t"]))

    media = df.groupby(["bairro", "t"])["n_ovos_w"].transform("mean")
    df["razao_bairro"] = (df["n_ovos_w"] / media).where(media > 0)

    anterior = df[["id_ovt", "t", "n_ovos_w"]].rename(columns={"n_ovos_w": "ido_lag1"}).assign(t=lambda d: d["t"] + 1)
    bairro_ant = (df.groupby(["bairro", "t"])["n_ovos_w"].mean().rename("bairro_lag1").reset_index()
                  .assign(t=lambda d: d["t"] + 1))
    df = df.merge(anterior, on=["id_ovt", "t"], how="left").merge(bairro_ant, on=["bairro", "t"], how="left")
    log.info("Painel de armadilhas: %d leituras, %d armadilhas com coordenada", len(df), df["id_ovt"].nunique())
    return df.sort_values(["id_ovt", "t"]).reset_index(drop=True)


def _bootstrap_media(v: np.ndarray, rng) -> tuple[float, float]:
    medias = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
    return float(np.quantile(medias, 0.025)), float(np.quantile(medias, 0.975))


# ---------------------------------------------------------------- 1. corte transversal
def corte_transversal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Média, por armadilha, da contagem dividida pela média do bairro no ciclo; comparada por faixa de distância.

    O DS III fica de fora: só 8 dos 45 PEs dele têm coordenada, então a distância lá não é confiável.
    """
    rng = np.random.default_rng(SEMENTE)
    usa = df[(df["ds"] != "III") & df["razao_bairro"].notna()]
    arm = usa.groupby("id_ovt").agg(ds=("ds", "first"), dist=("dist_edl_m", "first"),
                                    razao=("razao_bairro", "mean"), n=("razao_bairro", "size"))
    arm = arm[arm["n"] >= MIN_LEITURAS]
    arm["faixa"] = pd.cut(arm["dist"], FAIXAS_M, labels=ROTULOS_FAIXA, right=False)

    linhas = []
    for faixa, g in arm.groupby("faixa", observed=True):
        lo, hi = _bootstrap_media(g["razao"].to_numpy(), rng)
        linhas.append({"faixa": faixa, "armadilhas": len(g), "razao_media": g["razao"].mean(),
                       "ic_inf": lo, "ic_sup": hi})
    faixas = pd.DataFrame(linhas)

    corr = []
    for nome, g in [("todos (exceto III)", arm)] + [(ds, g) for ds, g in arm.groupby("ds")]:
        r = spearmanr(g["dist"], g["razao"])
        corr.append({"recorte": nome, "armadilhas": len(g), "rho": r.statistic, "p_valor": r.pvalue})
    return faixas, pd.DataFrame(corr)


# ---------------------------------------------------------------- 2. previsão
def _catalogo() -> dict[str, tuple[Pipeline, dict, str]]:
    """Espaços de busca menores que os da série da cidade: aqui são ~40 mil linhas de treino."""
    return {
        "knn": (Pipeline([("esc", StandardScaler()), ("modelo", KNeighborsRegressor())]),
                {"modelo__n_neighbors": [15, 30, 60, 120]}, "grid"),
        "random_forest": (Pipeline([("modelo", RandomForestRegressor(n_estimators=120, random_state=SEMENTE, n_jobs=-1))]),
                          {"modelo__max_depth": [6, 10, 14], "modelo__min_samples_leaf": randint(10, 80),
                           "modelo__max_features": [0.5, 1.0]}, "random"),
        "xgboost": (Pipeline([("modelo", XGBRegressor(random_state=SEMENTE, n_jobs=2, objective="reg:squarederror"))]),
                    {"modelo__n_estimators": randint(100, 400), "modelo__max_depth": randint(2, 6),
                     "modelo__learning_rate": uniform(0.02, 0.15), "modelo__subsample": uniform(0.6, 0.4),
                     "modelo__colsample_bytree": uniform(0.6, 0.4), "modelo__min_child_weight": randint(5, 60)},
                    "random"),
    }


def _ajustar(nome: str, colunas: list[str], alvo: str, tr: pd.DataFrame):
    pipe, espaco, tipo = _catalogo()[nome]
    if alvo == "variacao":
        pipe, espaco = ModeloVariacao(pipe), {f"estimador__{k}": v for k, v in espaco.items()}
    cv = DivisaoTemporal(tr["t"], n_splits=4, minimo=8)
    kw = dict(scoring="neg_mean_absolute_error", cv=cv, n_jobs=1)
    busca = (GridSearchCV(pipe, espaco, **kw) if tipo == "grid"
             else RandomizedSearchCV(pipe, espaco, n_iter=N_ITER_RANDOM, random_state=SEMENTE, **kw))
    busca.fit(tr[colunas], tr["n_ovos_w"])
    return busca


def _metricas_armadilha(y, yhat, prefixo: str) -> dict[str, float]:
    """Métricas no nível da armadilha, sem o MAPE: palhetas com zero ovo deixam o erro percentual infinito."""
    return {k: v for k, v in metricas(y, yhat, prefixo).items() if not k.startswith("mape_")}


def _mae_por_ciclo(te: pd.DataFrame, yhat: np.ndarray) -> pd.DataFrame:
    """Média das armadilhas por ciclo: observada e prevista (previsão agregada para a cidade)."""
    return (te.assign(previsto=yhat).groupby(["t", "data"])
              .agg(observado=("n_ovos_w", "mean"), previsto=("previsto", "mean")).reset_index())


def _delta_bootstrap(te: pd.DataFrame, err_base: np.ndarray, err_edl: np.ndarray, rng) -> tuple[float, float, float]:
    """ΔMAE (com EDL − sem EDL) e IC de 95% por bootstrap de armadilhas (erros da mesma armadilha andam juntos)."""
    g = pd.DataFrame({"id": te["id_ovt"].to_numpy(), "b": err_base, "e": err_edl}).groupby("id").agg(
        b=("b", "sum"), e=("e", "sum"), n=("b", "size"))
    b, e, n = g["b"].to_numpy(), g["e"].to_numpy(), g["n"].to_numpy()
    idx = rng.integers(0, len(g), (N_BOOT, len(g)))
    deltas = (e[idx].sum(1) - b[idx].sum(1)) / n[idx].sum(1)
    return float((e.sum() - b.sum()) / n.sum()), float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


def _run(nome: str, tags: dict, params: dict, met: dict, artefatos: dict[str, pd.DataFrame] | None = None,
         figura: plt.Figure | None = None):
    with mlflow.start_run(run_name=nome):
        mlflow.set_tags(tags)
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in met.items() if pd.notna(v)})
        with tempfile.TemporaryDirectory() as tmp:
            for arq, tabela in (artefatos or {}).items():
                tabela.to_csv(Path(tmp) / arq, index=False)
                mlflow.log_artifact(str(Path(tmp) / arq))
            if figura is not None:
                figura.savefig(Path(tmp) / "figura.png")
                mlflow.log_artifact(str(Path(tmp) / "figura.png"))


def previsao(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Holdout 2024 → 2025 no nível da armadilha, com e sem as variáveis de EDL."""
    rng = np.random.default_rng(SEMENTE)
    base = variaveis_clima() + ["ido_lag1", "bairro_lag1"]
    conjuntos = {"sem_edl": base, "com_edl": base + VARS_EDL}
    dados = df.dropna(subset=base + VARS_EDL + ["n_ovos_w"])
    tr = dados[dados["ano"] == ANO_TREINO].reset_index(drop=True)
    te = dados[dados["ano"] == ANO_TESTE].reset_index(drop=True)
    log.info("Previsão por armadilha: %d linhas de treino, %d de teste", len(tr), len(te))
    mlflow.set_experiment("edl-previsao-armadilha")
    params_comuns = {"n_treino": len(tr), "n_teste": len(te), "ano_treino": ANO_TREINO, "ano_teste": ANO_TESTE}

    resultados, erros = [], {}
    for nome_ref, col in [("persistencia_armadilha", "ido_lag1"), ("persistencia_bairro", "bairro_lag1")]:
        met = {**_metricas_armadilha(tr["n_ovos_w"], tr[col], "treino"),
               **_metricas_armadilha(te["n_ovos_w"], te[col], "teste")}
        cid = _mae_por_ciclo(te, te[col].to_numpy())
        met |= metricas(cid["observado"], cid["previsto"], "teste_cidade")
        _run(nome_ref, {"tipo": "referencia"}, {**params_comuns, "previsao": col}, met, {"previsoes_por_ciclo.csv": cid})
        resultados.append({"modelo": nome_ref, "formulacao": "-", "conjunto": "-", **met})

    for alvo in ["nivel", "variacao"]:
        for nome in _catalogo():
            for conj, colunas in conjuntos.items():
                busca = _ajustar(nome, colunas, alvo, tr)
                modelo = busca.best_estimator_
                yhat_tr, yhat_te = modelo.predict(tr[colunas]), modelo.predict(te[colunas])
                met = {**_metricas_armadilha(tr["n_ovos_w"], yhat_tr, "treino"),
                       **_metricas_armadilha(te["n_ovos_w"], yhat_te, "teste"), "mae_cv": -busca.best_score_}
                cid = _mae_por_ciclo(te, yhat_te)
                met |= metricas(cid["observado"], cid["previsto"], "teste_cidade")
                if conj == "com_edl":
                    amostra = te.sample(min(8000, len(te)), random_state=SEMENTE)
                    imp = permutation_importance(modelo, amostra[colunas], amostra["n_ovos_w"], n_repeats=3,
                                                 scoring="neg_mean_absolute_error", random_state=SEMENTE, n_jobs=1)
                    met |= {f"imp_{c}": v for c, v in zip(colunas, imp.importances_mean)}
                erros[(nome, alvo, conj)] = np.abs(te["n_ovos_w"].to_numpy() - yhat_te)
                params = {**params_comuns, **{k.replace("estimador__", "").replace("modelo__", ""): v
                                              for k, v in busca.best_params_.items()},
                          "variaveis": ",".join(colunas), "formulacao": alvo}
                _run(f"{nome}-{alvo}-{conj}", {"modelo": nome, "formulacao": alvo, "conjunto": conj}, params, met,
                     {"previsoes_por_ciclo.csv": cid})
                resultados.append({"modelo": nome, "formulacao": alvo, "conjunto": conj, **met})
                log.info("%s %s %s: MAE teste %.1f, cidade %.1f", nome, alvo, conj, met["mae_teste"],
                         met["mae_teste_cidade"])

    deltas = []
    for alvo in ["nivel", "variacao"]:
        for nome in _catalogo():
            d, lo, hi = _delta_bootstrap(te, erros[(nome, alvo, "sem_edl")], erros[(nome, alvo, "com_edl")], rng)
            deltas.append({"modelo": nome, "formulacao": alvo, "delta_mae": d, "ic_inf": lo, "ic_sup": hi,
                           "mae_sem_edl": erros[(nome, alvo, "sem_edl")].mean(),
                           "mae_com_edl": erros[(nome, alvo, "com_edl")].mean()})
    return pd.DataFrame(resultados), pd.DataFrame(deltas)


# ---------------------------------------------------------------- 3. antes e depois
def _grupos_ds6(df: pd.DataFrame, inst: pd.DataFrame, raio_m: float) -> pd.Series:
    """'perto' (até raio_m de um ponto instalado em abr/2024) ou 'longe' (sem EDL conhecida a menos de 1 km)."""
    arm = df[df["ds"] == "VI"].groupby("id_ovt").agg(lat=("lat", "first"), lon=("lon", "first"),
                                                     dist_edl=("dist_edl_m", "first"))
    d_inst = geo.haversine_m(arm["lat"].values[:, None], arm["lon"].values[:, None],
                             inst["lat"].values[None, :], inst["lon"].values[None, :]).min(axis=1)
    grupo = np.where(d_inst <= raio_m, "perto", np.where(arm["dist_edl"] > RAIO_CONTROLE_M, "longe", ""))
    return pd.Series(grupo, index=arm.index).replace("", np.nan).dropna()


def antes_depois(df: pd.DataFrame, inst: pd.DataFrame, raio_m: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Estudo de evento e diferença em diferenças no log da contagem (log(1 + ovos)).

    Ciclo da instalação (k = 0): o primeiro cuja coleta mediana é posterior à instalação. Ele fica fora das
    janelas porque a palheta estava em campo durante a instalação. A curva é centrada na média pré-instalação.
    """
    rng = np.random.default_rng(SEMENTE)
    grupo = _grupos_ds6(df, inst, raio_m)
    datas = df.groupby("t")["data"].first()
    t0 = int(datas[datas > inst["data_instalacao"].min()].index.min())
    vi = df[df["id_ovt"].isin(grupo.index)].assign(y=lambda d: np.log1p(d["n_ovos_w"]))
    mat = vi.pivot_table(index="id_ovt", columns="t", values="y")
    ts = mat.columns.to_numpy()
    g = grupo.loc[mat.index]
    P, L = mat[g == "perto"].to_numpy(), mat[g == "longe"].to_numpy()
    pre = ts < t0

    ano = df.groupby("t")["ano"].first().loc[ts].to_numpy()
    ciclo = df.groupby("t")["ciclo"].first().loc[ts].to_numpy()
    janelas = {"1–6 ciclos depois": (ts > t0) & (ts <= t0 + 6),
               "resto de 2024": (ts > t0 + 6) & (ano == 2024),
               "2025": ano == 2025,
               "2026 (até jul)": ano == 2026}
    # Placebo: a mesma comparação (ciclos 8–13 contra 1–6 do mesmo ano) em anos sem instalação nova.
    # Se a diferença aparecer também em 2025 e 2026, ela é sazonal, não efeito da instalação.
    c_ini, c_fim = int(ciclo[ts == t0][0]) + 1, int(ciclo[ts == t0][0]) + 6
    placebos = {f"placebo abr/{a}": ((ano == a) & (ciclo >= c_ini) & (ciclo <= c_fim), (ano == a) & (ciclo < c_ini - 1))
                for a in (2025, 2026)}

    def curva(p, l):
        d = np.nanmean(p, axis=0) - np.nanmean(l, axis=0)
        return d - np.nanmean(d[pre])

    est = curva(P, L)
    boot = np.array([curva(P[rng.integers(0, len(P), len(P))], L[rng.integers(0, len(L), len(L))])
                     for _ in range(N_BOOT)])
    evento = pd.DataFrame({"raio_m": raio_m, "t": ts, "data": datas.loc[ts].to_numpy(), "k": ts - t0,
                           "diferenca": est, "ic_inf": np.nanquantile(boot, 0.025, axis=0),
                           "ic_sup": np.nanquantile(boot, 0.975, axis=0),
                           "n_perto": np.sum(~np.isnan(P), axis=0), "n_longe": np.sum(~np.isnan(L), axis=0)})

    linhas = []
    for nome, m in janelas.items():
        did, b = est[m].mean(), boot[:, m].mean(axis=1)
        lo, hi = np.quantile(b, 0.025), np.quantile(b, 0.975)
        linhas.append({"raio_m": raio_m, "janela": nome, "ciclos": int(m.sum()), "did_log": did, "ic_inf": lo,
                       "ic_sup": hi, "efeito_pct": np.expm1(did) * 100, "efeito_pct_inf": np.expm1(lo) * 100,
                       "efeito_pct_sup": np.expm1(hi) * 100})
    for nome, (pos, ant) in placebos.items():
        did_p = est[pos].mean() - est[ant].mean()
        b = boot[:, pos].mean(axis=1) - boot[:, ant].mean(axis=1)
        lo, hi = np.quantile(b, 0.025), np.quantile(b, 0.975)
        linhas.append({"raio_m": raio_m, "janela": nome, "ciclos": int(pos.sum()), "did_log": did_p, "ic_inf": lo,
                       "ic_sup": hi, "efeito_pct": np.expm1(did_p) * 100, "efeito_pct_inf": np.expm1(lo) * 100,
                       "efeito_pct_sup": np.expm1(hi) * 100})
    did = pd.DataFrame(linhas)

    inclinacao = np.polyfit(ts[pre], est[pre], 1)[0]
    incl_boot = np.array([np.polyfit(ts[pre], b[pre], 1)[0] for b in boot])
    resumo = {"armadilhas_perto": len(P), "armadilhas_longe": len(L), "t_instalacao": t0,
              "pre_inclinacao": inclinacao, "pre_inclinacao_inf": np.quantile(incl_boot, 0.025),
              "pre_inclinacao_sup": np.quantile(incl_boot, 0.975),
              "pre_dif_bruta_media": float(np.nanmean(np.nanmean(P, 0)[pre] - np.nanmean(L, 0)[pre]))}
    return evento, did, resumo


# ---------------------------------------------------------------- figuras
def _virgula(casas: int):
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: estilo.br(v, casas).replace("-", "−"))


def figuras():
    """Refaz as três figuras a partir das tabelas agregadas, sem retreinar nada."""
    faixas = pd.read_csv(config.PROCESSADOS / "edl_faixas.csv")
    deltas = pd.read_csv(config.PROCESSADOS / "edl_delta.csv")
    evento = pd.read_csv(config.PROCESSADOS / "edl_evento.csv", parse_dates=["data"])
    inst = pd.Timestamp("2024-04-09")  # instalação no DS VI (aba "Disseminadoras", 9 e 10/04/2024)
    for nome, fig in [("fig16_edl_faixas", figura_faixas(faixas)), ("fig17_edl_previsao", figura_delta(deltas)),
                      ("fig18_edl_evento", figura_evento(evento, inst))]:
        estilo.salvar(fig, nome)
        plt.close(fig)


def figura_faixas(faixas: pd.DataFrame) -> plt.Figure:
    estilo.aplicar()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(faixas))
    ax.axhline(1, color=estilo.EIXO, lw=1)
    ax.errorbar(x, faixas["razao_media"], yerr=[faixas["razao_media"] - faixas["ic_inf"],
                                                 faixas["ic_sup"] - faixas["razao_media"]],
                fmt="o", color=estilo.AZUL, ms=8, elinewidth=2, capsize=0)
    for xi, (_, r) in zip(x, faixas.iterrows()):
        ax.text(xi + 0.08, r["razao_media"], f"{estilo.br(r['razao_media'])}\n{estilo.br(r['armadilhas'], 0)} arm.",
                va="center", ha="left", fontsize=8, color=estilo.TEXTO_2)
    ax.set_xticks(x, faixas["faixa"].astype(str))
    ax.set_xlim(-0.4, len(faixas) - 0.3)
    ax.set_xlabel("Distância da armadilha à EDL mais próxima")
    ax.set_ylabel("Ovos ÷ média do bairro no ciclo")
    from matplotlib.ticker import MultipleLocator
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(_virgula(2))
    ax.set_title("Armadilhas perto de EDL não têm menos ovos que as vizinhas do bairro")
    return fig


def figura_delta(deltas: pd.DataFrame) -> plt.Figure:
    estilo.aplicar()
    rot = {"knn": "KNN", "random_forest": "Random Forest", "xgboost": "XGBoost"}
    d = deltas.assign(rotulo=lambda x: x["modelo"].map(rot) + " · " + x["formulacao"].map(
        {"nivel": "nível", "variacao": "variação"}))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(d))[::-1]
    ax.axvline(0, color=estilo.EIXO, lw=1)
    ax.errorbar(d["delta_mae"], y, xerr=[d["delta_mae"] - d["ic_inf"], d["ic_sup"] - d["delta_mae"]], fmt="o",
                color=estilo.AZUL, ms=7, elinewidth=2, capsize=0)
    ax.set_yticks(y, d["rotulo"])
    ax.grid(axis="x", color=estilo.GRADE, lw=0.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("ΔMAE no teste de 2025 (com EDL − sem EDL), ovos por palheta")
    ax.xaxis.set_major_formatter(_virgula(1))
    ax.set_title("Incluir a distância à EDL quase não muda o erro")
    return fig


def figura_evento(evento: pd.DataFrame, data_inst: pd.Timestamp) -> plt.Figure:
    estilo.aplicar()
    e = evento[evento["raio_m"] == RAIO_VIZINHANCA_M]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axhline(0, color=estilo.EIXO, lw=1)
    ax.fill_between(e["data"], e["ic_inf"], e["ic_sup"], color=estilo.AZUL, alpha=0.15, lw=0, label="IC 95%")
    ax.plot(e["data"], e["diferenca"], color=estilo.AZUL, marker="o", ms=3, lw=1.6,
            label=f"perto (até {RAIO_VIZINHANCA_M} m) − longe (> 1 km)")
    ax.axvline(data_inst, color=estilo.LARANJA, lw=1.5, ls="--")
    ax.text(data_inst, ax.get_ylim()[1], " instalação (abr/2024)", color=estilo.TEXTO_2, va="top", fontsize=9)
    ax.set_ylabel("Diferença em log(1 + ovos)\n(centrada no pré)")
    ax.yaxis.set_major_formatter(_virgula(1))
    ax.set_title("DS VI: diferença entre armadilhas perto e longe das EDLs instaladas em abril de 2024")
    ax.legend(loc="lower left", ncol=2)
    return fig


# ---------------------------------------------------------------- execução
def executar():
    faltando = [n for n in ("leituras_ovt", "armadilhas_geo", "pontos_edl")
                if not (config.INTERMEDIARIOS / f"{n}.parquet").exists()]
    if faltando or not pasta_gevacz().exists():
        log.warning("Extensão das EDLs pulada: precisa das planilhas da GEVACZ e de data/interim (%s). "
                    "Os resultados agregados versionados em data/processed continuam valendo.",
                    ", ".join(faltando) or "pasta da GEVACZ ausente")
        return
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    config.PROCESSADOS.mkdir(parents=True, exist_ok=True)
    df = painel_armadilhas()
    inst = instalacoes_datadas()

    faixas, corr = corte_transversal(df)
    faixas.to_csv(config.PROCESSADOS / "edl_faixas.csv", index=False)
    corr.to_csv(config.PROCESSADOS / "edl_correlacao.csv", index=False)
    fig = figura_faixas(faixas)
    estilo.salvar(fig, "fig16_edl_faixas")
    mlflow.set_experiment("edl-corte-transversal")
    geral = corr.iloc[0]
    _run("distancia-x-razao-bairro", {"analise": "corte_transversal"},
         {"faixas_m": FAIXAS_M[:-1], "min_leituras": MIN_LEITURAS, "exclui": "DS III"},
         {"rho_spearman": geral["rho"], "p_valor": geral["p_valor"], "armadilhas": geral["armadilhas"]},
         {"faixas.csv": faixas, "correlacao.csv": corr}, fig)
    plt.close(fig)

    res, deltas = previsao(df)
    res.to_csv(config.PROCESSADOS / "edl_previsao.csv", index=False)
    deltas.to_csv(config.PROCESSADOS / "edl_delta.csv", index=False)
    fig = figura_delta(deltas)
    estilo.salvar(fig, "fig17_edl_previsao")
    plt.close(fig)

    mlflow.set_experiment("edl-antes-depois")
    eventos, dids = [], []
    for raio in [RAIO_VIZINHANCA_M, RAIO_SENSIBILIDADE_M]:
        evento, did, resumo = antes_depois(df, inst, raio)
        eventos.append(evento); dids.append(did)
        slug = lambda n: "".join(c if c.isalnum() else "_" for c in sem_acento(n).lower()).strip("_")
        met = {**resumo, **{f"efeito_pct_{slug(n)}": v for n, v in zip(did["janela"], did["efeito_pct"])}}
        _run(f"ds6-abr2024-raio{raio}m", {"analise": "diferenca_em_diferencas"},
             {"raio_perto_m": raio, "raio_longe_m": RAIO_CONTROLE_M, "pontos": len(inst),
              "edls": int(inst["qt_edl"].sum()), "instalacao": inst["data_instalacao"].min().date()},
             met, {"evento.csv": evento, "did.csv": did})
        log.info("Raio %d m: %d perto, %d longe; DiD %s", raio, resumo["armadilhas_perto"],
                 resumo["armadilhas_longe"], did[["janela", "efeito_pct"]].round(1).to_dict("records"))
    evento = pd.concat(eventos, ignore_index=True)
    evento.to_csv(config.PROCESSADOS / "edl_evento.csv", index=False)
    pd.concat(dids, ignore_index=True).to_csv(config.PROCESSADOS / "edl_did.csv", index=False)
    fig = figura_evento(evento, inst["data_instalacao"].min())
    estilo.salvar(fig, "fig18_edl_evento")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    figuras() if sys.argv[1:] == ["figuras"] else executar()

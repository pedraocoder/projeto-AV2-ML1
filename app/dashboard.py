"""Dashboard do OvoCast Recife.

Lê os resultados versionados em data/processed (funciona mesmo sem o MLflow no ar) e, quando o
servidor do MLflow responde, lista os experimentos e as execuções registradas.

    streamlit run app/dashboard.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

AZUL, LARANJA, VERDE, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
CINZA, GRADE, TEXTO_2 = "#52514e", "#e1e0d9", "#52514e"
NOMES = {"knn": "KNN", "arvore": "Árvore de Decisão", "random_forest": "Random Forest", "adaboost": "AdaBoost",
         "xgboost": "XGBoost", "sarimax": "SARIMAX", "referencia_persistencia": "Persistência (IDO anterior)",
         "referencia_media_treino": "Média de 2024", "referencia_sazonal": "Mesmo ciclo do ano anterior"}
CONJ = {"clima": "Só clima", "clima_ido": "Clima + IDO anterior", "clima_ido_var": "Clima + IDO anterior (prevê variação)",
        "ido_lag1": "—", "-": "—"}
NIVEIS = {"cidade": "Série da cidade", "painel": "Painel dos 8 distritos"}

st.set_page_config(page_title="OvoCast Recife", page_icon="🦟", layout="wide")


def fmt(x, casas=1):
    return "—" if pd.isna(x) else f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def layout(fig: go.Figure, titulo: str = "", altura: int = 380) -> go.Figure:
    fig.update_layout(title=dict(text=titulo, x=0, font=dict(size=15)), height=altura, plot_bgcolor="#fcfcfb",
                      paper_bgcolor="#fcfcfb", margin=dict(l=10, r=10, t=50 if titulo else 20, b=10),
                      hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right"),
                      font=dict(color="#0b0b0b"))
    fig.update_xaxes(showgrid=False, linecolor="#c3c2b7")
    fig.update_yaxes(gridcolor=GRADE, zeroline=False)
    return fig


@st.cache_data
def carregar():
    P = config.PROCESSADOS
    ler = lambda n, **kw: pd.read_csv(P / n, **kw) if (P / n).exists() else None
    return {
        "cidade": ler("base_cidade.csv", parse_dates=["data"]),
        "ds": ler("base_ds.csv", parse_dates=["data"]),
        "res": ler("resultados_holdout.csv"),
        "prev": ler("previsoes_holdout.csv", parse_dates=["data"]),
        "lodo": ler("resultados_lodo.csv"),
        "p26": ler("previsao_2026.csv", parse_dates=["data"]),
        "campeao": ler("campeao.csv"),
        "dm": ler("diebold_mariano.csv"),
        "corr": ler("correlacao_defasada.csv"),
        "qualidade": ler("ovt_qualidade.csv"),
        "edl_faixas": ler("edl_faixas.csv"),
        "edl_corr": ler("edl_correlacao.csv"),
        "edl_prev": ler("edl_previsao.csv"),
        "edl_delta": ler("edl_delta.csv"),
        "edl_evento": ler("edl_evento.csv", parse_dates=["data"]),
        "edl_did": ler("edl_did.csv"),
    }


D = carregar()
camp = D["campeao"].iloc[0] if D["campeao"] is not None else None

st.sidebar.title("OvoCast Recife")
st.sidebar.caption("Previsão do IDO de *Aedes aegypti* a partir das ovitrampas da GEVACZ e do clima")
pagina = st.sidebar.radio("Página", ["Visão geral", "Comparação de modelos", "Previsões", "Clima e defasagens",
                                     "Distritos", "EDLs", "MLflow"])
st.sidebar.divider()
st.sidebar.caption("Dados: GEVACZ/Prefeitura do Recife (ovitrampas 2024–2026), APAC (chuva) e Open-Meteo "
                   "(temperatura e umidade). Método: Steindorf et al. (2025), Parasites & Vectors 18:109.")


# ------------------------------------------------------------------ visão geral
# ------------------------------------------------------------------ MLflow (servidor ou registro versionado)
def _servidor_mlflow(uri: str) -> bool:
    """Responde em até 2 s? Fora do Docker (ex.: Streamlit Community Cloud) não há servidor."""
    if not uri.startswith("http"):
        return False
    import urllib.request
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


@st.cache_data
def _registro_versionado(caminho: str):
    """Lê o mlruns/mlflow.db versionado no repositório, sem precisar do MLflow instalado."""
    import sqlite3
    with sqlite3.connect(f"file:{caminho}?mode=ro", uri=True) as con:
        exps = pd.read_sql("select experiment_id, name from experiments "
                           "where lifecycle_stage = 'active' and name <> 'Default' order by experiment_id", con)
        runs = pd.read_sql("select run_uuid as run_id, name as runName, experiment_id from runs "
                           "where lifecycle_stage = 'active'", con)
        tags = pd.read_sql("select run_uuid as run_id, key, value from tags "
                           "where key in ('modelo','conjunto','nivel','formulacao','analise')", con)
        mets = pd.read_sql("select run_uuid as run_id, key, value from latest_metrics", con)
        versoes = pd.read_sql("select v.version as \"versão\", coalesce(group_concat(a.alias, ', '), '') as aliases, "
                              "v.description as \"descrição\", v.run_id as run from model_versions v "
                              "left join registered_model_aliases a on a.name = v.name and a.version = v.version "
                              "where v.name = 'ovocast-ido' group by v.version order by v.version", con)
    mets = mets[mets["key"].str.startswith(("mae", "r2", "rho", "efeito_pct"))]
    largo = runs
    for tabela in (tags, mets):
        if len(tabela):
            largo = largo.merge(tabela.pivot_table(index="run_id", columns="key", values="value", aggfunc="first"),
                                left_on="run_id", right_index=True, how="left")
    return exps, largo, versoes



if pagina == "Visão geral":
    st.header("Infestação por *Aedes aegypti* no Recife")
    c = D["cidade"]
    ult = c.sort_values("t").iloc[-1]
    ant = c.sort_values("t").iloc[-2]
    res = D["res"]
    pers = res[(res.nivel == "cidade") & (res.modelo == "referencia_persistencia")].iloc[0]
    col = st.columns(4)
    col[0].metric(f"IDO no último ciclo ({ult.data:%d/%m/%Y})", fmt(ult.ido), f"{fmt(ult.ido - ant.ido)} vs ciclo anterior",
                  delta_color="inverse")
    col[1].metric("IPO no último ciclo", f"{fmt(100 * ult.ipo)}%", help="Proporção de palhetas com pelo menos um ovo")
    if camp is not None:
        col[2].metric("Melhor modelo (teste 2025)", f"{NOMES.get(camp.modelo, camp.modelo)}",
                      f"{CONJ.get(camp.conjunto, camp.conjunto)} · {NIVEIS.get(camp.nivel, camp.nivel)}", delta_color="off")
        mae_c = camp.mae_teste_cidade if pd.notna(camp.get("mae_teste_cidade")) else camp.mae_teste
        col[3].metric("MAE do melhor modelo em 2025", f"{fmt(mae_c)} ovos/palheta",
                      f"{fmt(mae_c - pers.mae_teste)} vs persistência", delta_color="inverse")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=c.data, y=c.ido, name="IDO observado", mode="lines+markers",
                             line=dict(color=CINZA, width=1.8), marker=dict(size=5)))
    p26 = D["p26"]
    if p26 is not None and camp is not None:
        m = p26[p26.modelo == camp.modelo]
        if (m.nivel == "painel").any():
            m = (m.assign(r=m.recursivo * m.n_lidas, u=m.um_passo * m.n_lidas)
                 .groupby(["t", "data", "clima_fonte"], as_index=False)
                 .agg(r=("r", "sum"), u=("u", lambda s: s.sum(min_count=1)), n=("n_lidas", "sum")))
            m = m.assign(recursivo=m.r / m.n, um_passo=m.u / m.n)
        fig.add_trace(go.Scatter(x=m.data, y=m.recursivo, name="Previsão 2026 (ano inteiro, sem ver 2026)",
                                 line=dict(color=LARANJA, width=2, dash="dash")))
        fig.add_trace(go.Scatter(x=m.data, y=m.um_passo, name="Previsão 2026 (quinzena seguinte)",
                                 line=dict(color=AZUL, width=2)))
        clim = m[m.clima_fonte == "climatologia"]
        if len(clim):
            fig.add_vrect(x0=clim.data.min(), x1=clim.data.max(), fillcolor=GRADE, opacity=0.5, line_width=0,
                          annotation_text="clima = média 2024–25", annotation_position="top left")
    st.plotly_chart(layout(fig, "IDO por ciclo de 15 dias e previsão de 2026", 430), width="stretch")
    st.caption("IDO = média de ovos por palheta lida. A previsão de 2026 usa o modelo campeão retreinado com 2024 e "
               "2025. 'Quinzena seguinte' recebe o IDO observado do ciclo anterior; 'ano inteiro' usa a própria "
               "previsão como ciclo anterior, sem ver nenhuma palheta de 2026.")

# ------------------------------------------------------------------ modelos
elif pagina == "Comparação de modelos":
    st.header("Comparação de modelos — treino em 2024, teste em 2025")
    res = D["res"].copy()
    nivel = st.radio("Nível", list(NIVEIS), format_func=NIVEIS.get, horizontal=True)
    r = res[res.nivel == nivel].copy()
    r["mae_cmp"] = r["mae_teste_cidade"].fillna(r["mae_teste"]) if "mae_teste_cidade" in r else r["mae_teste"]
    pers = r[r.modelo == "referencia_persistencia"]["mae_cmp"].iloc[0]
    ml = r[~r.modelo.str.startswith("referencia")]

    fig = go.Figure()
    for conj, cor in zip(["clima", "clima_ido", "clima_ido_var"], [AZUL, LARANJA, VERDE]):
        s = ml[ml.conjunto == conj]
        fig.add_trace(go.Bar(x=[NOMES[m] for m in s.modelo], y=s.mae_cmp, name=CONJ[conj], marker_color=cor,
                             hovertemplate="%{x}<br>MAE %{y:.1f}<extra>" + CONJ[conj] + "</extra>"))
    fig.add_hline(y=pers, line_dash="dot", line_color=CINZA,
                  annotation_text=f"persistência: {fmt(pers)}", annotation_position="top right")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    st.plotly_chart(layout(fig, "MAE no teste (ovos por palheta, nível da cidade) — quanto menor, melhor", 420),
                    width="stretch")
    st.caption("A linha pontilhada é a referência mais simples: repetir o IDO do ciclo anterior. Um modelo só "
               "agrega valor se ficar abaixo dela." + (" No painel, as previsões por distrito são agregadas para a "
                                                        "cidade (média ponderada pelas palhetas lidas)." if nivel == "painel" else ""))

    tab = r[["modelo", "conjunto", "mae_treino", "mae_cv", "mae_teste", "rmse_teste", "r2_teste", "vies_teste"]
            + (["mae_teste_cidade"] if nivel == "painel" else [])].copy()
    tab["modelo"] = tab.modelo.map(NOMES)
    tab["conjunto"] = tab.conjunto.map(CONJ)
    tab = tab.rename(columns={"modelo": "Modelo", "conjunto": "Variáveis", "mae_treino": "MAE treino",
                              "mae_cv": "MAE validação cruzada", "mae_teste": "MAE teste", "rmse_teste": "RMSE teste",
                              "r2_teste": "R² teste", "vies_teste": "Viés teste", "mae_teste_cidade": "MAE teste (cidade)"})
    st.dataframe(tab.sort_values("MAE teste").style.format(precision=2), width="stretch", hide_index=True)
    st.caption("Viés negativo = o modelo previu abaixo do observado. 2025 teve IDO médio de 224 contra 195 em 2024.")

    if nivel == "cidade" and D["dm"] is not None:
        st.subheader("A diferença para a persistência é real ou acaso?")
        dm = D["dm"][D["dm"]["perda"] == "abs"].copy()
        dm["Teste"] = dm["teste"].map({"holdout 2025": "2025 (24 ciclos)", "2026 um passo": "2026 (12 ciclos)"})
        dm["Modelo"] = dm["modelo"].map(NOMES)
        dm["Variáveis"] = dm["conjunto"].map(CONJ)
        dm = dm.rename(columns={"mae_modelo": "MAE modelo", "mae_persistencia": "MAE persistência",
                                "estatistica": "Estatística DM", "p_valor": "p-valor"})
        st.dataframe(dm[["Teste", "Modelo", "Variáveis", "MAE modelo", "MAE persistência", "Estatística DM", "p-valor"]]
                     .style.format(precision=2), width="stretch", hide_index=True)
        st.caption("Teste de Diebold-Mariano com a correção de Harvey, Leybourne e Newbold, perda = erro absoluto. "
                   "Estatística negativa = o modelo errou menos que a persistência. Nenhum p-valor fica abaixo de "
                   "0,05: com 24 ou 12 ciclos de teste, os modelos ainda não se distinguem da persistência com segurança.")

    if nivel == "painel" and D["lodo"] is not None:
        st.subheader("Leave-one-DS-out: o modelo funciona num distrito que nunca viu?")
        lo = D["lodo"].copy()
        cols_ds = [c for c in lo.columns if c.startswith("mae_ds_")]
        z = lo[cols_ds].values
        rot = [f"{NOMES[m]} · {CONJ[c]}" for m, c in zip(lo.modelo, lo.conjunto)]
        fig = go.Figure(go.Heatmap(z=z, x=[c.replace("mae_ds_", "DS ") for c in cols_ds], y=rot,
                                   colorscale=[[0, "#cde2fb"], [0.5, "#3987e5"], [1, "#0d366b"]],
                                   text=np.round(z, 0), texttemplate="%{text}", colorbar=dict(title="MAE"),
                                   hovertemplate="%{y}<br>%{x}: MAE %{z:.1f}<extra></extra>"))
        st.plotly_chart(layout(fig, "MAE por distrito deixado de fora (treino: 7 distritos em 2024; teste: o 8º em 2025)",
                               460), width="stretch")

# ------------------------------------------------------------------ previsões
elif pagina == "Previsões":
    st.header("Observado × previsto")
    prev, res = D["prev"], D["res"]
    c1, c2, c3 = st.columns(3)
    nivel = c1.selectbox("Nível", list(NIVEIS), format_func=NIVEIS.get)
    opcoes = res[res.nivel == nivel]
    modelo = c2.selectbox("Modelo", opcoes.modelo.unique(), format_func=NOMES.get)
    conjunto = c3.selectbox("Variáveis", opcoes[opcoes.modelo == modelo].conjunto.unique(), format_func=CONJ.get)
    p = prev[(prev.nivel == nivel) & (prev.modelo == modelo) & (prev.conjunto == conjunto)]
    if nivel == "painel":
        ds = st.selectbox("Distrito sanitário", ["Cidade (agregado)"] + [f"DS {d}" for d in sorted(p.ds.unique())])
        if ds.startswith("DS"):
            p = p[p.ds == ds.replace("DS ", "")]
        else:
            p = (p.assign(o=p.observado * p.n_lidas, pr=p.previsto * p.n_lidas)
                 .groupby(["t", "data", "conjunto_dados"], as_index=False).agg(o=("o", "sum"), pr=("pr", "sum"), n=("n_lidas", "sum")))
            p = p.assign(observado=p.o / p.n, previsto=p.pr / p.n)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p.data, y=p.observado, name="observado", mode="lines+markers",
                             line=dict(color=CINZA, width=1.6), marker=dict(size=5)))
    for nome, cor, traco in [("treino", AZUL, "solid"), ("teste", LARANJA, "dash")]:
        s = p[p.conjunto_dados == nome]
        fig.add_trace(go.Scatter(x=s.data, y=s.previsto, name=f"previsto ({nome})", line=dict(color=cor, width=2, dash=traco)))
    st.plotly_chart(layout(fig, f"{NOMES[modelo]} · {CONJ[conjunto]}", 420), width="stretch")
    te = p[p.conjunto_dados == "teste"]
    erro = te.previsto - te.observado
    c = st.columns(3)
    c[0].metric("MAE no teste", fmt(np.mean(np.abs(erro))))
    c[1].metric("Viés no teste", fmt(np.mean(erro)), help="Negativo = previu abaixo do observado")
    c[2].metric("Maior erro absoluto", fmt(np.max(np.abs(erro))))

    if D["p26"] is not None:
        st.subheader("Previsão de 2026 (modelos retreinados com 2024–2025)")
        p26 = D["p26"]
        mod26 = st.selectbox("Modelo para 2026", p26.modelo.unique(), format_func=NOMES.get,
                             index=list(p26.modelo.unique()).index(camp.modelo) if camp is not None else 0)
        m = p26[p26.modelo == mod26]
        if (m.nivel == "painel").any():
            m = (m.assign(r=m.recursivo * m.n_lidas, u=m.um_passo * m.n_lidas, o=m.observado * m.n_lidas)
                 .groupby(["t", "data"], as_index=False)
                 .agg(r=("r", "sum"), u=("u", lambda s: s.sum(min_count=1)), o=("o", lambda s: s.sum(min_count=1)),
                      n=("n_lidas", "sum")))
            m = m.assign(recursivo=m.r / m.n, um_passo=m.u / m.n, observado=m.o / m.n)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=m.data, y=m.observado, name="observado", mode="lines+markers", line=dict(color=CINZA)))
        fig.add_trace(go.Scatter(x=m.data, y=m.um_passo, name="quinzena seguinte", line=dict(color=AZUL)))
        fig.add_trace(go.Scatter(x=m.data, y=m.recursivo, name="ano inteiro", line=dict(color=LARANJA, dash="dash")))
        st.plotly_chart(layout(fig, "", 360), width="stretch")

# ------------------------------------------------------------------ clima
elif pagina == "Clima e defasagens":
    st.header("Clima e defasagens")
    corr = D["corr"]
    per = st.radio("Período", ["treino_2024", "2024_2026"], horizontal=True,
                   format_func={"treino_2024": "Só 2024 (usado para escolher)", "2024_2026": "2024 a 2026"}.get)
    s = corr[corr.periodo == per]
    fig = go.Figure()
    for v, rot, cor in [("chuva_mm", "Chuva", VERDE), ("ur_media", "Umidade", LARANJA), ("temp_media", "Temperatura média", AZUL)]:
        x = s[s.variavel == v]
        fig.add_trace(go.Scatter(x=x.lag, y=x.rho, name=rot, mode="lines+markers", line=dict(color=cor),
                                 customdata=x.p_valor, hovertemplate=rot + ": ρ %{y:.2f} (p %{customdata:.3f})<extra></extra>"))
    fig.add_hline(y=0, line_color="#c3c2b7")
    fig.update_xaxes(title="defasagem (ciclos de 15 dias)", tickmode="linear")
    fig.update_yaxes(title="ρ de Spearman com o IDO")
    st.plotly_chart(layout(fig, "Correlação entre o IDO e o clima de k ciclos antes", 400), width="stretch")
    st.caption("A chuva tem efeito positivo com 15 a 30 dias de atraso; a temperatura só aparece depois de 60 a 75 dias. "
               "No País Basco (artigo), a temperatura era o principal preditor e a chuva tinha efeito negativo.")
    c = D["cidade"]
    var = st.selectbox("Variável", ["chuva_mm_lag0", "temp_media_lag0", "ur_media_lag0"],
                       format_func={"chuva_mm_lag0": "Chuva em 15 dias (mm)", "temp_media_lag0": "Temperatura média (°C)",
                                    "ur_media_lag0": "Umidade relativa (%)"}.get)
    fig = go.Figure(go.Bar(x=c.data, y=c[var], marker_color=AZUL)) if var.startswith("chuva") else \
        go.Figure(go.Scatter(x=c.data, y=c[var], line=dict(color=AZUL)))
    st.plotly_chart(layout(fig, "", 300), width="stretch")

# ------------------------------------------------------------------ distritos
elif pagina == "Distritos":
    st.header("IDO por distrito sanitário")
    ds = D["ds"]
    mapa = ds.pivot_table(index="ds", columns="data", values="ido").reindex(["I", "II", "III", "IV", "V", "VI", "VII", "VIII"])
    fig = go.Figure(go.Heatmap(z=mapa.values, x=mapa.columns, y=[f"DS {d}" for d in mapa.index],
                               colorscale=[[0, "#cde2fb"], [0.5, "#3987e5"], [1, "#0d366b"]], colorbar=dict(title="IDO"),
                               hovertemplate="%{y} · %{x|%d/%m/%Y}<br>IDO %{z:.0f}<extra></extra>"))
    st.plotly_chart(layout(fig, "Os distritos sobem e descem juntos; o DS II é o mais infestado", 380), width="stretch")
    escolha = st.multiselect("Comparar distritos", [f"DS {d}" for d in mapa.index], default=["DS II", "DS I"])
    fig = go.Figure()
    for d, cor in zip(escolha, [AZUL, LARANJA, VERDE, AMARELO, "#e87ba4", "#008300", "#6250d6", "#e34948"]):
        s = ds[ds.ds == d.replace("DS ", "")]
        fig.add_trace(go.Scatter(x=s.data, y=s.ido, name=d, line=dict(color=cor)))
    st.plotly_chart(layout(fig, "", 340), width="stretch")
    st.dataframe(ds.groupby("ds").agg(IDO_medio=("ido", "mean"), IDO_mediano=("ido", "median"), IPO_medio=("ipo", "mean"),
                                      palhetas_por_ciclo=("n_lidas", "mean")).round(2), width="stretch")

# ------------------------------------------------------------------ EDLs
elif pagina == "EDLs":
    st.header("Estações disseminadoras de larvicida (EDL)")
    st.markdown(
        "A EDL é um pote com piriproxifeno instalado num ponto estratégico: a fêmea que pousa nele leva o larvicida "
        "para os criadouros vizinhos. As três análises abaixo são no nível da armadilha. **Cuidados:** 164 dos 351 "
        "pontos com EDL não têm coordenada, as EDLs vão para os locais de maior risco e só uma instalação (DS VI, "
        "abril de 2024) tem data e coordenada. A ovitrampa mede **postura de ovos**, não emergência de adultos.")
    if D["edl_faixas"] is None:
        st.info("Rode `python -m src.edl` para gerar os resultados desta página.")
    else:
        st.subheader("1. Armadilhas perto de EDL têm menos ovos que as vizinhas do bairro?")
        f = D["edl_faixas"]
        fig = go.Figure(go.Scatter(
            x=f["faixa"], y=f["razao_media"], mode="markers", marker=dict(color=AZUL, size=12),
            error_y=dict(type="data", symmetric=False, array=f["ic_sup"] - f["razao_media"],
                         arrayminus=f["razao_media"] - f["ic_inf"], color=AZUL, thickness=2, width=0),
            customdata=f[["armadilhas", "ic_inf", "ic_sup"]],
            hovertemplate="%{x}<br>razão %{y:.2f} (IC %{customdata[1]:.2f}–%{customdata[2]:.2f})"
                          "<br>%{customdata[0]} armadilhas<extra></extra>"))
        fig.add_hline(y=1, line_color="#c3c2b7")
        fig.update_yaxes(title="Ovos ÷ média do bairro no ciclo")
        st.plotly_chart(layout(fig, "Em todas as faixas de distância a contagem fica perto da média do bairro", 360),
                        width="stretch")
        st.dataframe(D["edl_corr"].rename(columns={"recorte": "Recorte", "armadilhas": "Armadilhas",
                                                   "rho": "ρ de Spearman (distância × razão)", "p_valor": "p-valor"})
                     .round(3), width="stretch", hide_index=True)

        st.subheader("2. A distância à EDL melhora a previsão?")
        d = D["edl_delta"].assign(rotulo=lambda x: x["modelo"].map(NOMES) + " · " + x["formulacao"].map(
            {"nivel": "nível", "variacao": "variação"}))
        fig = go.Figure(go.Scatter(
            x=d["delta_mae"], y=d["rotulo"], mode="markers", marker=dict(color=AZUL, size=11),
            error_x=dict(type="data", symmetric=False, array=d["ic_sup"] - d["delta_mae"],
                         arrayminus=d["delta_mae"] - d["ic_inf"], color=AZUL, thickness=2, width=0),
            hovertemplate="%{y}<br>ΔMAE %{x:.2f} ovos<extra></extra>"))
        fig.add_vline(x=0, line_color="#c3c2b7")
        fig.update_xaxes(title="ΔMAE no teste de 2025 (com EDL − sem EDL), ovos por palheta", showgrid=True,
                         gridcolor=GRADE)
        st.plotly_chart(layout(fig, "Diferença de menos de 1% no erro: a distância não ajuda", 340), width="stretch")
        p = D["edl_prev"]
        ref = {"persistencia_armadilha": "Persistência da armadilha", "persistencia_bairro": "Persistência do bairro"}
        tab = p.assign(Modelo=p["modelo"].map(lambda m: NOMES.get(m, ref.get(m, m))),
                       Formulação=p["formulacao"].map({"nivel": "nível", "variacao": "variação"}).fillna("—"),
                       Variáveis=p["conjunto"].map({"sem_edl": "sem EDL", "com_edl": "com EDL"}).fillna("—"))
        st.dataframe(tab[["Modelo", "Formulação", "Variáveis", "mae_teste", "r2_teste", "mae_teste_cidade"]]
                     .rename(columns={"mae_teste": "MAE por armadilha", "r2_teste": "R² por armadilha",
                                      "mae_teste_cidade": "MAE somado para a cidade"}).round(2),
                     width="stretch", hide_index=True)
        st.caption("Somadas para a cidade, as previsões por armadilha do Random Forest erram cerca de 28 ovos por "
                   "palheta, contra 32,5 da persistência no mesmo recorte.")

        st.subheader("3. Antes e depois da instalação (DS VI, abril de 2024)")
        raio = st.radio("Raio do grupo \"perto\"", [500, 300], format_func=lambda r: f"{r} m", horizontal=True)
        e = D["edl_evento"][D["edl_evento"]["raio_m"] == raio]
        fig = go.Figure([
            go.Scatter(x=pd.concat([e["data"], e["data"][::-1]]), y=pd.concat([e["ic_sup"], e["ic_inf"][::-1]]),
                       fill="toself", fillcolor="rgba(42,120,214,0.15)", line=dict(width=0), name="IC 95%",
                       hoverinfo="skip"),
            go.Scatter(x=e["data"], y=e["diferenca"], name=f"perto (até {raio} m) − longe (> 1 km)",
                       line=dict(color=AZUL), mode="lines+markers", marker=dict(size=4),
                       hovertemplate="%{x|%d/%m/%Y}<br>diferença %{y:.2f}<extra></extra>")])
        fig.add_hline(y=0, line_color="#c3c2b7")
        fig.add_vline(x=pd.Timestamp("2024-04-09").timestamp() * 1000, line_color=LARANJA, line_dash="dash",
                      annotation_text="instalação", annotation_position="top right")
        fig.update_yaxes(title="Diferença em log(1 + ovos), centrada no pré")
        st.plotly_chart(layout(fig, "Depois da instalação, as armadilhas perto passaram a ter mais ovos", 380),
                        width="stretch")
        did = D["edl_did"][D["edl_did"]["raio_m"] == raio]
        st.dataframe(did.assign(**{"Variação (%)": did["efeito_pct"].map(lambda v: fmt(v, 0)),
                                   "IC 95%": [f"{fmt(a, 0)} a {fmt(b, 0)}" for a, b in
                                              zip(did["efeito_pct_inf"], did["efeito_pct_sup"])]})
                     [["janela", "ciclos", "Variação (%)", "IC 95%"]].rename(columns={"janela": "Janela",
                                                                                     "ciclos": "Ciclos"}),
                     width="stretch", hide_index=True)
        st.caption("Placebo: a mesma comparação (ciclos 8–13 contra 1–6) em 2025 e 2026, sem instalação nova. "
                   "Deveria dar perto de zero e deu negativo: o salto de 2024 vai contra o padrão dos outros anos, "
                   "mas a diferença entre os grupos também oscila 25–30% sem instalação nova. Por isso o aumento "
                   "é um indício, não um efeito medido.")

# ------------------------------------------------------------------ mlflow
elif pagina == "MLflow":
    st.header("Experimentos no MLflow")
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    db = config.RAIZ / "mlruns" / "mlflow.db"
    if _servidor_mlflow(uri):
        url_ui = os.environ.get("MLFLOW_UI_URL", "http://localhost:5000")
        st.markdown(f"Interface completa do MLflow: [{url_ui}]({url_ui})")
        try:
            import mlflow
            mlflow.set_tracking_uri(uri)
            cli = mlflow.MlflowClient()
            exps = [e for e in cli.search_experiments() if e.name != "Default"]
            exp = st.selectbox("Experimento", exps, format_func=lambda e: e.name)
            runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            cols = [c for c in runs.columns if c.startswith(("tags.modelo", "tags.conjunto", "tags.nivel", "tags.formulacao",
                                                              "tags.analise", "metrics.mae", "metrics.r2", "metrics.rho",
                                                              "metrics.efeito_pct"))]
            st.dataframe(runs[["run_id", "tags.mlflow.runName"] + cols].rename(columns=lambda c: c.split(".", 1)[-1]),
                         width="stretch", hide_index=True)
            versoes = cli.search_model_versions("name='ovocast-ido'")
            if versoes:
                st.subheader("Modelo registrado: ovocast-ido")
                st.dataframe(pd.DataFrame([{"versão": v.version, "aliases": ", ".join(v.aliases), "descrição": v.description,
                                            "run": v.run_id} for v in versoes]), width="stretch", hide_index=True)
        except Exception as erro:  # o dashboard continua útil sem o servidor
            st.info(f"Servidor do MLflow indisponível ({type(erro).__name__}). Rode `docker compose up` para ativá-lo.")
    elif db.exists():
        st.caption("Servidor do MLflow fora do ar, então esta página lê o registro versionado no repositório "
                   "(mlruns/mlflow.db). Para a interface completa do MLflow, rode `docker compose up` e abra "
                   "http://localhost:5000.")
        exps, largo, versoes = _registro_versionado(str(db))
        nome = st.selectbox("Experimento", exps["name"].tolist())
        eid = exps.loc[exps["name"] == nome, "experiment_id"].iloc[0]
        tabela = largo[largo["experiment_id"] == eid].drop(columns="experiment_id").dropna(axis=1, how="all")
        st.dataframe(tabela, width="stretch", hide_index=True)
        if len(versoes):
            st.subheader("Modelo registrado: ovocast-ido")
            st.dataframe(versoes, width="stretch", hide_index=True)
    else:
        st.info("Servidor do MLflow indisponível. Rode `docker compose up` para ativá-lo.")

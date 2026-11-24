"""Ingestão e preparação das leituras de ovitrampa da GEVACZ.

Etapas:
1. ler as planilhas (2024 e 2025 em formato largo, uma aba por bairro; 2026 em formato longo);
2. corrigir datas de coleta com ano digitado errado, usando a data esperada do ciclo como âncora;
3. classificar cada leitura (lida, recuperada ou sem leitura);
4. salvar as leituras por armadilha (fora do Git) e as séries agregadas por ciclo.
"""
from __future__ import annotations

import logging
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)

PADRAO_ID = re.compile(r"^[A-Z]{2,4}\d{3,5}$")


def pasta_gevacz() -> Path:
    """Pasta com o acervo da GEVACZ (OVITRAMPAS 2024/2025/2026 etc.)."""
    return Path(os.environ.get("GEVACZ_DIR", config.BRUTOS / "gevacz"))


def sem_acento(txt) -> str:
    txt = unicodedata.normalize("NFKD", str(txt))
    return "".join(c for c in txt if not unicodedata.combining(c)).upper().strip()


def normalizar_id(valor):
    if pd.isna(valor):
        return np.nan
    return re.sub(r"\s+", "", str(valor)).upper()


# ---------------------------------------------------------------- leitura
def _ler_aba_larga(df: pd.DataFrame, ano: int, ds: str, aba: str) -> list[dict]:
    """Converte uma aba de bairro (um bloco DATA / NÚMERO OVOS / OBS por ciclo) em linhas."""
    txt = df.map(lambda v: sem_acento(v) if pd.notna(v) else "")
    eh_id = lambda c: re.fullmatch(r"ID\.? ?OVT", c) is not None
    linhas_cab = [i for i in range(min(len(df), 30)) if any(eh_id(c) for c in txt.iloc[i])]
    if not linhas_cab:
        return []
    cab = linhas_cab[0]
    col_id = next(j for j, c in enumerate(txt.iloc[cab]) if eh_id(c))
    col_bairro = next((j for j, c in enumerate(txt.iloc[cab]) if c == "BAIRRO"), None)
    blocos = [(int(m.group(1)), j) for j, c in enumerate(txt.iloc[cab - 1])
              if (m := re.fullmatch(r"CICLO\s*(\d+)", c))]

    linhas, bairro = [], aba.strip()
    for _, reg in df.iloc[cab + 1:].iterrows():
        if col_bairro is not None and pd.notna(reg.iloc[col_bairro]):
            bairro = str(reg.iloc[col_bairro]).strip()
        id_ovt = normalizar_id(reg.iloc[col_id])
        if pd.isna(id_ovt) or not PADRAO_ID.match(id_ovt):
            continue
        for ciclo, j in blocos:
            data, ovos, obs = (reg.iloc[j + k] if j + k < len(reg) else np.nan for k in range(3))
            if pd.isna(data) and pd.isna(ovos) and pd.isna(obs):
                continue
            linhas.append({"ano": ano, "ds": ds, "bairro": bairro, "id_ovt": id_ovt, "ciclo": ciclo,
                           "dt_bruta": data, "ovos_bruto": ovos, "obs": obs})
    return linhas


def ler_formato_largo(ano: int) -> pd.DataFrame:
    linhas = []
    arquivos = sorted((pasta_gevacz() / f"OVITRAMPAS {ano}").glob("Planilha OVT DS-*.xls"))
    if not arquivos:
        raise FileNotFoundError(f"Planilhas de {ano} não encontradas em {pasta_gevacz()}")
    for arq in arquivos:
        ds = arq.stem.split("DS-")[-1].strip()
        for aba, df in pd.read_excel(arq, sheet_name=None, header=None).items():
            linhas.extend(_ler_aba_larga(df, ano, ds, aba))
    log.info("%s: %d leituras em %d planilhas", ano, len(linhas), len(arquivos))
    return pd.DataFrame(linhas)


def ler_formato_longo_2026() -> pd.DataFrame:
    arq = next((pasta_gevacz() / "OVITRAMPAS 2026").glob("PLANILHA GERAL*.xlsx"))
    df = pd.read_excel(arq, sheet_name=0)
    col_obs = next(c for c in df.columns if str(c).startswith("OBS"))
    out = pd.DataFrame({
        "ano": 2026,
        "ds": df["DS"].astype(str).str.strip(),
        "bairro": df["BAIRRO"].astype(str).str.strip(),
        "id_ovt": df["ID_OVT"].map(normalizar_id),
        "ciclo": pd.to_numeric(df["CICLOS"], errors="coerce"),
        "dt_bruta": df["DT_COLETA"],
        "ovos_bruto": df["N_OVOS"],
        "obs": df[col_obs],
    })
    log.info("2026: %d leituras", len(out))
    return out


def ler_leituras() -> pd.DataFrame:
    partes = [ler_formato_largo(a) for a in config.ANOS_OVT if a != 2026] + [ler_formato_longo_2026()]
    df = pd.concat(partes, ignore_index=True)
    df["ciclo"] = df["ciclo"].astype("Int64")
    df["bairro"] = df["bairro"].map(sem_acento)
    df["ds"] = df["ds"].map(sem_acento).str.replace("DS", "").str.replace("-", "").str.strip()
    return df


# ---------------------------------------------------------------- limpeza
def _partes_data(valor):
    """Separa ano, mês e dia, mesmo quando o ano digitado é absurdo (0001, 5625...)."""
    if pd.isna(valor):
        return None
    if isinstance(valor, (int, float, np.integer, np.floating)):
        if 30000 < valor < 60000:  # número de série do Excel
            d = pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(valor))
            return d.year, d.month, d.day
        return None
    if hasattr(valor, "year"):
        return valor.year, valor.month, valor.day
    m = re.match(r"^\s*(\d{1,4})-(\d{1,2})-(\d{1,2})", str(valor))
    if m:
        return tuple(int(x) for x in m.groups())
    m = re.match(r"^\s*(\d{1,2})/(\d{1,2})/(\d{2,4})", str(valor))
    if m:
        d, mth, a = (int(x) for x in m.groups())
        return (a + 2000 if a < 100 else a), mth, d
    return None


def corrigir_datas(df: pd.DataFrame) -> pd.DataFrame:
    """Mantém dia e mês e escolhe o ano que deixa a data mais perto da data esperada do ciclo.

    A data esperada supõe 24 ciclos de ~15 dias a partir de janeiro do ano da planilha.
    Datas a mais de TOLERANCIA_DATA_DIAS da âncora são descartadas.
    """
    ancora = (pd.to_datetime(df["ano"].astype(str) + "-01-01")
              + pd.to_timedelta((df["ciclo"].astype(float) - 0.5) * 365 / 24 + 14, unit="D"))
    datas, status = [], []
    for bruto, anc in zip(df["dt_bruta"], ancora):
        partes = _partes_data(bruto)
        if partes is None or pd.isna(anc):
            datas.append(pd.NaT); status.append("sem_data"); continue
        ano_dig, mes, dia = partes
        cands = []
        for a in (anc.year - 1, anc.year, anc.year + 1):
            try:
                cands.append(pd.Timestamp(year=a, month=mes, day=dia))
            except ValueError:
                pass
        melhor = min(cands, key=lambda c: abs((c - anc).days)) if cands else None
        if melhor is None or abs((melhor - anc).days) > config.TOLERANCIA_DATA_DIAS:
            datas.append(pd.NaT); status.append("descartada")
        else:
            datas.append(melhor); status.append("ok" if melhor.year == ano_dig else "ano_corrigido")
    df = df.copy()
    df["dt_coleta"] = pd.to_datetime(datas)
    df["status_data"] = status
    return df


def classificar(df: pd.DataFrame) -> pd.DataFrame:
    """Leitura válida = contagem numérica, sem código de ausência e não recuperada."""
    df = df.copy()
    df["n_ovos"] = pd.to_numeric(df["ovos_bruto"], errors="coerce")
    obs = df["obs"].astype(str).str.strip().str.upper().replace({"NAN": "", "NONE": ""})
    df["obs"] = obs.replace("", np.nan)
    recuperada = obs.str.startswith("REC")
    sem_leitura = obs.isin(config.OBS_SEM_LEITURA) | df["n_ovos"].isna() | (df["n_ovos"] < 0)
    df["situacao"] = np.select([sem_leitura, recuperada], ["sem_leitura", "recuperada"], "lida")
    return df


# ---------------------------------------------------------------- agregação
def winsorizar(leituras: pd.DataFrame, quantil: float = config.QUANTIL_WINSOR) -> pd.Series:
    """Limita cada contagem ao quantil do seu ano (outliers extremos, possíveis erros de digitação)."""
    limite = leituras.groupby("ano")["n_ovos"].transform(lambda s: s.quantile(quantil))
    return np.minimum(leituras["n_ovos"], limite)


def _agregar(base: pd.DataFrame, chaves: list[str]) -> pd.DataFrame:
    g = base.groupby(chaves)
    out = g.agg(data=("dt_coleta", "median"), ido=("n_ovos_w", "mean"), ido_bruto=("n_ovos", "mean"),
                mediana_ovos=("n_ovos", "median"), ipo=("n_ovos", lambda s: (s > 0).mean()),
                n_lidas=("n_ovos", "size"), n_armadilhas=("id_ovt", "nunique")).reset_index()
    out["data"] = out["data"].dt.normalize()
    return out


def series_por_ciclo(leituras: pd.DataFrame) -> dict[str, pd.DataFrame]:
    leituras = leituras.copy()
    leituras["n_ovos_w"] = winsorizar(leituras)
    lidas = leituras[(leituras["situacao"] == "lida") & leituras["dt_coleta"].notna()]
    coorte = set.intersection(*[set(g["id_ovt"]) for _, g in leituras.groupby("ano")])

    cidade = _agregar(lidas, ["ano", "ciclo"])
    ido_coorte = (lidas[lidas["id_ovt"].isin(coorte)].groupby(["ano", "ciclo"])["n_ovos_w"]
                  .mean().rename("ido_coorte"))
    com_rec = leituras[leituras["situacao"].isin(["lida", "recuperada"]) & leituras["dt_coleta"].notna()]
    ido_com_rec = com_rec.groupby(["ano", "ciclo"])["n_ovos_w"].mean().rename("ido_com_rec")
    cidade = (cidade.join(ido_coorte, on=["ano", "ciclo"]).join(ido_com_rec, on=["ano", "ciclo"])
              .sort_values(["ano", "ciclo"]).reset_index(drop=True))
    cidade["t"] = np.arange(1, len(cidade) + 1)  # índice sequencial do ciclo

    ordem = cidade[["ano", "ciclo", "t"]]
    ds = _agregar(lidas, ["ano", "ciclo", "ds"]).merge(ordem, on=["ano", "ciclo"])
    bairro = _agregar(lidas, ["ano", "ciclo", "ds", "bairro"]).merge(ordem, on=["ano", "ciclo"])
    log.info("Coorte fixa: %d armadilhas presentes em todos os anos", len(coorte))
    return {"cidade": cidade, "ds": ds, "bairro": bairro}


def resumo_qualidade(leituras: pd.DataFrame) -> pd.DataFrame:
    """Tabela de qualidade por ano, usada no relatório."""
    return leituras.groupby("ano").agg(
        leituras=("id_ovt", "size"),
        armadilhas=("id_ovt", "nunique"),
        ciclos=("ciclo", "nunique"),
        lidas=("situacao", lambda s: (s == "lida").sum()),
        recuperadas=("situacao", lambda s: (s == "recuperada").sum()),
        sem_leitura=("situacao", lambda s: (s == "sem_leitura").sum()),
        ano_corrigido=("status_data", lambda s: (s == "ano_corrigido").sum()),
        data_descartada=("status_data", lambda s: (s == "descartada").sum()),
    ).reset_index()


def executar() -> dict[str, pd.DataFrame]:
    leituras = classificar(corrigir_datas(ler_leituras()))
    config.INTERMEDIARIOS.mkdir(parents=True, exist_ok=True)
    config.PROCESSADOS.mkdir(parents=True, exist_ok=True)
    leituras.drop(columns=["dt_bruta", "ovos_bruto"]).to_parquet(
        config.INTERMEDIARIOS / "leituras_ovt.parquet", index=False)

    series = series_por_ciclo(leituras)
    for nome, df in series.items():
        df.to_csv(config.PROCESSADOS / f"ovt_{nome}_ciclo.csv", index=False)
    qualidade = resumo_qualidade(leituras)
    qualidade.to_csv(config.PROCESSADOS / "ovt_qualidade.csv", index=False)
    log.info("Qualidade:\n%s", qualidade.to_string(index=False))
    return series


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    executar()

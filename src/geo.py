"""Coordenadas das ovitrampas e das Estações Disseminadoras de Larvicida (EDL).

As planilhas da GEVACZ gravam coordenadas em seis formatos diferentes, às vezes na mesma aba
(decimal, inteiro sem separador, grau-minuto-segundo, espaço como separador, espaço depois do
ponto e o par latitude/longitude numa célula só). A lógica de leitura segue a do pipeline
MIRAVEC (Projeto 2), portada de R para Python.

Os arquivos gerados ficam em data/interim (fora do Git): têm endereço e coordenada de imóveis.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from src import config
from src.ingestao_ovt import normalizar_id, pasta_gevacz, sem_acento

log = logging.getLogger(__name__)

GRAU_LAT, GRAU_LON = 8, 34
LIM_LAT, LIM_LON = (-8.30, -7.90), (-35.05, -34.80)
DS_ROMANO = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


def ler_coordenada(valor, grau_alvo: int) -> float:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return np.nan
    texto = str(valor).strip()
    if texto == "" or texto.lower() == "nan":
        return np.nan
    dms = re.search(r"(\d{1,3})\s*[º°o]\s*(\d{1,2})\s*'\s*([\d.]+)", texto)
    if dms:
        g, m, s = (float(x) for x in dms.groups())
        return g + m / 60 + s / 3600
    limpo = re.sub(r"\s+", "", texto).replace(",", ".")
    try:
        numero = float(limpo)
    except ValueError:
        return np.nan
    if abs(abs(numero) - grau_alvo) < 1:
        return numero
    digitos = str(abs(int(numero)))
    for corte in range(1, 4):  # reinsere o separador decimal na posição que bate com a magnitude
        if corte >= len(digitos):
            break
        cand = float(digitos[:corte] + "." + digitos[corte:])
        if abs(cand - grau_alvo) < 1:
            return cand
    return np.nan


def ler_par(bruto_lat, bruto_lon) -> tuple[float, float]:
    texto = str(bruto_lat).strip()
    if re.search(r"-?\d+\.\d+\s*,\s*-?\d+\.\d+", texto):
        a, b = re.split(r"\s*,\s*", texto, maxsplit=1)
        lat, lon = ler_coordenada(a, GRAU_LAT), ler_coordenada(b, GRAU_LON)
    else:
        lat, lon = ler_coordenada(bruto_lat, GRAU_LAT), ler_coordenada(bruto_lon, GRAU_LON)
    lat, lon = -abs(lat), -abs(lon)  # Recife inteiro está no quadrante sul-oeste
    dentro = LIM_LAT[0] <= lat <= LIM_LAT[1] and LIM_LON[0] <= lon <= LIM_LON[1]
    return (lat, lon) if dentro else (np.nan, np.nan)


def _linha_cabecalho(df: pd.DataFrame, palavras: list[str], minimo: int) -> int | None:
    for i in range(min(25, len(df))):
        linha = " ".join(sem_acento(v) for v in df.iloc[i].dropna())
        if sum(p in linha for p in palavras) >= minimo:
            return i
    return None


def ler_armadilhas() -> pd.DataFrame:
    arq = next(pasta_gevacz().glob("Georreferenciamento OVT*.xlsx"))
    partes = []
    for aba, bruto in pd.read_excel(arq, sheet_name=None, header=None).items():
        cab = _linha_cabecalho(bruto, ["BAIRRO", "ID OVT", "LATITUDE", "LONGITUDE"], 3)
        if cab is None:
            continue
        df = bruto.iloc[cab + 1:].copy()
        df.columns = [sem_acento(c) for c in bruto.iloc[cab]]
        pares = [ler_par(a, b) for a, b in zip(df["LATITUDE"], df["LONGITUDE"])]
        partes.append(pd.DataFrame({
            "ds": re.search(r"DS\s+([IVX]+)", sem_acento(aba)).group(1),
            "bairro": df["BAIRRO"].map(lambda v: sem_acento(v) if pd.notna(v) else np.nan).ffill(),
            "id_ovt": df["ID OVT"].map(normalizar_id),
            "lat": [p[0] for p in pares], "lon": [p[1] for p in pares],
        }))
    arm = pd.concat(partes).dropna(subset=["id_ovt"]).drop_duplicates("id_ovt")
    log.info("Armadilhas georreferenciadas: %d (%d com coordenada válida)", len(arm), arm["lat"].notna().sum())
    return arm


def ler_pontos_edl() -> pd.DataFrame:
    arq = next(pasta_gevacz().glob("TOTAL DE EDL POR DS*.xlsx"))
    partes = []
    for i, (aba, bruto) in enumerate(pd.read_excel(arq, sheet_name=None, header=None).items()):
        cab = _linha_cabecalho(bruto, ["TIPO PE", "LOGRADOURO", "BAIRRO", "COORDENADA"], 3)
        if cab is None:
            continue
        df = bruto.iloc[cab + 1:].copy()
        nomes = [sem_acento(c) for c in bruto.iloc[cab]]
        df.columns = range(df.shape[1])
        df = df[df[0].notna()]
        pos = next((j for j, n in enumerate(nomes) if "COORDENADA" in n), None)
        if pos is None or df.empty:
            continue
        col = lambda padrao: next((j for j, n in enumerate(nomes) if padrao in n), None)
        pares = [ler_par(a, b) for a, b in zip(df[pos], df[pos + 1] if pos + 1 < df.shape[1] else [np.nan] * len(df))]
        j_edl, j_bairro, j_tipo = col("EDL REAL"), col("BAIRRO"), col("TIPO PE")
        partes.append(pd.DataFrame({
            "ds": DS_ROMANO[i] if i < len(DS_ROMANO) else aba,
            "bairro": df[j_bairro].map(lambda v: sem_acento(v) if pd.notna(v) else np.nan) if j_bairro is not None else np.nan,
            "tipo_pe": df[j_tipo].astype(str).str.strip() if j_tipo is not None else np.nan,
            "lat": [p[0] for p in pares], "lon": [p[1] for p in pares],
            "qt_edl": pd.to_numeric(df[j_edl], errors="coerce") if j_edl is not None else np.nan,
        }))
    pes = pd.concat(partes, ignore_index=True)
    log.info("Pontos estratégicos: %d, EDLs: %d, pontos sem coordenada: %d",
             len(pes), int(pes["qt_edl"].sum()), int(pes["lat"].isna().sum()))
    return pes


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def distancia_edl_mais_proxima(arm: pd.DataFrame, pes: pd.DataFrame) -> pd.Series:
    """Distância (m) de cada armadilha ao ponto estratégico com EDL mais próximo."""
    alvo = pes.dropna(subset=["lat", "lon"])
    alvo = alvo[alvo["qt_edl"].fillna(0) > 0]
    dist = haversine_m(arm["lat"].values[:, None], arm["lon"].values[:, None],
                       alvo["lat"].values[None, :], alvo["lon"].values[None, :])
    return pd.Series(np.nanmin(dist, axis=1), index=arm.index)


def executar() -> tuple[pd.DataFrame, pd.DataFrame]:
    arm, pes = ler_armadilhas(), ler_pontos_edl()
    arm["dist_edl_m"] = distancia_edl_mais_proxima(arm, pes)
    config.INTERMEDIARIOS.mkdir(parents=True, exist_ok=True)
    arm.to_parquet(config.INTERMEDIARIOS / "armadilhas_geo.parquet", index=False)
    pes.to_parquet(config.INTERMEDIARIOS / "pontos_edl.parquet", index=False)
    return arm, pes


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    executar()

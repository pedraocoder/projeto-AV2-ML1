"""Orquestra as etapas de ingestão e preparação.

Uso:
    python -m src.pipeline            # todas as etapas
    python -m src.pipeline clima      # só uma etapa (ovt, geo, clima ou features)

As etapas `ovt` e `geo` precisam das planilhas da GEVACZ em data/raw/gevacz (ou na pasta
indicada pela variável GEVACZ_DIR). Sem elas, o pipeline segue a partir das séries agregadas
já versionadas em data/processed.
"""
from __future__ import annotations

import logging
import sys
import time

from src import config, features, geo, ingestao_clima, ingestao_ovt

ETAPAS = {"ovt": ingestao_ovt.executar, "geo": geo.executar,
          "clima": ingestao_clima.executar, "features": features.executar}
PRECISAM_GEVACZ = {"ovt", "geo"}

log = logging.getLogger("pipeline")


def rodar(etapas: list[str]) -> None:
    for nome in etapas:
        if nome in PRECISAM_GEVACZ and not ingestao_ovt.pasta_gevacz().exists():
            if (config.PROCESSADOS / "ovt_cidade_ciclo.csv").exists():
                log.warning("Planilhas da GEVACZ ausentes: etapa %s pulada, usando data/processed", nome)
                continue
            raise FileNotFoundError("Coloque o acervo da GEVACZ em data/raw/gevacz ou defina GEVACZ_DIR")
        inicio = time.perf_counter()
        log.info("Etapa %s: início", nome)
        ETAPAS[nome]()
        log.info("Etapa %s: concluída em %.1f s", nome, time.perf_counter() - inicio)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pedidas = sys.argv[1:] or list(ETAPAS)
    desconhecidas = set(pedidas) - set(ETAPAS)
    if desconhecidas:
        sys.exit(f"Etapas desconhecidas: {desconhecidas}. Use: {', '.join(ETAPAS)}")
    rodar(pedidas)

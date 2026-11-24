"""Caminhos e parâmetros compartilhados por todo o pipeline."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

DADOS = RAIZ / "data"
BRUTOS = DADOS / "raw"            # planilhas da GEVACZ (fora do Git)
CLIMA = DADOS / "clima"           # APAC e Open-Meteo (públicos)
INTERMEDIARIOS = DADOS / "interim"  # leituras por armadilha (fora do Git)
PROCESSADOS = DADOS / "processed"   # séries agregadas por ciclo
FIGURAS = RAIZ / "reports" / "figures"

# Anos de leitura das ovitrampas disponíveis no acervo da GEVACZ
ANOS_OVT = (2024, 2025, 2026)

# Uma palheta fica 15 dias em campo: é a janela de exposição usada para o clima
JANELA_DIAS = 15

# Defasagens testadas para o clima, em ciclos (1 ciclo ~ 15 dias), como no artigo
MAX_DEFASAGEM = 6

# Tolerância para aceitar a data de coleta em torno da data esperada do ciclo
TOLERANCIA_DATA_DIAS = 60

# Contagens acima deste quantil do ano são limitadas a ele (winsorização)
QUANTIL_WINSOR = 0.995

# Códigos de OBS que indicam palheta sem leitura (não é zero ovo)
OBS_SEM_LEITURA = {"F", "E", "R", "D"}

# Postos da APAC no Recife com série útil (os demais estão vazios no período)
POSTO_CHUVA_PRINCIPAL = "Recife (Alto da Brasileira)"
POSTO_CHUVA_RESERVA = "Recife (Codecipe / Santo Amaro)"

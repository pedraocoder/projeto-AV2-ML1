"""Modelos, conjuntos de variáveis, validação temporal e métricas.

Modelos da disciplina: KNN, Árvore de Decisão, Random Forest, AdaBoost e XGBoost.
Modelo extra (permitido pela especificação): SARIMAX, um dos dois melhores do artigo.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src import config

SEMENTE = 42
DS_ORDEM = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


# ------------------------------------------------------------ variáveis
def variaveis_clima() -> list[str]:
    """Uma variável por fenômeno, na defasagem escolhida no treino (temperatura média representa as três)."""
    lags = json.loads((config.PROCESSADOS / "lags_escolhidos.json").read_text())
    return [f"chuva_mm_lag{lags['chuva_mm']}", f"temp_media_lag{lags['temp_media']}", f"ur_media_lag{lags['ur_media']}"]


def conjuntos() -> dict[str, tuple[list[str], str]]:
    """nome -> (variáveis, alvo).

    - clima: só clima, alvo = IDO (o artigo "sem a defasagem da contagem de ovos");
    - clima_ido: clima + IDO do ciclo anterior, alvo = IDO (o artigo "com a defasagem");
    - clima_ido_var: mesmas variáveis, alvo = variação do IDO em relação ao ciclo anterior.
      Extensão deste trabalho: árvores e KNN não extrapolam além do que viram no treino, e 2025
      ficou acima de 2024; prevendo a variação, o nível vem da última leitura.
    """
    clima = variaveis_clima()
    return {"clima": (clima, "nivel"), "clima_ido": (clima + ["ido_lag1"], "nivel"),
            "clima_ido_var": (clima + ["ido_lag1"], "variacao")}


class ModeloVariacao(BaseEstimator, RegressorMixin):
    """Ajusta o estimador na variação IDO(t) − IDO(t−1) e devolve o nível: IDO(t−1) + variação prevista."""

    def __init__(self, estimador=None):
        self.estimador = estimador

    def fit(self, X, y):
        self.estimador_ = clone(self.estimador).fit(X, np.asarray(y) - X["ido_lag1"].to_numpy())
        return self

    def predict(self, X):
        return X["ido_lag1"].to_numpy() + self.estimador_.predict(X)


def montar(nome: str, colunas: list[str], painel: bool, alvo: str):
    """Estimador e espaço de busca prontos para o GridSearch/RandomizedSearch."""
    pipe, espaco, tipo = catalogo(colunas, painel)[nome]
    if alvo == "variacao":
        return ModeloVariacao(pipe), {f"estimador__{k}": v for k, v in espaco.items()}, tipo
    return pipe, espaco, tipo


def limpar_nome_param(k: str) -> str:
    return k.replace("estimador__", "").replace("modelo__", "")


# ------------------------------------------------------------ modelos
def _pre(colunas: list[str], painel: bool, escalar: bool) -> ColumnTransformer:
    num = [c for c in colunas if c != "ds"]
    passos = [("num", StandardScaler() if escalar else "passthrough", num)]
    if painel:
        passos.append(("ds", OneHotEncoder(categories=[DS_ORDEM], handle_unknown="ignore", sparse_output=False), ["ds"]))
    return ColumnTransformer(passos, remainder="drop", verbose_feature_names_out=False)


def catalogo(colunas: list[str], painel: bool) -> dict[str, tuple[Pipeline, dict, str]]:
    """nome -> (pipeline, espaço de busca, tipo de busca)."""
    p = lambda est, escalar=False: Pipeline([("pre", _pre(colunas, painel, escalar)), ("modelo", est)])
    return {
        "knn": (p(KNeighborsRegressor(), escalar=True),
                {"modelo__n_neighbors": [3, 5, 7, 9, 11, 15], "modelo__weights": ["uniform", "distance"],
                 "modelo__p": [1, 2]}, "grid"),
        "arvore": (p(DecisionTreeRegressor(random_state=SEMENTE)),
                   {"modelo__max_depth": [2, 3, 4, 5, None], "modelo__min_samples_leaf": [1, 2, 4, 8]}, "grid"),
        "random_forest": (p(RandomForestRegressor(random_state=SEMENTE, n_jobs=-1)),
                          {"modelo__n_estimators": randint(200, 800), "modelo__max_depth": [None, 3, 4, 6, 8],
                           "modelo__min_samples_leaf": randint(1, 8), "modelo__max_features": ["sqrt", 0.5, 1.0]},
                          "random"),
        "adaboost": (p(AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3), random_state=SEMENTE)),
                     {"modelo__n_estimators": randint(50, 400), "modelo__learning_rate": uniform(0.01, 0.5),
                      "modelo__loss": ["linear", "square"]}, "random"),
        "xgboost": (p(XGBRegressor(random_state=SEMENTE, n_jobs=2, objective="reg:squarederror")),
                    {"modelo__n_estimators": randint(100, 600), "modelo__max_depth": randint(2, 6),
                     "modelo__learning_rate": uniform(0.01, 0.2), "modelo__subsample": uniform(0.6, 0.4),
                     "modelo__colsample_bytree": uniform(0.6, 0.4), "modelo__min_child_weight": randint(1, 10)},
                    "random"),
    }


# ------------------------------------------------------------ validação
class DivisaoTemporal:
    """Validação cruzada em janela crescente sobre o índice do ciclo `t`.

    Todas as linhas do mesmo ciclo (os 8 distritos, no painel) ficam no mesmo lado da divisão,
    e o treino sempre antecede a validação. Equivale ao TimeSeriesSplit aplicado aos ciclos.
    """

    def __init__(self, t: pd.Series, n_splits: int = 4, minimo: int = 8):
        self.t, self.n_splits, self.minimo = np.asarray(t), n_splits, minimo

    def split(self, X=None, y=None, groups=None):
        ciclos = np.unique(self.t)
        resto = len(ciclos) - self.minimo
        tam = max(1, resto // self.n_splits)
        for k in range(self.n_splits):
            fim_treino = self.minimo + k * tam
            val = ciclos[fim_treino: fim_treino + tam] if k < self.n_splits - 1 else ciclos[fim_treino:]
            if len(val) == 0:
                break
            yield (np.where(np.isin(self.t, ciclos[:fim_treino]))[0], np.where(np.isin(self.t, val))[0])

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


def metricas(y, yhat, prefixo: str) -> dict[str, float]:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ok = ~np.isnan(yhat) & ~np.isnan(y)
    if not ok.any():
        return {f"{m}_{prefixo}": np.nan for m in ("mae", "rmse", "r2", "mape", "vies")}
    y, yhat = y[ok], yhat[ok]
    return {f"mae_{prefixo}": mean_absolute_error(y, yhat),
            f"rmse_{prefixo}": float(np.sqrt(mean_squared_error(y, yhat))),
            f"r2_{prefixo}": r2_score(y, yhat),
            f"mape_{prefixo}": float(np.mean(np.abs((y - yhat) / y)) * 100),
            f"vies_{prefixo}": float(np.mean(yhat - y))}


# ------------------------------------------------------------ SARIMAX
def ajustar_sarimax(y_treino: pd.Series, X_treino: pd.DataFrame | None, com_ar: bool):
    """Escolhe a ordem pelo AIC. Sem AR = regressão com erros MA ('sem defasagem do IDO').

    A componente sazonal (período de 24 ciclos) não é estimável com um só ano de treino,
    por isso fica de fora; a sazonalidade entra pelas variáveis de clima.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    ordens = [(p, 0, q) for p in ((1, 2) if com_ar else (0,)) for q in (0, 1)]
    melhor = None
    for ordem in ordens:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(y_treino.values, exog=None if X_treino is None else X_treino.values, order=ordem,
                          trend="c").fit(disp=False)
        if melhor is None or res.aic < melhor[1].aic:
            melhor = (ordem, res)
    return melhor


def prever_sarimax_um_passo(res, y_total: pd.Series, X_total: pd.DataFrame | None, n_treino: int) -> np.ndarray:
    """Previsão um passo à frente no teste, com os parâmetros do treino (sem reestimar)."""
    novo = res.apply(y_total.values, exog=None if X_total is None else X_total.values)
    return novo.get_prediction().predicted_mean[n_treino:]

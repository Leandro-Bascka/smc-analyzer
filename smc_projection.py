# -*- coding: utf-8 -*-
"""
Logica de projecao/previsao dos Modulos 8, 8.1, 8.2 e 8.3 do SMC.py (BASCKA),
convertida em funcoes. Sem matplotlib, sem backtest, sem print.
Entrada: DataFrame com colunas Open, High, Low, Close, Volume e indice de datas.
"""
import math
from math import erf, sqrt
import numpy as np
import pandas as pd

HORIZONTES = [5, 10, 15, 20, 30]

# ---------------------------------------------------------------- MODULO 8 (L5719-5734)
M8_HORIZONTES = [5, 10, 15, 20, 30]
M8_JANELA_VOLATILIDADE = 60
M8_PESO_MEDIA_HISTORICA = 0.25
M8_INFLUENCIA_CONFLUENCIA = 0.15
M8_LIMITE_DRIFT = 0.35
M8_DESVIO_CENARIO = 1.0

# ---------------------------------------------------------------- MODULO 8.1 (L6866-6885)
M81_HORIZONTES = [5, 10, 15, 20, 30]
M81_JANELA_MOMENTUM = 20
M81_JANELA_VOL_CURTA = 20
M81_JANELA_VOL_LONGA = 60
M81_HISTORICO_MINIMO = 120
M81_PESO_MOMENTUM = 0.45
M81_PESO_TENDENCIA = 0.55
M81_LIMITE_DRIFT_VOL = 0.30
M81_MULTIPLICADOR_CENARIO = 1.28

# ---------------------------------------------------------------- MODULO 8.2 (L7658-7671)
M82_HORIZONTES = [5, 10, 15, 20, 30]
M82_JANELA_VOL = 60
M82_HISTORICO_MINIMO = 120
M82_JANELA_VOLUME = 20
M82_PESO_TENDENCIA = 0.30
M82_PESO_MOMENTUM = 0.25
M82_PESO_RSI = 0.15
M82_PESO_VOLUME = 0.10
M82_PESO_DISTANCIA = 0.20
M82_LIMITE_DRIFT_VOL = 0.35

# ---------------------------------------------------------------- MODULO 8.3 (L8589-8599)
M83_HORIZONTES = [5, 10, 15, 20, 30]
M83_SWING_ESQUERDA = 3
M83_SWING_DIREITA = 3
M83_JANELA_ESTRUTURA = 20
M83_LIMITE_VOLUME = 1.20
M83_PONTUACAO_MINIMA = 40
M83_DIFERENCA_MINIMA = 15


# ============================================================================
# MODULO 8 - projecao estatistica conservadora + confluencia do Modulo 6
# ============================================================================
def m8_probabilidade_alta(drift, volatilidade, horizonte):          # L5881-5897
    if volatilidade <= 0:
        return 50.0
    z = drift * np.sqrt(horizonte) / volatilidade
    probabilidade = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return float(np.clip(probabilidade * 100, 0, 100))


def m8_projecao(dados, pontos_alta=0.0, pontos_baixa=0.0):
    """
    dados: OHLC(V) com indice de datas.
    pontos_alta/pontos_baixa: M6_RESULTADO['Pontos_Alta'/'Pontos_Baixa'] (Modulo 6,
    fora do escopo; 0/0 => confluencia neutra => modelo = 'original' conservador).
    Retorna (DataFrame M8_RESULTADO, dict diagnostico).
    """
    M8_df = dados.copy().sort_index()
    M8_df = M8_df.dropna(subset=["Open", "High", "Low", "Close"])
    if len(M8_df) < 30:
        raise ValueError("Modulo 8: sao necessarios pelo menos 30 candles validos.")
    M8_df["Close"] = pd.to_numeric(M8_df["Close"], errors="coerce")
    M8_df = M8_df.dropna(subset=["Close"])
    preco_atual = float(M8_df["Close"].iloc[-1])
    data_atual = M8_df.index[-1]
    if preco_atual <= 0:
        raise ValueError("Modulo 8: preco atual invalido.")

    M8_df["Retorno_Log"] = np.log(M8_df["Close"] / M8_df["Close"].shift(1))
    retornos = M8_df["Retorno_Log"].replace([np.inf, -np.inf], np.nan).dropna()
    retornos_recentes = retornos.tail(M8_JANELA_VOLATILIDADE)
    if len(retornos_recentes) < 20:
        raise ValueError("Modulo 8: historico insuficiente para estimar volatilidade.")
    media_historica = float(retornos_recentes.mean())
    volatilidade_diaria = float(retornos_recentes.std(ddof=1))
    if not np.isfinite(volatilidade_diaria) or volatilidade_diaria <= 0:
        raise ValueError("Modulo 8: volatilidade historica invalida.")

    pontos_alta = float(pontos_alta)
    pontos_baixa = float(pontos_baixa)
    diferenca_confluencia = pontos_alta - pontos_baixa
    direcao_confluencia = 0
    if max(pontos_alta, pontos_baixa) >= 50 and abs(diferenca_confluencia) >= 10:
        if diferenca_confluencia > 0:
            direcao_confluencia = 1
        elif diferenca_confluencia < 0:
            direcao_confluencia = -1

    drift_historico = media_historica * M8_PESO_MEDIA_HISTORICA
    influencia_direcional = (direcao_confluencia
                             * (abs(diferenca_confluencia) / 100)
                             * M8_INFLUENCIA_CONFLUENCIA
                             * volatilidade_diaria)
    drift_estimado = drift_historico + influencia_direcional
    limite_drift = M8_LIMITE_DRIFT * volatilidade_diaria
    drift_estimado = float(np.clip(drift_estimado, -limite_drift, limite_drift))

    linhas = []
    for horizonte in M8_HORIZONTES:
        desvio_projetado = volatilidade_diaria * np.sqrt(horizonte)
        retorno_central = drift_estimado * horizonte
        preco_base = preco_atual * np.exp(retorno_central)
        preco_otimista = preco_atual * np.exp(retorno_central + M8_DESVIO_CENARIO * desvio_projetado)
        preco_pessimista = preco_atual * np.exp(retorno_central - M8_DESVIO_CENARIO * desvio_projetado)
        probabilidade_alta = m8_probabilidade_alta(drift_estimado, volatilidade_diaria, horizonte)
        linhas.append({
            "Horizonte_Pregoes": horizonte,
            "Preco_Atual": preco_atual,
            "Cenario_Pessimista": preco_pessimista,
            "Cenario_Base": preco_base,
            "Cenario_Otimista": preco_otimista,
            "Probabilidade_Alta": probabilidade_alta,
            "Probabilidade_Baixa": 100 - probabilidade_alta,
            "Variacao_Base_Percentual": ((preco_base / preco_atual) - 1) * 100,
            "Volatilidade_Projetada_Percentual": (np.exp(desvio_projetado) - 1) * 100,
        })

    if drift_estimado > volatilidade_diaria * 0.03:
        tendencia_projetada = "INCLINACAO DE ALTA"
    elif drift_estimado < -volatilidade_diaria * 0.03:
        tendencia_projetada = "INCLINACAO DE BAIXA"
    else:
        tendencia_projetada = "NEUTRA / LATERAL"

    diag = {"data_atual": data_atual, "preco_atual": preco_atual,
            "media_historica": media_historica, "volatilidade_diaria": volatilidade_diaria,
            "drift_estimado": drift_estimado, "direcao_confluencia": direcao_confluencia,
            "tendencia_projetada": tendencia_projetada}
    return pd.DataFrame(linhas), diag


# ============================================================================
# MODULO 8.1 - motor adaptativo (momentum + gap EMA20/EMA50 + vol 20/60)
# ============================================================================
def m81_preparar(dados):                                             # L6891-6950
    M81_df = dados.copy().sort_index()
    M81_df = M81_df[~M81_df.index.duplicated(keep="last")]
    cols = ["Open", "High", "Low", "Close", "Volume"]
    for c in cols:
        if c not in M81_df.columns:
            raise ValueError(f"Modulo 8.1: coluna obrigatoria ausente: {c}")
    for c in cols:
        M81_df[c] = pd.to_numeric(M81_df[c], errors="coerce")
    M81_df = M81_df.dropna(subset=cols)
    M81_df = M81_df[M81_df["Close"] > 0].copy()
    if len(M81_df) < M81_HISTORICO_MINIMO + max(M81_HORIZONTES) + 1:
        raise ValueError("Historico insuficiente para executar o Modulo 8.1.")  # (exigencia so por causa do backtest)
    M81_df["Log_Close"] = np.log(M81_df["Close"])
    M81_df["Retorno_Log"] = M81_df["Log_Close"].diff()
    M81_df["EMA_20"] = M81_df["Close"].ewm(span=20, adjust=False).mean()
    M81_df["EMA_50"] = M81_df["Close"].ewm(span=50, adjust=False).mean()
    M81_df["Momentum_20"] = M81_df["Log_Close"] - M81_df["Log_Close"].shift(M81_JANELA_MOMENTUM)
    M81_df["Vol_20"] = M81_df["Retorno_Log"].rolling(M81_JANELA_VOL_CURTA).std()
    M81_df["Vol_60"] = M81_df["Retorno_Log"].rolling(M81_JANELA_VOL_LONGA).std()
    M81_df["Gap_EMA"] = np.log(M81_df["EMA_20"] / M81_df["EMA_50"])
    return M81_df


def m81_probabilidade_normal(valor):                                 # L6959
    return 0.5 * (1.0 + math.erf(valor / math.sqrt(2.0)))


def m81_calcular_volatilidade(M81_df, indice):                       # L6966-6985
    vol_curta = M81_df["Vol_20"].iloc[indice]
    vol_longa = M81_df["Vol_60"].iloc[indice]
    if not np.isfinite(vol_curta):
        vol_curta = vol_longa
    if not np.isfinite(vol_longa):
        vol_longa = vol_curta
    if not np.isfinite(vol_curta) or not np.isfinite(vol_longa):
        return np.nan
    vol = (0.60 * vol_curta) + (0.40 * vol_longa)
    return max(float(vol), 0.000001)


def m81_calcular_drift_adaptativo(M81_df, indice, volatilidade):     # L6988-7015
    momentum = M81_df["Momentum_20"].iloc[indice]
    gap_ema = M81_df["Gap_EMA"].iloc[indice]
    if not np.isfinite(momentum) or not np.isfinite(gap_ema):
        return 0.0
    momentum_diario = momentum / M81_JANELA_MOMENTUM
    tendencia_diaria = gap_ema / 20.0
    drift = (M81_PESO_MOMENTUM * momentum_diario + M81_PESO_TENDENCIA * tendencia_diaria)
    limite = M81_LIMITE_DRIFT_VOL * volatilidade
    return float(np.clip(drift, -limite, limite))


def m81_prever_original(M81_df, indice, horizonte):                  # L7018-7044 (baseline)
    inicio = max(1, indice - 59)
    retornos = M81_df["Retorno_Log"].iloc[inicio:indice + 1].dropna()
    if len(retornos) < 30:
        return np.nan
    media = float(retornos.mean())
    volatilidade = float(retornos.std())
    drift = media * 0.25
    limite = 0.35 * volatilidade
    drift = float(np.clip(drift, -limite, limite))
    return float(M81_df["Close"].iloc[indice] * np.exp(drift * horizonte))


def m81_prever_adaptativo(M81_df, indice, horizonte):                # L7047-7094
    preco = float(M81_df["Close"].iloc[indice])
    volatilidade = m81_calcular_volatilidade(M81_df, indice)
    if not np.isfinite(volatilidade):
        return None
    drift = m81_calcular_drift_adaptativo(M81_df, indice, volatilidade)
    retorno_projetado = drift * horizonte
    desvio = volatilidade * math.sqrt(horizonte)
    preco_base = preco * np.exp(retorno_projetado)
    preco_otimista = preco * np.exp(retorno_projetado + M81_MULTIPLICADOR_CENARIO * desvio)
    preco_pessimista = preco * np.exp(retorno_projetado - M81_MULTIPLICADOR_CENARIO * desvio)
    probabilidade_alta = m81_probabilidade_normal(retorno_projetado / max(desvio, 0.000001))
    probabilidade_baixa = 1.0 - probabilidade_alta
    return {
        "Preco_Base": float(preco_base),
        "Preco_Otimista": float(preco_otimista),
        "Preco_Pessimista": float(preco_pessimista),
        "Probabilidade_Alta": float(probabilidade_alta * 100),
        "Probabilidade_Baixa": float(probabilidade_baixa * 100),
        "Drift_Diario": float(drift),
        "Volatilidade_Diaria": float(volatilidade),
        "Desvio_Projetado": float(desvio),
    }


def m81_projecao_atual(dados):                                       # L7398-7432
    M81_df = m81_preparar(dados)
    ult = len(M81_df) - 1
    linhas = []
    for h in M81_HORIZONTES:
        p = m81_prever_adaptativo(M81_df, ult, h)
        if p is None:
            continue
        linhas.append({
            "Data_Origem": M81_df.index[ult], "Horizonte": h,
            "Preco_Atual": float(M81_df["Close"].iloc[ult]),
            "Cenario_Pessimista": p["Preco_Pessimista"], "Cenario_Base": p["Preco_Base"],
            "Cenario_Otimista": p["Preco_Otimista"],
            "Probabilidade_Alta_%": p["Probabilidade_Alta"],
            "Probabilidade_Baixa_%": p["Probabilidade_Baixa"],
            "Drift_Diario_%": p["Drift_Diario"] * 100,
            "Volatilidade_Diaria_%": p["Volatilidade_Diaria"] * 100,
        })
    return pd.DataFrame(linhas), M81_df


# ============================================================================
# MODULO 8.2 - indicadores causais + SINAL_TECNICO + projecao
# ============================================================================
def m82_indicadores(dados):                                          # L7680-7951 (+ 7961-7979)
    M82_df = dados.copy()
    M82_df.columns = [str(col[0] if isinstance(col, tuple) else col).strip().capitalize()
                      for col in M82_df.columns]
    M82_colunas = ["Open", "High", "Low", "Close", "Volume"]
    for c in M82_colunas:
        if c not in M82_df.columns:
            raise ValueError(f"Modulo 8.2: coluna obrigatoria ausente: {c}")
    M82_df = M82_df[M82_colunas].copy()
    for c in M82_colunas:
        M82_df[c] = pd.to_numeric(M82_df[c], errors="coerce")
    M82_df = M82_df.dropna()
    M82_df = M82_df.sort_index()
    M82_df = M82_df[~M82_df.index.duplicated(keep="last")]
    M82_df = M82_df[M82_df["Close"] > 0].copy()
    if len(M82_df) < M82_HISTORICO_MINIMO + max(M82_HORIZONTES) + 1:
        raise ValueError("Historico insuficiente para executar o Modulo 8.2.")

    M82_close = M82_df["Close"]
    M82_high = M82_df["High"]
    M82_low = M82_df["Low"]
    M82_volume = M82_df["Volume"]

    M82_df["EMA_9"] = M82_close.ewm(span=9, adjust=False).mean()
    M82_df["EMA_21"] = M82_close.ewm(span=21, adjust=False).mean()
    M82_df["EMA_50"] = M82_close.ewm(span=50, adjust=False).mean()
    M82_df["EMA_200"] = M82_close.ewm(span=200, adjust=False).mean()

    # RSI (14, alpha=1/14)
    M82_delta = M82_close.diff()
    M82_ganho = M82_delta.clip(lower=0)
    M82_perda = -M82_delta.clip(upper=0)
    M82_media_ganho = M82_ganho.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    M82_media_perda = M82_perda.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    M82_rs = M82_media_ganho / M82_media_perda.replace(0, np.nan)
    M82_df["RSI"] = 100 - (100 / (1 + M82_rs))
    M82_df["RSI"] = M82_df["RSI"].fillna(50)

    # MACD 12/26/9
    M82_ema12 = M82_close.ewm(span=12, adjust=False).mean()
    M82_ema26 = M82_close.ewm(span=26, adjust=False).mean()
    M82_df["MACD"] = M82_ema12 - M82_ema26
    M82_df["MACD_SINAL"] = M82_df["MACD"].ewm(span=9, adjust=False).mean()
    M82_df["MACD_HIST"] = M82_df["MACD"] - M82_df["MACD_SINAL"]

    # ATR 14 (alpha=1/14)
    M82_tr1 = M82_high - M82_low
    M82_tr2 = (M82_high - M82_close.shift()).abs()
    M82_tr3 = (M82_low - M82_close.shift()).abs()
    M82_tr = pd.concat([M82_tr1, M82_tr2, M82_tr3], axis=1).max(axis=1)
    M82_df["ATR"] = M82_tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    M82_df["ATR_PERCENTUAL"] = M82_df["ATR"] / M82_close

    # ADX 14
    M82_movimento_alta = M82_high.diff()
    M82_movimento_baixa = -M82_low.diff()
    M82_plus_dm = pd.Series(np.where((M82_movimento_alta > M82_movimento_baixa)
                                     & (M82_movimento_alta > 0), M82_movimento_alta, 0),
                            index=M82_df.index)
    M82_minus_dm = pd.Series(np.where((M82_movimento_baixa > M82_movimento_alta)
                                      & (M82_movimento_baixa > 0), M82_movimento_baixa, 0),
                             index=M82_df.index)
    M82_atr_suavizado = M82_tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    M82_plus_di = (100 * M82_plus_dm.ewm(alpha=1 / 14, adjust=False).mean()
                   / M82_atr_suavizado.replace(0, np.nan))
    M82_minus_di = (100 * M82_minus_dm.ewm(alpha=1 / 14, adjust=False).mean()
                    / M82_atr_suavizado.replace(0, np.nan))
    M82_dx = (100 * (M82_plus_di - M82_minus_di).abs()
              / (M82_plus_di + M82_minus_di).replace(0, np.nan))
    M82_df["ADX"] = M82_dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    M82_df["ADX"] = M82_df["ADX"].fillna(0)

    # Volume relativo (media 20)
    M82_df["VOLUME_MEDIO"] = M82_volume.rolling(M82_JANELA_VOLUME).mean()
    M82_df["VOLUME_RELATIVO"] = M82_volume / M82_df["VOLUME_MEDIO"].replace(0, np.nan)
    M82_df["VOLUME_RELATIVO"] = M82_df["VOLUME_RELATIVO"].replace([np.inf, -np.inf], np.nan).fillna(1)

    M82_df["RETORNO_LOG"] = np.log(M82_close / M82_close.shift(1))

    # ---- Sinal tecnico
    M82_df["SINAL_TENDENCIA"] = np.select(
        [(M82_df["EMA_9"] > M82_df["EMA_21"]) & (M82_df["EMA_21"] > M82_df["EMA_50"]) & (M82_df["EMA_50"] > M82_df["EMA_200"]),
         (M82_df["EMA_9"] < M82_df["EMA_21"]) & (M82_df["EMA_21"] < M82_df["EMA_50"]) & (M82_df["EMA_50"] < M82_df["EMA_200"])],
        [1.0, -1.0], default=0.0)

    M82_macd_normalizado = M82_df["MACD_HIST"] / M82_df["ATR"].replace(0, np.nan)
    M82_df["SINAL_MACD"] = np.tanh(M82_macd_normalizado.fillna(0) * 3)

    M82_df["SINAL_RSI"] = ((M82_df["RSI"] - 50) / 25).clip(-1, 1)

    M82_distancia_21 = (M82_close - M82_df["EMA_21"]) / M82_df["ATR"].replace(0, np.nan)
    M82_distancia_50 = (M82_close - M82_df["EMA_50"]) / M82_df["ATR"].replace(0, np.nan)
    M82_df["DISTANCIA_MEDIAS"] = (0.5 * np.tanh(M82_distancia_21.fillna(0))
                                  + 0.5 * np.tanh(M82_distancia_50.fillna(0)))

    M82_direcao_candle = np.sign(M82_df["Close"] - M82_df["Open"])
    M82_volume_direcional = ((M82_df["VOLUME_RELATIVO"] - 1).clip(0, 2) / 2) * M82_direcao_candle
    M82_df["SINAL_VOLUME"] = M82_volume_direcional.clip(-1, 1)

    M82_df["FORCA_TENDENCIA"] = ((M82_df["ADX"] - 15) / 25).clip(0, 1)

    M82_df["SINAL_MOMENTUM"] = 0.65 * M82_df["SINAL_MACD"] + 0.35 * M82_df["SINAL_RSI"]

    M82_df["SINAL_TECNICO"] = (
        M82_PESO_TENDENCIA * M82_df["SINAL_TENDENCIA"] * M82_df["FORCA_TENDENCIA"]
        + M82_PESO_MOMENTUM * M82_df["SINAL_MOMENTUM"]
        + M82_PESO_RSI * M82_df["SINAL_RSI"]
        + M82_PESO_VOLUME * M82_df["SINAL_VOLUME"]
        + M82_PESO_DISTANCIA * M82_df["DISTANCIA_MEDIAS"])
    M82_df["SINAL_TECNICO"] = M82_df["SINAL_TECNICO"].clip(-1, 1)

    M82_df["CLASSIFICACAO"] = np.select(
        [M82_df["SINAL_TECNICO"] >= 0.45, M82_df["SINAL_TECNICO"] >= 0.15,
         M82_df["SINAL_TECNICO"] <= -0.45, M82_df["SINAL_TECNICO"] <= -0.15],
        ["ALTA FORTE", "ALTA MODERADA", "BAIXA FORTE", "BAIXA MODERADA"], default="NEUTRO")
    return M82_df


def m82_calcular_previsao(historico, preco_atual, horizonte, sinal):  # L7986-8068
    """
    historico: Serie de RETORNO_LOG ate a data de origem (inclusive; sem o 1o NaN).
    sinal: SINAL_TECNICO da data de origem (no original: M82_df.loc[historico.index[-1], 'SINAL_TECNICO']).
    """
    retornos = historico.dropna().tail(M82_JANELA_VOL)
    if len(retornos) < 30:
        return None
    volatilidade = retornos.std()
    if not np.isfinite(volatilidade) or volatilidade <= 0:
        return None
    drift_estatistico = retornos.mean() * 0.25
    limite_drift = M82_LIMITE_DRIFT_VOL * volatilidade
    drift_estatistico = np.clip(drift_estatistico, -limite_drift, limite_drift)
    sinal = float(sinal)
    drift_tecnico = sinal * volatilidade * 0.12
    drift_total = 0.30 * drift_estatistico + 0.70 * drift_tecnico
    drift_total = np.clip(drift_total, -limite_drift, limite_drift)
    preco_base = preco_atual * np.exp(drift_total * horizonte)
    dispersao = volatilidade * np.sqrt(horizonte)
    preco_otimista = preco_base * np.exp(dispersao)
    preco_pessimista = preco_base * np.exp(-dispersao)
    z = drift_total * np.sqrt(horizonte) / volatilidade
    probabilidade_alta = (0.5 * (1 + erf(z / sqrt(2)))) * 100
    probabilidade_baixa = 100 - probabilidade_alta
    return {"Preco_Base": preco_base, "Preco_Otimista": preco_otimista,
            "Preco_Pessimista": preco_pessimista, "Probabilidade_Alta": probabilidade_alta,
            "Probabilidade_Baixa": probabilidade_baixa, "Drift_Diario": drift_total,
            "Volatilidade_Diaria": volatilidade, "Sinal_Tecnico": sinal}


def m82_projecao_atual(dados):                                       # L8261-8295
    M82_df = m82_indicadores(dados)
    ult = M82_df.iloc[-1]
    preco = float(ult["Close"])
    hist = M82_df["RETORNO_LOG"].iloc[1:]
    linhas = []
    for h in M82_HORIZONTES:
        p = m82_calcular_previsao(hist, preco, h, ult["SINAL_TECNICO"])
        if p is None:
            continue
        linhas.append({"Data": M82_df.index[-1], "Preco_Atual": preco, "Horizonte": h, **p,
                       "Classificacao": ult["CLASSIFICACAO"]})
    return pd.DataFrame(linhas), M82_df


# ============================================================================
# MODULO 8.3 - reversoes, estrutura, confirmacao e pontuacao
# ============================================================================
def m83_sinais(M82_df):                                              # L8608-9073
    M83_df = M82_df.copy().sort_index().copy()

    # Cruzamentos / momentum
    M83_df["EMA_CRUZAMENTO_ALTA"] = (M83_df["EMA_9"] > M83_df["EMA_21"]) & (M83_df["EMA_9"].shift(1) <= M83_df["EMA_21"].shift(1))
    M83_df["EMA_CRUZAMENTO_BAIXA"] = (M83_df["EMA_9"] < M83_df["EMA_21"]) & (M83_df["EMA_9"].shift(1) >= M83_df["EMA_21"].shift(1))
    M83_df["MACD_CRUZAMENTO_ALTA"] = (M83_df["MACD"] > M83_df["MACD_SINAL"]) & (M83_df["MACD"].shift(1) <= M83_df["MACD_SINAL"].shift(1))
    M83_df["MACD_CRUZAMENTO_BAIXA"] = (M83_df["MACD"] < M83_df["MACD_SINAL"]) & (M83_df["MACD"].shift(1) >= M83_df["MACD_SINAL"].shift(1))
    M83_df["MACD_MELHORA"] = M83_df["MACD_HIST"] > M83_df["MACD_HIST"].shift(1)   # nao pontua
    M83_df["MACD_PIORA"] = M83_df["MACD_HIST"] < M83_df["MACD_HIST"].shift(1)     # nao pontua
    M83_df["RSI_RECUPERACAO"] = (M83_df["RSI"] > 30) & (M83_df["RSI"].shift(1) <= 30)
    M83_df["RSI_REJEICAO"] = (M83_df["RSI"] < 70) & (M83_df["RSI"].shift(1) >= 70)

    # Divergencias de RSI (pivots 3/3 confirmados em i = pivo + 3)
    M83_df["DIVERGENCIA_ALTA"] = False
    M83_df["DIVERGENCIA_BAIXA"] = False
    M83_ultimos_fundos, M83_ultimos_topos = [], []
    M83_n = len(M83_df)
    col_da = M83_df.columns.get_loc("DIVERGENCIA_ALTA")
    col_db = M83_df.columns.get_loc("DIVERGENCIA_BAIXA")
    for i in range(M83_SWING_ESQUERDA + M83_SWING_DIREITA, M83_n):
        indice_pivo = i - M83_SWING_DIREITA
        inicio = indice_pivo - M83_SWING_ESQUERDA
        fim = indice_pivo + M83_SWING_DIREITA + 1
        janela_minimas = M83_df["Low"].iloc[inicio:fim]
        janela_maximas = M83_df["High"].iloc[inicio:fim]
        preco_minimo = float(M83_df["Low"].iloc[indice_pivo])
        preco_maximo = float(M83_df["High"].iloc[indice_pivo])
        if preco_minimo == janela_minimas.min() and (janela_minimas == preco_minimo).sum() == 1:
            rsi_pivo = float(M83_df["RSI"].iloc[indice_pivo])
            if M83_ultimos_fundos:
                fundo_anterior = M83_ultimos_fundos[-1]
                if preco_minimo < fundo_anterior["Preco"] and rsi_pivo > fundo_anterior["RSI"]:
                    M83_df.iloc[i, col_da] = True
            M83_ultimos_fundos.append({"Indice": indice_pivo, "Preco": preco_minimo, "RSI": rsi_pivo})
        if preco_maximo == janela_maximas.max() and (janela_maximas == preco_maximo).sum() == 1:
            rsi_pivo = float(M83_df["RSI"].iloc[indice_pivo])
            if M83_ultimos_topos:
                topo_anterior = M83_ultimos_topos[-1]
                if preco_maximo > topo_anterior["Preco"] and rsi_pivo < topo_anterior["RSI"]:
                    M83_df.iloc[i, col_db] = True
            M83_ultimos_topos.append({"Indice": indice_pivo, "Preco": preco_maximo, "RSI": rsi_pivo})

    # Rompimento de estrutura (BOS / CHoCH)
    M83_df["MAXIMA_ANTERIOR"] = M83_df["High"].rolling(M83_JANELA_ESTRUTURA).max().shift(1)
    M83_df["MINIMA_ANTERIOR"] = M83_df["Low"].rolling(M83_JANELA_ESTRUTURA).min().shift(1)
    M83_df["ROMPIMENTO_ALTA"] = M83_df["Close"] > M83_df["MAXIMA_ANTERIOR"]
    M83_df["ROMPIMENTO_BAIXA"] = M83_df["Close"] < M83_df["MINIMA_ANTERIOR"]
    M83_df["TENDENCIA_ANTERIOR"] = np.select(
        [M83_df["EMA_50"].shift(1) > M83_df["EMA_200"].shift(1),
         M83_df["EMA_50"].shift(1) < M83_df["EMA_200"].shift(1)], [1, -1], default=0)
    M83_df["ESTRUTURA_ALTA"] = "NENHUM"
    M83_df["ESTRUTURA_BAIXA"] = "NENHUM"
    M83_df.loc[M83_df["ROMPIMENTO_ALTA"] & (M83_df["TENDENCIA_ANTERIOR"] == -1), "ESTRUTURA_ALTA"] = "CHoCH"
    M83_df.loc[M83_df["ROMPIMENTO_ALTA"] & (M83_df["TENDENCIA_ANTERIOR"] != -1), "ESTRUTURA_ALTA"] = "BOS"
    M83_df.loc[M83_df["ROMPIMENTO_BAIXA"] & (M83_df["TENDENCIA_ANTERIOR"] == 1), "ESTRUTURA_BAIXA"] = "CHoCH"
    M83_df.loc[M83_df["ROMPIMENTO_BAIXA"] & (M83_df["TENDENCIA_ANTERIOR"] != 1), "ESTRUTURA_BAIXA"] = "BOS"

    # Enfraquecimento
    M83_df["ADX_EM_QUEDA"] = (M83_df["ADX"] < M83_df["ADX"].shift(1)) & (M83_df["ADX"].shift(1) < M83_df["ADX"].shift(2))
    M83_df["ENFRAQUECIMENTO_ALTA"] = M83_df["ADX_EM_QUEDA"] & (M83_df["ADX"] >= 20) & (M83_df["MACD_HIST"] < 0) & (M83_df["RSI"] < 50)
    M83_df["ENFRAQUECIMENTO_BAIXA"] = M83_df["ADX_EM_QUEDA"] & (M83_df["ADX"] >= 20) & (M83_df["MACD_HIST"] > 0) & (M83_df["RSI"] > 50)

    # Volume
    M83_df["VOLUME_CONFIRMADO_ALTA"] = (M83_df["VOLUME_RELATIVO"] >= M83_LIMITE_VOLUME) & (M83_df["Close"] > M83_df["Open"])
    M83_df["VOLUME_CONFIRMADO_BAIXA"] = (M83_df["VOLUME_RELATIVO"] >= M83_LIMITE_VOLUME) & (M83_df["Close"] < M83_df["Open"])

    # Pontuacao
    M83_df["PONTOS_ALTA"] = 0.0
    M83_df["PONTOS_BAIXA"] = 0.0
    M83_df.loc[M83_df["DIVERGENCIA_ALTA"], "PONTOS_ALTA"] += 20
    M83_df.loc[M83_df["DIVERGENCIA_BAIXA"], "PONTOS_BAIXA"] += 20
    M83_df.loc[M83_df["EMA_CRUZAMENTO_ALTA"], "PONTOS_ALTA"] += 15
    M83_df.loc[M83_df["EMA_CRUZAMENTO_BAIXA"], "PONTOS_BAIXA"] += 15
    M83_df.loc[M83_df["MACD_CRUZAMENTO_ALTA"], "PONTOS_ALTA"] += 15
    M83_df.loc[M83_df["MACD_CRUZAMENTO_BAIXA"], "PONTOS_BAIXA"] += 15
    M83_df.loc[M83_df["RSI_RECUPERACAO"], "PONTOS_ALTA"] += 15
    M83_df.loc[M83_df["RSI_REJEICAO"], "PONTOS_BAIXA"] += 15
    M83_df.loc[M83_df["ESTRUTURA_ALTA"] == "BOS", "PONTOS_ALTA"] += 20
    M83_df.loc[M83_df["ESTRUTURA_ALTA"] == "CHoCH", "PONTOS_ALTA"] += 25
    M83_df.loc[M83_df["ESTRUTURA_BAIXA"] == "BOS", "PONTOS_BAIXA"] += 20
    M83_df.loc[M83_df["ESTRUTURA_BAIXA"] == "CHoCH", "PONTOS_BAIXA"] += 25
    M83_df.loc[M83_df["VOLUME_CONFIRMADO_ALTA"], "PONTOS_ALTA"] += 10
    M83_df.loc[M83_df["VOLUME_CONFIRMADO_BAIXA"], "PONTOS_BAIXA"] += 10
    M83_df.loc[M83_df["ENFRAQUECIMENTO_ALTA"], "PONTOS_ALTA"] += 5
    M83_df.loc[M83_df["ENFRAQUECIMENTO_BAIXA"], "PONTOS_BAIXA"] += 5
    M83_df["PONTOS_ALTA"] = M83_df["PONTOS_ALTA"].clip(0, 100)
    M83_df["PONTOS_BAIXA"] = M83_df["PONTOS_BAIXA"].clip(0, 100)

    # Classificacao
    M83_df["DIFERENCA_PONTOS"] = M83_df["PONTOS_ALTA"] - M83_df["PONTOS_BAIXA"]
    M83_df["SINAL"] = "SEM SINAL"
    M83_compra = (M83_df["PONTOS_ALTA"] >= M83_PONTUACAO_MINIMA) & (M83_df["DIFERENCA_PONTOS"] >= M83_DIFERENCA_MINIMA)
    M83_venda = (M83_df["PONTOS_BAIXA"] >= M83_PONTUACAO_MINIMA) & (M83_df["DIFERENCA_PONTOS"] <= -M83_DIFERENCA_MINIMA)
    M83_df.loc[M83_compra, "SINAL"] = "COMPRA"
    M83_df.loc[M83_venda, "SINAL"] = "VENDA"
    M83_df["TIPO_SINAL"] = "NENHUM"
    M83_df.loc[M83_compra & (M83_df["ESTRUTURA_ALTA"] == "CHoCH"), "TIPO_SINAL"] = "REVERSAO_ALTA"
    M83_df.loc[M83_venda & (M83_df["ESTRUTURA_BAIXA"] == "CHoCH"), "TIPO_SINAL"] = "REVERSAO_BAIXA"
    M83_df.loc[M83_compra & (M83_df["TIPO_SINAL"] == "NENHUM"), "TIPO_SINAL"] = "CONFIRMACAO_ALTA"
    M83_df.loc[M83_venda & (M83_df["TIPO_SINAL"] == "NENHUM"), "TIPO_SINAL"] = "CONFIRMACAO_BAIXA"
    return M83_df


def m83_diagnostico_atual(M83_df):                                   # L9198-9216
    a = M83_df.iloc[-1]
    return {"Data": M83_df.index[-1], "Preco": float(a["Close"]), "RSI": float(a["RSI"]),
            "ADX": float(a["ADX"]), "MACD_HIST": float(a["MACD_HIST"]),
            "Volume_Relativo": float(a["VOLUME_RELATIVO"]),
            "Pontos_Alta": float(a["PONTOS_ALTA"]), "Pontos_Baixa": float(a["PONTOS_BAIXA"]),
            "Sinal": a["SINAL"], "Tipo_Sinal": a["TIPO_SINAL"],
            "Estrutura_Alta": a["ESTRUTURA_ALTA"], "Estrutura_Baixa": a["ESTRUTURA_BAIXA"],
            "Divergencia_Alta": bool(a["DIVERGENCIA_ALTA"]), "Divergencia_Baixa": bool(a["DIVERGENCIA_BAIXA"])}


# ============================================================================
# Orquestrador
# ============================================================================
def projetar_tudo(dados, pontos_alta_m6=0.0, pontos_baixa_m6=0.0):
    m8, d8 = m8_projecao(dados, pontos_alta_m6, pontos_baixa_m6)
    m81, _ = m81_projecao_atual(dados)
    m82, df82 = m82_projecao_atual(dados)
    df83 = m83_sinais(df82)
    return {"M8": m8, "M8_diag": d8, "M81": m81, "M82": m82, "M82_df": df82,
            "M83_df": df83, "M83_atual": m83_diagnostico_atual(df83)}

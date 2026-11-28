# ============================================================
# SCANNER B3 - procura ativos com gatilho SMC ocorrido ou perto da zona de entrada
# ============================================================
from __future__ import annotations

import numpy as np
import pandas as pd

import smc_engine as eng

# Lista ampla de acoes da B3 (sufixo .SA do Yahoo). Tickers que mudaram ou saíram de
# negociacao apenas falham no download e sao contados no relatorio do scan.
B3_LIQUIDAS = """
ABEV3 ALOS3 ASAI3 AURE3 AXIA3 AXIA6 B3SA3 BBAS3 BBDC3 BBDC4 BBSE3 BEEF3 BPAC11 BRAP4 BRAV3 BRFS3
BRKM5 CMIG4 CMIN3 COGN3 CPFE3 CPLE3 CPLE6 CRFB3 CSAN3 CSNA3 CXSE3 CYRE3 DXCO3 EGIE3 ELET3 ELET6
EMBR3 ENEV3 ENGI11 EQTL3 EZTC3 FLRY3 GGBR4 GOAU4 HAPV3 HYPE3 IGTI11 IRBR3 ISAE4 ITSA4 ITUB4 JBSS3
KLBN11 LREN3 LWSA3 MGLU3 MRFG3 MRVE3 MULT3 NTCO3 PCAR3 PETR3 PETR4 PETZ3 PRIO3 RADL3 RAIL3 RAIZ4
RDOR3 RECV3 RENT3 SANB11 SBSP3 SLCE3 SMTO3 SUZB3 TAEE11 TIMS3 TOTS3 TRPL4 UGPA3 USIM5 VALE3 VAMO3
VBBR3 VIVT3 WEGE3 YDUQ3
""".split()

B3_AMPLA = B3_LIQUIDAS + """
ALPA4 ALUP11 AMAR3 ANIM3 ARZZ3 AZUL4 BHIA3 BMOB3 BRSR6 CAML3 CASH3 CBAV3 CCRO3 CEAB3 CSMG3 CURY3
CVCB3 DASA3 DIRR3 ECOR3 ENAT3 FESA4 FRAS3 GMAT3 GOLL4 GRND3 HBOR3 INTB3 JHSM3 KEPL3 LAVV3 LEVE3
LJQQ3 LOGG3 MBLY3 MDIA3 MEAL3 MILS3 MOVI3 MYPK3 ODPV3 ONCO3 ORVR3 PGMN3 PLPL3 POMO4 PSSA3 QUAL3
RANI3 SAPR11 SEER3 SIMH3 SOMA3 STBP3 TEND3 TGMA3 TUPY3 VIVA3 VIVR3 VULC3 WIZC3 ZAMP3 AMBP3 AERI3
""".split()


def normalize(tickers) -> list[str]:
    out = []
    for t in tickers:
        t = str(t).strip().upper()
        if not t:
            continue
        if not t.endswith(".SA") and "-" not in t and "=" not in t and "." not in t:
            t += ".SA"
        if t not in out:
            out.append(t)
    return out


def download_batch(tickers: list[str], period="2y", interval="1d", chunk=40):
    """Baixa em lotes. Retorna (dict ticker->DataFrame, lista de falhas)."""
    import yfinance as yf
    dados, falhas = {}, []
    for i in range(0, len(tickers), chunk):
        lote = tickers[i:i + chunk]
        try:
            raw = yf.download(lote, period=period, interval=interval, group_by="ticker",
                              auto_adjust=False, progress=False, threads=True)
        except Exception:
            falhas += lote
            continue
        for t in lote:
            try:
                d = raw[t] if len(lote) > 1 else raw
                d = d.dropna(how="all")
                if len(d) < 90:
                    falhas.append(t)
                    continue
                dados[t] = d
            except Exception:
                falhas.append(t)
    return dados, falhas


def synthetic_batch(tickers: list[str], n=520):
    """Dados sinteticos (um seed por ativo) para testar o scanner sem internet."""
    return {t: eng.synthetic_ohlcv(n=n, seed=100 + i, start_price=10 + (i * 7) % 60)
            for i, t in enumerate(tickers)}, []


def _near_zone(R, max_dist: float, allow_counter: bool):
    """Zona de entrada (OB/Breaker/FVG vivos) mais proxima do preco, no sentido da tendencia."""
    df, atr = R["df"], R["atr"]
    n = len(df)
    price = float(df["Close"].iloc[-1])
    trend = R["trend"][-1]
    cands = []
    for ob in R["obs"]:
        st_ = eng.ob_state(ob, n - 1)
        if st_ is None:
            continue
        d, kind = st_
        nome = ("Breaker" if kind == "BREAKER" else "OB") + ("↑" if d == "ALTA" else "↓") + "★" * ob["stars"]
        cands.append((d, ob["lo"], ob["hi"], nome))
    for f in R["fvgs"]:
        if eng.fvg_alive(f, n - 1):
            d = "ALTA" if f["tipo"] == "BULL" else "BAIXA"
            cands.append((d, f["lo"], f["hi"], "FVG" + ("↑" if d == "ALTA" else "↓")))
    best = None
    for d, lo, hi, nome in cands:
        if not allow_counter and d != trend:
            continue
        # lado correto: zona de compra abaixo/dentro do preco; zona de venda acima/dentro
        if d == "ALTA" and lo > price:
            continue
        if d == "BAIXA" and hi < price:
            continue
        dist = eng.zone_dist(lo, hi, price) / price
        if dist <= max_dist and (best is None or dist < best["dist"]):
            best = dict(dir=d, lo=lo, hi=hi, nome=nome, dist=dist)
    return best


def scan_one(ticker, df, params, trig_days=3, max_dist=0.05, allow_counter=False):
    R = eng.analyze(df, {**params, "skip_proj": True})
    price = float(R["df"]["Close"].iloc[-1])
    ev = R["ev"]
    trend = R["trend"][-1]
    base = dict(Ativo=ticker.replace(".SA", ""), Preço=round(price, 2),
                Tendência={"ALTA": "Alta ▲", "BAIXA": "Baixa ▼"}.get(trend, "Neutra"),
                **{"Pts compra": round(float(ev["pts_alta"].iloc[-1])),
                   "Pts venda": round(float(ev["pts_baixa"].iloc[-1]))})
    abertos = [t for t in R["triggers"] if t["estado"] == "ABERTO" and t["ago"] <= trig_days]
    if abertos:
        t = max(abertos, key=lambda x: x["idx"])
        return dict(base, Situação="GATILHO OCORREU", Direção=t["dir"], Tipo=t["tipo"].title(),
                    Zona=t["zona"], **{"Dist. zona %": 0.0, "Há (candles)": t["ago"],
                                        "Entrada": round(t["entry"], 2), "Stop": round(t["stop"], 2),
                                        "Alvo 1": round(t["t1"][1], 2) if t["t1"] else None,
                                        "Alvo 2": round(t["t2"][1], 2) if t["t2"] else None,
                                        "RR1": round(t["rr1"], 1) if t["rr1"] else None})
    z = _near_zone(R, max_dist, allow_counter)
    if z:
        return dict(base, Situação="PERTO DA ENTRADA" if z["dist"] > 0 else "NA ZONA DE ENTRADA",
                    Direção="COMPRA" if z["dir"] == "ALTA" else "VENDA", Tipo="—", Zona=z["nome"],
                    **{"Dist. zona %": round(z["dist"] * 100, 2), "Há (candles)": None,
                       "Entrada": round(z["hi"] if z["dir"] == "ALTA" else z["lo"], 2),
                       "Stop": None, "Alvo 1": None, "Alvo 2": None, "RR1": None})
    return None


def scan_all(dados: dict, params: dict, trig_days=3, max_dist=0.05, allow_counter=False, progress=None):
    rows, erros = [], []
    total = len(dados)
    for i, (t, df) in enumerate(dados.items(), 1):
        try:
            d = eng.clean_ohlcv(df)
            r = scan_one(t, d, params, trig_days, max_dist, allow_counter)
            if r:
                rows.append(r)
        except Exception as ex:
            erros.append((t, f"{type(ex).__name__}: {ex}"))
        if progress:
            progress(i / total, t)
    out = pd.DataFrame(rows)
    if len(out):
        ordem = {"GATILHO OCORREU": 0, "NA ZONA DE ENTRADA": 1, "PERTO DA ENTRADA": 2}
        out["_o"] = out["Situação"].map(ordem)
        out = out.sort_values(["_o", "Dist. zona %", "Há (candles)"]).drop(columns="_o").reset_index(drop=True)
    return out, erros

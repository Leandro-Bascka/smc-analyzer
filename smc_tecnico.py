# ============================================================
# METODOLOGIA TECNICA: MEDIAS MOVEIS (9, 21, 50, 200) + MACD + RSI
# Mesmo formato de saida do smc_engine.analyze(), para o app,
# o scanner e o snapshot funcionarem sem alteracao.
# ============================================================
from __future__ import annotations

import numpy as np
import pandas as pd

import smc_engine as eng

PERIODOS = (9, 21, 50, 200)
TIPOS_MM = ["Misto (9/21 exp. + 50/200 simples)", "Exponencial (todas)", "Simples (todas)"]
RSI_N, MACD_RAPIDA, MACD_LENTA, MACD_SINAL = 14, 12, 26, 9


def _mm(s: pd.Series, n: int, tipo: str) -> pd.Series:
    exp = tipo.startswith("Exponencial") or (tipo.startswith("Misto") and n <= 21)
    if exp:
        return s.ewm(span=n, adjust=False, min_periods=n).mean()
    return s.rolling(n, min_periods=n).mean()


def indicadores(df: pd.DataFrame, tipo: str = TIPOS_MM[0]) -> dict:
    c = df["Close"]
    ma = {n: _mm(c, n, tipo) for n in PERIODOS}
    ema_f = c.ewm(span=MACD_RAPIDA, adjust=False).mean()
    ema_s = c.ewm(span=MACD_LENTA, adjust=False).mean()
    macd = ema_f - ema_s
    sig = macd.ewm(span=MACD_SINAL, adjust=False).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / RSI_N, adjust=False, min_periods=RSI_N).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / RSI_N, adjust=False, min_periods=RSI_N).mean()
    rsi = 100 - 100 / (1 + g / l.replace(0, np.nan))
    rsi = rsi.fillna(100.0).where(g.notna(), np.nan)
    return dict(ma=ma, macd=macd, sig=sig, hist=macd - sig, rsi=rsi, tipo=tipo)


def _cross_up(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.zeros(len(a), bool)
    out[1:] = (a[:-1] <= b[:-1]) & (a[1:] > b[1:])
    return out


def _cross_dn(a, b):
    return _cross_up(b, a)


def analyze(df: pd.DataFrame, params: dict | None = None) -> dict:
    p = {**eng.DEFAULT_PARAMS, **(params or {})}
    df = eng.clean_ohlcv(df)
    if len(df) < 80:
        raise ValueError("Histórico insuficiente (mínimo 80 candles).")
    n = len(df)
    atr = eng.calc_atr(df, p["atr_period"]).to_numpy()
    O, H, L, C = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    ind = indicadores(df, p.get("ma_tipo", TIPOS_MM[0]))
    m9, m21, m50, m200 = (ind["ma"][k].to_numpy() for k in PERIODOS)
    macd, sig, hist, rsi = (ind[k].to_numpy() for k in ("macd", "sig", "hist", "rsi"))
    gt = lambda a, b: np.where(np.isfinite(a) & np.isfinite(b), a > b, False)
    lt = lambda a, b: np.where(np.isfinite(a) & np.isfinite(b), a < b, False)

    x_ma_up, x_ma_dn = _cross_up(m9, m21), _cross_dn(m9, m21)
    x_mc_up, x_mc_dn = _cross_up(macd, sig), _cross_dn(macd, sig)
    r50_up, r50_dn = _cross_up(rsi, np.full(n, 50.0)), _cross_dn(rsi, np.full(n, 50.0))
    r30_up, r70_dn = _cross_up(rsi, np.full(n, 30.0)), _cross_dn(rsi, np.full(n, 70.0))

    def recente(x, k=3):
        return pd.Series(x).rolling(k, min_periods=1).max().to_numpy().astype(bool)

    rc = {"ma_up": recente(x_ma_up), "ma_dn": recente(x_ma_dn),
          "mc_up": recente(x_mc_up), "mc_dn": recente(x_mc_dn),
          "r_up": recente(r30_up | r50_up), "r_dn": recente(r70_dn | r50_dn)}

    vol_rel = (df["Volume"] / df["Volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
               ).fillna(0).to_numpy()
    hist_prev = np.r_[np.nan, hist[:-1]]

    def pontos(alta: bool):
        s = np.zeros(n)
        if alta:
            s += 10 * gt(m9, m21) + 10 * gt(m21, m50) + 10 * gt(m50, m200) + 10 * gt(C, m200) + 5 * gt(C, m21)
            s += 10 * gt(macd, sig) + 5 * gt(hist, hist_prev) + 10 * gt(macd, np.zeros(n))
            s += 10 * gt(rsi, np.full(n, 50.0)) + 5 * ((rsi > 50) & (rsi <= 70)) + 10 * rc["r_up"]
            s += 15 * rc["ma_up"] + 10 * rc["mc_up"]
            s += 5 * ((C > O) & (vol_rel >= 1.2))
            s -= 10 * (np.nan_to_num(rsi, nan=50) > 75)
        else:
            s += 10 * lt(m9, m21) + 10 * lt(m21, m50) + 10 * lt(m50, m200) + 10 * lt(C, m200) + 5 * lt(C, m21)
            s += 10 * lt(macd, sig) + 5 * lt(hist, hist_prev) + 10 * lt(macd, np.zeros(n))
            s += 10 * lt(rsi, np.full(n, 50.0)) + 5 * ((rsi < 50) & (rsi >= 30)) + 10 * rc["r_dn"]
            s += 15 * rc["ma_dn"] + 10 * rc["mc_dn"]
            s += 5 * ((C < O) & (vol_rel >= 1.2))
            s -= 10 * (np.nan_to_num(rsi, nan=50) < 25)
        return np.clip(s, 0, 100)

    pts_a, pts_b = pontos(True), pontos(False)

    trend = np.array(["NEUTRO"] * n, dtype=object)
    trend[gt(m21, m50) & gt(C, m50)] = "ALTA"
    trend[lt(m21, m50) & lt(C, m50)] = "BAIXA"

    # ---- gatilhos ----
    trig, trig_tipo, trig_txt, trig_zone = [""] * n, [""] * n, [""] * n, [None] * n
    for t in range(30, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        for d in ("ALTA", "BAIXA"):
            bull = d == "ALTA"
            opp_pts = pts_b[t] if bull else pts_a[t]
            my_pts = pts_a[t] if bull else pts_b[t]
            ev_ma = x_ma_up[t] if bull else x_ma_dn[t]
            ev_mc = x_mc_up[t] if bull else x_mc_dn[t]
            ev_r = (r50_up[t] or r30_up[t]) if bull else (r50_dn[t] or r70_dn[t])
            if not (ev_ma or ev_mc or ev_r):
                continue
            ref = m50[t] if np.isfinite(m50[t]) else m21[t]
            lado_ok = (C[t] > ref) if bull else (C[t] < ref)
            macd_ok = (macd[t] > sig[t]) if bull else (macd[t] < sig[t])
            ma_ok = (m9[t] > m21[t]) if bull else (m9[t] < m21[t])
            rsi_ok = np.isfinite(rsi[t]) and ((45 <= rsi[t] <= 75) if bull else (25 <= rsi[t] <= 55))
            candle_ok = C[t] > O[t] if bull else C[t] < O[t]
            nomes = [x for x, f in (("Cruz. MM9/21", ev_ma), ("Cruz. MACD", ev_mc), ("RSI 50/30", ev_r)) if f]
            if (ev_ma or ev_mc) and macd_ok and ma_ok and lado_ok and rsi_ok \
                    and my_pts >= p["min_pts"] and my_pts - opp_pts >= p["diff_pts"]:
                tp = "CONFIRMADO"
            elif candle_ok and C[t] > m21[t] if bull else (candle_ok and C[t] < m21[t]):
                if my_pts >= max(p["min_pts"] - 15, 25) and my_pts > opp_pts:
                    tp = "ANTECIPADO"
                else:
                    continue
            else:
                continue
            trig[t], trig_tipo[t] = ("COMPRA" if bull else "VENDA"), tp
            trig_txt[t] = " + ".join(nomes)
            if np.isfinite(m21[t]):
                zz = max(m21[t], L[t] - 2.5 * a) if bull else min(m21[t], H[t] + 2.5 * a)
                trig_zone[t] = (zz, zz, trig_txt[t], 0.0)
            break

    ev = pd.DataFrame({"pts_alta": pts_a, "pts_baixa": pts_b, "trend": trend, "trig": trig,
                       "trig_tipo": trig_tipo, "vol_rel": vol_rel}, index=df.index)
    swings = eng.find_swings(df, p["swing_left"], p["swing_right"])

    triggers = []
    for t in np.flatnonzero(ev["trig"].to_numpy() != ""):
        t = int(t)
        fib_t = eng.fib_analysis(df, atr, t, p["fib_window"], p["min_dist_target_atr"], swings)
        plan = eng.build_plan(df, atr, t, ev["trig"].iloc[t], trig_zone[t], fib_t, p, swings)
        if plan is None:
            continue
        triggers.append(dict(
            idx=t, data=df.index[t], dir=ev["trig"].iloc[t], tipo=ev["trig_tipo"].iloc[t],
            ago=n - 1 - t, zona=trig_txt[t], zona_lo=None, zona_hi=None,
            pts=float(pts_a[t] if ev["trig"].iloc[t] == "COMPRA" else pts_b[t]), **plan))

    fib = eng.fib_analysis(df, atr, n - 1, p["fib_window"], p["min_dist_target_atr"], swings)
    sr = sr_levels(df, atr, ind, swings, fib, p)

    proj, proj_err = None, None
    if n >= 151 and not p.get("skip_proj"):
        try:
            import smc_projection as sp
            proj = sp.projetar_tudo(df, float(pts_a[-1]), float(pts_b[-1]))
        except Exception as ex:
            proj_err = f"{type(ex).__name__}: {ex}"
    else:
        proj_err = "Projeção estatística (módulos 8.x) exige ao menos 151 candles."
    fc = eng.forecast_paths(df, atr, trend, ev, sr, fib, triggers, p.get("proj_days", 30), proj=proj,
                            rotulo="Técnica (MM + MACD + RSI)")

    cruz = []
    for nome, up_, dn_ in (("MM9/21", x_ma_up, x_ma_dn), ("MACD", x_mc_up, x_mc_dn)):
        for i in np.flatnonzero(up_):
            cruz.append(dict(idx=int(i), nome=nome, dir="ALTA"))
        for i in np.flatnonzero(dn_):
            cruz.append(dict(idx=int(i), nome=nome, dir="BAIXA"))

    return dict(df=df, atr=atr, params=p, swings=swings, trend=trend, events=[], obs=[], fvgs=[],
                pools=[], sweeps=[], ev=ev, triggers=triggers, fib=fib, sr=sr, forecast=fc,
                proj=proj, proj_err=proj_err, ind=ind, cruzamentos=cruz, metodo="tecnica")


def sr_levels(df, atr, ind, swings, fib, p):
    n = len(df)
    price = float(df["Close"].iloc[-1])
    a = atr[-1] if np.isfinite(atr[-1]) and atr[-1] > 0 else price * 0.02
    peso_mm = {9: 1.5, 21: 2.5, 50: 3.5, 200: 4.5}
    cands = []
    for k, s in ind["ma"].items():
        v = s.iloc[-1]
        if np.isfinite(v):
            cands.append((float(v), peso_mm[k], f"MM{k}", "S" if v <= price else "R"))
    sh = [s for s in swings if s["tipo"] == "H" and s["conf"] <= n - 1 and s["preco"] > price]
    sl = [s for s in swings if s["tipo"] == "L" and s["conf"] <= n - 1 and s["preco"] < price]
    if sh:
        s = min(sh, key=lambda x: x["preco"] - price)
        cands.append((s["preco"], 2.0, "Topo", "R"))
    if sl:
        s = min(sl, key=lambda x: price - x["preco"])
        cands.append((s["preco"], 2.0, "Fundo", "S"))
    out = []
    for lado in ("S", "R"):
        lst = sorted([c for c in cands if c[3] == lado], key=lambda c: c[0])
        groups = []
        for c in lst:
            if groups and abs(c[0] - groups[-1][-1][0]) <= 0.3 * a:
                groups[-1].append(c)
            else:
                groups.append([c])
        merged = []
        for g in groups:
            pr = float(np.mean([x[0] for x in g]))
            peso = sum(x[1] for x in g)
            fibc = bool(fib) and any(abs(v - pr) <= 0.3 * a for _, v in fib["levels_up"] + fib["levels_dn"])
            peso += 1 if fibc else 0
            merged.append(dict(lado=lado, preco=pr, peso=peso,
                               nome=" + ".join(sorted({x[2] for x in g})) + (" +Fib" if fibc else ""),
                               dist_atr=abs(pr - price) / a, n=len(g)))
        merged.sort(key=lambda m: -m["peso"] / (1 + m["dist_atr"]))
        top = sorted(merged[:p["sr_count"]], key=lambda m: m["dist_atr"])
        for i, m in enumerate(top, 1):
            m["rot"] = f"{lado}{i}"
        out += top
    return out

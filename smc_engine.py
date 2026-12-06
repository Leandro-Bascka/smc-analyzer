# ============================================================
# BASCKA SMC - MOTOR DE ANALISE
# Baseado nos modulos 1-7 do SMC.py e no PDF "Smart Money Concept
# Trading Strategy" (HowToTrade).
#
# Tudo e calculado de forma CAUSAL: o estado de cada candle usa
# somente informacao disponivel ate aquele candle.
# ============================================================
from __future__ import annotations

import numpy as np
import pandas as pd

FIB_LEVELS = [0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.272, 1.618, 2.0, 2.618]

DEFAULT_PARAMS = dict(
    swing_left=3,
    swing_right=3,
    atr_period=14,
    ob_lookback=12,
    fvg_min_atr=0.05,
    liq_tol_atr=0.20,
    min_pts=40,          # pontuacao minima para gatilho CONFIRMADO
    diff_pts=8,          # diferenca minima entre compradores e vendedores
    trigger_lookback=3,  # gatilhos "hoje ate N pregoes antes"
    fib_window=90,       # janela para a perna de Fibonacci
    stop_buffer_atr=0.25,
    min_dist_target_atr=0.5,
    sr_count=3,
)


# ------------------------------------------------------------
# DADOS
# ------------------------------------------------------------
def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.copy()
    df.columns = [str(c).capitalize() for c in df.columns]
    cols = ["Open", "High", "Low", "Close", "Volume"]
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"Coluna ausente: {c}")
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0)
    df = df[(df["Close"] > 0)].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


def synthetic_ohlcv(n=520, seed=7, start_price=35.0) -> pd.DataFrame:
    """Serie sintetica com regimes de tendencia (somente para teste offline)."""
    rng = np.random.default_rng(seed)
    drift = np.zeros(n)
    i = 0
    while i < n:
        L = int(rng.integers(25, 70))
        drift[i:i + L] = rng.choice([-0.0025, -0.001, 0.0, 0.001, 0.0028])
        i += L
    ret = drift + rng.normal(0, 0.016, n)
    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.004, n))
    span = np.abs(rng.normal(0, 0.009, n)) + 0.002
    high = np.maximum(open_, close) * (1 + span)
    low = np.minimum(open_, close) * (1 - span)
    vol = rng.integers(8_000_000, 40_000_000, n) * (1 + 0.8 * np.abs(ret) / 0.016)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": vol}, index=idx)


def calc_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - pc).abs(),
                    (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


# ------------------------------------------------------------
# AUXILIARES
# ------------------------------------------------------------
def qf(q) -> float:
    q = str(q).upper()
    if q in ("FORTE", "ALTA"):
        return 1.0
    if q in ("MEDIA", "MODERADA"):
        return 0.85
    if q in ("FRACA", "BAIXA"):
        return 0.65
    return 0.8


def dist_factor(d_atr: float) -> float:
    if d_atr <= 0.25:
        return 1.0
    if d_atr <= 0.5:
        return 0.9
    if d_atr <= 0.75:
        return 0.82
    return 0.75


def zone_dist(lo: float, hi: float, p: float) -> float:
    if lo <= p <= hi:
        return 0.0
    return p - hi if p > hi else lo - p


# ------------------------------------------------------------
# 1. SWINGS E ESTRUTURA (modulo 2)
# ------------------------------------------------------------
def find_swings(df, left=3, right=3):
    H = df["High"].to_numpy()
    L = df["Low"].to_numpy()
    n = len(df)
    out = []
    for i in range(left, n - right):
        wh = H[i - left:i + right + 1]
        wl = L[i - left:i + right + 1]
        if H[i] == wh.max() and int(np.argmax(wh)) == left:
            out.append(dict(idx=i, conf=i + right, tipo="H", preco=float(H[i])))
        if L[i] == wl.min() and int(np.argmin(wl)) == left:
            out.append(dict(idx=i, conf=i + right, tipo="L", preco=float(L[i])))
    out.sort(key=lambda s: s["idx"])
    ph = pl = None
    for s in out:
        if s["tipo"] == "H":
            s["rot"] = "H" if ph is None else ("HH" if s["preco"] > ph else "LH")
            ph = s["preco"]
        else:
            s["rot"] = "L" if pl is None else ("HL" if s["preco"] > pl else "LL")
            pl = s["preco"]
    return out


def market_structure(df, swings):
    n = len(df)
    C = df["Close"].to_numpy()
    by_conf = {}
    for s in swings:
        by_conf.setdefault(s["conf"], []).append(s)
    last_h = last_l = None
    h_br = l_br = False
    trend = "NEUTRA"
    trends, events = [], []
    for i in range(n):
        for s in by_conf.get(i, []):
            if s["tipo"] == "H":
                last_h, h_br = s, False
            else:
                last_l, l_br = s, False
        c = C[i]
        ev = None
        if last_h is not None and not h_br and c > last_h["preco"]:
            kind = "CHoCH" if trend == "BAIXA" else "BOS"
            ev = dict(idx=i, tipo=kind, dir="ALTA", nivel=last_h["preco"], origem=last_h["idx"])
            trend, h_br = "ALTA", True
        elif last_l is not None and not l_br and c < last_l["preco"]:
            kind = "CHoCH" if trend == "ALTA" else "BOS"
            ev = dict(idx=i, tipo=kind, dir="BAIXA", nivel=last_l["preco"], origem=last_l["idx"])
            trend, l_br = "BAIXA", True
        if ev:
            events.append(ev)
        trends.append(trend)
    return np.array(trends, dtype=object), events


# ------------------------------------------------------------
# 2. ORDER BLOCKS / BREAKERS (modulo 3)
# ------------------------------------------------------------
def find_order_blocks(df, events, atr, lookback=12):
    O, H, L, C = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    n = len(df)
    obs = []
    for ev in events:
        e, d = ev["idx"], ev["dir"]
        cand = [i for i in range(max(0, e - lookback), e)
                if (C[i] < O[i] if d == "ALTA" else C[i] > O[i])]
        if not cand:
            continue
        k = cand[-1]
        hi, lo = float(H[k]), float(L[k])
        a = atr[e]
        fa = abs(C[e] - C[k]) / a if np.isfinite(a) and a > 0 else np.nan
        forca = ("INDEFINIDA" if not np.isfinite(fa)
                 else "FORTE" if fa >= 1.5 else "MEDIA" if fa >= 0.8 else "FRACA")
        ob = dict(id=len(obs) + 1, idx=k, ev_idx=e,
                  tipo="BULL" if d == "ALTA" else "BEAR",
                  evento=ev["tipo"], hi=hi, lo=lo, forca=forca, forca_atr=fa,
                  first_touch=None, inv=None, brk_end=None, stars=0, motivos=[])
        bull = ob["tipo"] == "BULL"
        for j in range(e + 1, n):
            if ob["inv"] is None:
                if (bull and C[j] < lo) or (not bull and C[j] > hi):
                    ob["inv"] = j
                    continue
                if L[j] <= hi and H[j] >= lo and ob["first_touch"] is None:
                    ob["first_touch"] = j
            else:
                if (bull and C[j] > hi) or (not bull and C[j] < lo):
                    ob["brk_end"] = j
                    break
        obs.append(ob)
    return obs


def ob_state(ob, t):
    """(direcao, tipo) da zona no candle t, ou None se inativa."""
    if t <= ob["ev_idx"]:
        return None
    bull = ob["tipo"] == "BULL"
    if ob["inv"] is None or t < ob["inv"]:
        return ("ALTA" if bull else "BAIXA", "OB")
    if t > ob["inv"] and (ob["brk_end"] is None or t < ob["brk_end"]):
        return ("BAIXA" if bull else "ALTA", "BREAKER")
    return None


# ------------------------------------------------------------
# 3. FAIR VALUE GAPS (modulo 4)
# ------------------------------------------------------------
def find_fvgs(df, atr, min_atr=0.05):
    H, L, C = (df[c].to_numpy() for c in ("High", "Low", "Close"))
    n = len(df)
    out = []
    for i in range(2, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        if L[i] > H[i - 2]:
            tipo, lo, hi = "BULL", float(H[i - 2]), float(L[i])
        elif H[i] < L[i - 2]:
            tipo, lo, hi = "BEAR", float(H[i]), float(L[i - 2])
        else:
            continue
        fa = (hi - lo) / a
        if fa < min_atr:
            continue
        q = "FORTE" if fa >= 0.5 else "MEDIA" if fa >= 0.2 else "FRACA"
        f = dict(id=len(out) + 1, idx=i, start=i - 2, tipo=tipo, lo=lo, hi=hi,
                 forca_atr=fa, qual=q, first_touch=None, end=None, estado="ABERTO")
        for j in range(i + 1, n):
            if tipo == "BULL":
                if C[j] < lo:
                    f["end"], f["estado"] = j, "INVALIDADO"
                    break
                if L[j] <= lo:
                    f["end"], f["estado"] = j, "PREENCHIDO"
                    f["first_touch"] = f["first_touch"] or j
                    break
                if L[j] < hi and f["first_touch"] is None:
                    f["first_touch"], f["estado"] = j, "PARCIAL"
            else:
                if C[j] > hi:
                    f["end"], f["estado"] = j, "INVALIDADO"
                    break
                if H[j] >= hi:
                    f["end"], f["estado"] = j, "PREENCHIDO"
                    f["first_touch"] = f["first_touch"] or j
                    break
                if H[j] > lo and f["first_touch"] is None:
                    f["first_touch"], f["estado"] = j, "PARCIAL"
        out.append(f)
    return out


def fvg_alive(f, t):
    return t > f["idx"] and (f["end"] is None or t < f["end"])


# ------------------------------------------------------------
# 4. LIQUIDEZ E SWEEPS (modulo 5)
# ------------------------------------------------------------
def find_liquidity(df, swings, atr, tol_atr=0.20, min_touch=2, sweep_min_atr=0.05):
    H, L, C = (df[c].to_numpy() for c in ("High", "Low", "Close"))
    n = len(df)
    by_conf = {}
    for s in swings:
        by_conf.setdefault(s["conf"], []).append(s)
    pools, sweeps = [], []
    for i in range(n):
        a = atr[i]
        ok = np.isfinite(a) and a > 0
        if ok and i >= 30:
            for p in pools:
                if p["status"] != "DISPONIVEL" or i <= p["conf"]:
                    continue
                marg = max(a * sweep_min_atr, p["tol"] * 0.25)
                if p["tipo"] == "BSL" and H[i] > p["nivel"] + marg and C[i] < p["nivel"]:
                    d, ext, rej = "BAIXA", float(H[i]), max(0.0, H[i] - C[i])
                elif p["tipo"] == "SSL" and L[i] < p["nivel"] - marg and C[i] > p["nivel"]:
                    d, ext, rej = "ALTA", float(L[i]), max(0.0, C[i] - L[i])
                else:
                    continue
                fa = rej / a
                q = "FORTE" if fa >= 0.5 else "MODERADA" if fa >= 0.2 else "FRACA"
                sweeps.append(dict(id=len(sweeps) + 1, pool=p["id"], idx=i,
                                   tipo="SWEEP_" + p["tipo"], dir=d, nivel=p["nivel"],
                                   ext=ext, forca_atr=fa, qual=q))
                p["status"], p["sweep_idx"] = "VARREDO", i
        if not ok:
            continue
        for s in by_conf.get(i, []):
            tipo = "BSL" if s["tipo"] == "H" else "SSL"
            tol = a * tol_atr
            best, bd = None, float("inf")
            for p in pools:
                if p["tipo"] != tipo or p["status"] == "VARREDO":
                    continue
                d = abs(s["preco"] - p["nivel"])
                if d <= max(p["tol"], tol) and d < bd:
                    best, bd = p, d
            if best is None:
                pools.append(dict(id=len(pools) + 1, tipo=tipo, nivel=s["preco"],
                                  pts=[s["preco"]], toques=1, first_idx=s["idx"],
                                  conf=i, form_idx=None, tol=tol,
                                  status="EM_FORMACAO", sweep_idx=None))
            else:
                best["pts"].append(s["preco"])
                best["nivel"] = float(np.mean(best["pts"]))
                best["toques"] = len(best["pts"])
                best["conf"] = i
                best["tol"] = max(best["tol"], tol)
                if best["status"] == "EM_FORMACAO" and best["toques"] >= min_touch:
                    best["status"], best["form_idx"] = "DISPONIVEL", i
    return pools, sweeps


# ------------------------------------------------------------
# 5. QUALIDADE DO OB (criterios do PDF: CHoCH + FVG + liquidez)
# ------------------------------------------------------------
def enrich_obs(obs, fvgs, pools, atr):
    for ob in obs:
        a = atr[ob["ev_idx"]]
        a = a if np.isfinite(a) and a > 0 else (ob["hi"] - ob["lo"]) or 1.0
        stars, mot = 0, []
        if ob["evento"] == "CHoCH":
            stars += 1
            mot.append("causou CHoCH")
        d = "BULL" if ob["tipo"] == "BULL" else "BEAR"
        for f in fvgs:
            if f["tipo"] != d or not (ob["idx"] - 1 <= f["idx"] <= ob["ev_idx"] + 3):
                continue
            if zone_dist(f["lo"], f["hi"], (ob["lo"] + ob["hi"]) / 2) <= a:
                stars += 1
                mot.append("FVG adjacente")
                break
        for p in pools:
            if p["status"] == "EM_FORMACAO":
                continue
            if p["form_idx"] is not None and p["form_idx"] < ob["idx"] - 20:
                continue
            if zone_dist(ob["lo"], ob["hi"], p["nivel"]) <= 2 * a:
                stars += 1
                mot.append("liquidez proxima")
                break
        ob["stars"], ob["motivos"] = stars, mot


# ------------------------------------------------------------
# 6. CONFLUENCIA CAUSAL + GATILHOS (modulos 6 e 7)
# ------------------------------------------------------------
def evaluate(df, atr, trend, obs, fvgs, sweeps, p):
    O, H, L, C = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    V = df["Volume"].to_numpy(dtype=float)
    n = len(df)
    vol_rel = (df["Volume"] / df["Volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
               ).fillna(0).to_numpy()
    amp = np.maximum(H - L, 1e-9)
    pos = (C - L) / amp
    body = np.abs(C - O) / amp

    pts = {"ALTA": np.zeros(n), "BAIXA": np.zeros(n)}
    touch = {"ALTA": np.zeros(n, bool), "BAIXA": np.zeros(n, bool)}
    zone_t = {"ALTA": [None] * n, "BAIXA": [None] * n}
    sweep_rec = {"ALTA": np.zeros(n, bool), "BAIXA": np.zeros(n, bool)}

    for sw in sweeps:
        for t in range(sw["idx"], min(n, sw["idx"] + 4)):
            sweep_rec[sw["dir"]][t] = True

    for t in range(n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        close = C[t]
        sc = {"ALTA": 0.0, "BAIXA": 0.0}
        if trend[t] == "ALTA":
            sc["ALTA"] += 20
        elif trend[t] == "BAIXA":
            sc["BAIXA"] += 20

        best_ob = {"ALTA": 0.0, "BAIXA": 0.0}
        for ob in obs:
            st = ob_state(ob, t)
            if st is None:
                continue
            d, kind = st
            touched = L[t] <= ob["hi"] and H[t] >= ob["lo"]
            if touched:
                touch[d][t] = True
                lbl = ("Breaker" if kind == "BREAKER" else "OB") + ("↑" if d == "ALTA" else "↓")
                prev = zone_t[d][t]
                if prev is None or abs(close - (ob["lo"] + ob["hi"]) / 2) < prev[3]:
                    zone_t[d][t] = (ob["lo"], ob["hi"], lbl, abs(close - (ob["lo"] + ob["hi"]) / 2))
            dd = zone_dist(ob["lo"], ob["hi"], close) / a
            if dd > 1.0:
                continue
            fresh = kind == "BREAKER" or ob["first_touch"] is None or ob["first_touch"] >= t
            base = 20.0 if fresh else 12.0
            v = min(20.0, base * qf(ob["forca"]) * dist_factor(dd) * (1 + 0.1 * ob["stars"]))
            best_ob[d] = max(best_ob[d], v)
        sc["ALTA"] += best_ob["ALTA"]
        sc["BAIXA"] += best_ob["BAIXA"]

        best_fvg = {"ALTA": 0.0, "BAIXA": 0.0}
        for f in fvgs:
            if not fvg_alive(f, t):
                continue
            d = "ALTA" if f["tipo"] == "BULL" else "BAIXA"
            if L[t] <= f["hi"] and H[t] >= f["lo"]:
                touch[d][t] = True
                if zone_t[d][t] is None:
                    zone_t[d][t] = (f["lo"], f["hi"], "FVG" + ("↑" if d == "ALTA" else "↓"),
                                    abs(close - (f["lo"] + f["hi"]) / 2))
            dd = zone_dist(f["lo"], f["hi"], close) / a
            if dd > 1.0:
                continue
            base = 20.0 if (f["first_touch"] is None or f["first_touch"] >= t) else 14.0
            v = min(20.0, base * qf(f["qual"]) * dist_factor(dd))
            best_fvg[d] = max(best_fvg[d], v)
        sc["ALTA"] += best_fvg["ALTA"]
        sc["BAIXA"] += best_fvg["BAIXA"]

        best_sw = {"ALTA": 0.0, "BAIXA": 0.0}
        for sw in sweeps:
            age = t - sw["idx"]
            if age < 0 or age > 5:
                continue
            ft = 1.0 if age <= 1 else 0.85 if age <= 3 else 0.70
            fa = sw["forca_atr"]
            ff = 1.0 if fa >= 1.5 else 0.9 if fa >= 0.8 else 0.75 if fa > 0 else 0.8
            best_sw[sw["dir"]] = max(best_sw[sw["dir"]], 25 * ft * qf(sw["qual"]) * ff)
        sc["ALTA"] += best_sw["ALTA"]
        sc["BAIXA"] += best_sw["BAIXA"]

        if vol_rel[t] >= 1.2:
            if C[t] > O[t]:
                sc["ALTA"] += (15 if (body[t] >= .45 and pos[t] >= .70)
                               else 10 if (body[t] >= .30 and pos[t] >= .60)
                               else 5 if pos[t] >= .55 else 0)
            elif C[t] < O[t]:
                sc["BAIXA"] += (15 if (body[t] >= .45 and pos[t] <= .30)
                                else 10 if (body[t] >= .30 and pos[t] <= .40)
                                else 5 if pos[t] <= .45 else 0)
        pts["ALTA"][t] = min(100.0, sc["ALTA"])
        pts["BAIXA"][t] = min(100.0, sc["BAIXA"])

    # ---- gatilhos ----
    trig = [""] * n
    trig_tipo = [""] * n
    trig_zone = [None] * n
    for t in range(max(30, 1), n):
        if not np.isfinite(atr[t]) or atr[t] <= 0:
            continue
        for d in ("ALTA", "BAIXA"):
            opp = "BAIXA" if d == "ALTA" else "ALTA"
            if trend[t] != d:
                continue
            bull = d == "ALTA"
            candle_ok = C[t] > O[t] if bull else C[t] < O[t]
            confirm = (candle_ok
                       and (C[t] > H[t - 1] if bull else C[t] < L[t - 1])
                       and (pos[t] >= .65 if bull else pos[t] <= .35)
                       and body[t] >= .35)
            react = (candle_ok and touch[d][t] and body[t] >= .25
                     and (pos[t] >= .60 if bull else pos[t] <= .40))
            recent_touch = touch[d][max(0, t - 2):t + 1].any()
            sw_recent = sweep_rec[d][t]
            zone = None
            for k in range(t, max(-1, t - 3), -1):
                if zone_t[d][k] is not None:
                    zone = zone_t[d][k]
                    break
            diff_ok = pts[d][t] - pts[opp][t] >= p["diff_pts"]
            if confirm and (recent_touch or sw_recent) and pts[d][t] >= p["min_pts"] and diff_ok:
                trig[t], trig_tipo[t], trig_zone[t] = ("COMPRA" if bull else "VENDA"), "CONFIRMADO", zone
                break
            if react and pts[d][t] >= max(p["min_pts"] - 15, 25) and pts[d][t] > pts[opp][t]:
                trig[t], trig_tipo[t], trig_zone[t] = ("COMPRA" if bull else "VENDA"), "ANTECIPADO", zone
                break

    ev = pd.DataFrame({"pts_alta": pts["ALTA"], "pts_baixa": pts["BAIXA"],
                       "trend": trend, "trig": trig, "trig_tipo": trig_tipo,
                       "vol_rel": vol_rel}, index=df.index)
    return ev, trig_zone


# ------------------------------------------------------------
# 7. FIBONACCI E ALVOS
# ------------------------------------------------------------
def fib_analysis(df, atr, t, window=90, min_dist_atr=0.5, swings=None):
    H, L, C = (df[c].to_numpy() for c in ("High", "Low", "Close"))
    s = max(0, t - window + 1)
    lo_i = s + int(np.argmin(L[s:t + 1]))
    hi_i = s + int(np.argmax(H[s:t + 1]))
    lowp, highp = float(L[lo_i]), float(H[hi_i])
    R = highp - lowp
    if R <= 0:
        return None
    price = float(C[t])
    a = atr[t] if np.isfinite(atr[t]) and atr[t] > 0 else R * 0.02
    up = [(k, lowp + k * R) for k in FIB_LEVELS]
    dn = [(k, highp - k * R) for k in FIB_LEVELS]
    cu = sorted([x for x in up if x[1] > price + min_dist_atr * a], key=lambda x: x[1])
    cd = sorted([x for x in dn if x[1] < price - min_dist_atr * a], key=lambda x: -x[1])
    struct_up = struct_dn = None
    if swings:
        hs = [x["preco"] for x in swings if x["tipo"] == "H" and x["conf"] <= t and x["preco"] > price + min_dist_atr * a]
        ls = [x["preco"] for x in swings if x["tipo"] == "L" and x["conf"] <= t and x["preco"] < price - min_dist_atr * a]
        # topo/fundo estrutural mais proximo
        struct_up = min(hs) if hs else None
        struct_dn = max(ls) if ls else None
    return dict(lo_i=lo_i, hi_i=hi_i, low=lowp, high=highp, range=R,
                leg="ALTA" if lo_i < hi_i else "BAIXA", price=price,
                levels_up=up, levels_dn=dn,
                alvo_up=cu[:2], alvo_dn=cd[:2],
                struct_up=struct_up, struct_dn=struct_dn)


def build_plan(df, atr, t, direction, zone, fib, p, swings=None):
    O, H, L, C = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    n = len(df)
    a = atr[t]
    entry = float(C[t])
    long = direction == "COMPRA"
    buf = p["stop_buffer_atr"] * a
    if zone is not None:
        stop = (min(L[t], zone[0]) - buf) if long else (max(H[t], zone[1]) + buf)
    else:
        rec = slice(max(0, t - 2), t + 1)
        stop = (L[rec].min() - buf) if long else (H[rec].max() + buf)
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    alvos = (fib["alvo_up"] if long else fib["alvo_dn"]) if fib else []
    t1 = alvos[0] if len(alvos) > 0 else None
    t2 = alvos[1] if len(alvos) > 1 else None
    estr = (fib["struct_up"] if long else fib["struct_dn"]) if fib else None
    rr1 = abs(t1[1] - entry) / risk if t1 else None
    rr2 = abs(t2[1] - entry) / risk if t2 else None
    # situacao desde o gatilho (informativo, nao e backtest)
    status, end_idx = "EM ANDAMENTO", None
    for j in range(t + 1, n):
        hit_stop = L[j] <= stop if long else H[j] >= stop
        hit_t1 = (t1 is not None) and (H[j] >= t1[1] if long else L[j] <= t1[1])
        if hit_stop and hit_t1:
            status, end_idx = "STOP (ambíguo)", j
            break
        if hit_stop:
            status, end_idx = "STOP ATINGIDO", j
            break
        if hit_t1:
            status, end_idx = "ALVO 1 ATINGIDO", j
            for k in range(j, n):          # segue ate o alvo 2 (ou ate o stop)
                if t2 is not None and (H[k] >= t2[1] if long else L[k] <= t2[1]):
                    status, end_idx = "ALVO 2 ATINGIDO", k
                    break
                if (L[k] <= stop if long else H[k] >= stop) and k > j:
                    break
            break
    estado = ("ABERTO" if status == "EM ANDAMENTO"
              else "INVALIDADO" if status.startswith("STOP") else "ALVO ATINGIDO")
    return dict(entry=entry, stop=float(stop), risk=float(risk),
                risk_pct=float(risk / entry * 100),
                t1=t1, t2=t2, estrutural=estr, rr1=rr1, rr2=rr2, status=status,
                estado=estado, end_idx=end_idx)


# ------------------------------------------------------------
# 9. CAMINHO PREVISTO (cenarios a partir de hoje)
# ------------------------------------------------------------
def forecast_paths(df, atr, trend, ev, sr, fib, triggers, proj_days=30, speed_atr=0.25, proj=None,
                   rotulo="SMC (estrutura + pontos)"):
    """Dois cenarios (principal e alternativo) ligando os proximos niveis SMC/Fib.
    Nao e previsao estatistica: e o roteiro de niveis que o preco visitaria se o
    vies atual se confirmar. Velocidade = speed_atr * ATR por candle."""
    n = len(df)
    price = float(df["Close"].iloc[-1])
    a = atr[-1] if np.isfinite(atr[-1]) and atr[-1] > 0 else price * 0.02
    x0 = df.index[-1]
    cal = 1.0 if (n < 2 or (df.index[-1] - df.index[-2]).days < 5) else 7.0
    cand_cal = cal * (7 / 5 if cal == 1.0 else 1.0)       # candle -> dias corridos

    ativos = sorted([t for t in triggers if t["estado"] == "ABERTO"], key=lambda t: -t["idx"])
    score = float(ev["pts_alta"].iloc[-1] - ev["pts_baixa"].iloc[-1])
    score += 15 if trend[-1] == "ALTA" else -15 if trend[-1] == "BAIXA" else 0

    # votacao entre as fontes (cada uma +1 alta / -1 baixa / 0 neutra)
    votos = []
    votos.append((rotulo, 1 if score > 0 else -1 if score < 0 else 0, 1))
    if ativos:
        votos.append((f"Gatilho aberto ({ativos[0]['dir'].lower()})", 1 if ativos[0]["dir"] == "COMPRA" else -1, 2))
    if proj:
        m82 = proj.get("M82")
        if m82 is not None and len(m82):
            pa = float(m82["Probabilidade_Alta"].iloc[-1])
            votos.append((f"Motor 8.2 ({m82['Classificacao'].iloc[0]}, P(alta) {pa:.0f}%)",
                          1 if pa > 52 else -1 if pa < 48 else 0, 1))
        d83 = proj.get("M83_atual") or {}
        sg = d83.get("Sinal")
        votos.append((f"Motor 8.3 ({sg or 'sem dados'})", 1 if sg == "COMPRA" else -1 if sg == "VENDA" else 0, 1))
    tally = sum(v * w for _, v, w in votos)
    if tally == 0:
        tally = 1 if score > 0 else -1
    main = "ALTA" if tally > 0 else "BAIXA"
    motivo = "; ".join(f"{n}: {'alta' if v > 0 else 'baixa' if v < 0 else 'neutro'}" for n, v, _ in votos)

    def niveis(direcao):
        pr = []
        if direcao == "ALTA":
            pr += [l["preco"] for l in sr if l["lado"] == "R"]
            if fib:
                pr += [v for _, v in fib["alvo_up"]]
            for t in ativos:
                if t["dir"] == "COMPRA":
                    pr += [x[1] for x in (t["t1"], t["t2"]) if x]
            pr = sorted(p for p in pr if p > price + 0.3 * a)
        else:
            pr += [l["preco"] for l in sr if l["lado"] == "S"]
            if fib:
                pr += [v for _, v in fib["alvo_dn"]]
            for t in ativos:
                if t["dir"] == "VENDA":
                    pr += [x[1] for x in (t["t1"], t["t2"]) if x]
            pr = sorted((p for p in pr if p < price - 0.3 * a), reverse=True)
        out = []
        for p in pr:
            if not out or abs(p - out[-1]) > 0.3 * a:
                out.append(p)
        return out[:4]

    def util(d):
        """Em serie diaria, joga fim de semana para a segunda-feira (o grafico oculta sabado/domingo
        e descartaria o ponto, deixando a linha do cenario incompleta)."""
        d = pd.Timestamp(d).normalize()
        return d + pd.offsets.BDay(0) if cal == 1.0 else d

    def trilha(direcao):
        pts, cur, dias = [(x0, price)], price, 0.0
        for lv in niveis(direcao):
            d = abs(lv - cur) / (speed_atr * a) * cand_cal
            if dias + d > proj_days:
                frac = (proj_days - dias) / d if d > 0 else 0
                pts.append((util(x0 + pd.Timedelta(days=proj_days)), cur + (lv - cur) * frac))
                return pts
            dias += d
            cur = lv
            pts.append((util(x0 + pd.Timedelta(days=dias)), lv))
        return pts

    alt = "BAIXA" if main == "ALTA" else "ALTA"
    return dict(main=dict(dir=main, pts=trilha(main), motivo=motivo),
                alt=dict(dir=alt, pts=trilha(alt)), score=score,
                ativos=len(ativos), votos=votos, saldo=tally)


# ------------------------------------------------------------
# 8. SUPORTES E RESISTENCIAS PROJETADOS (baseado em SMC)
# ------------------------------------------------------------
def sr_levels(df, atr, obs, fvgs, pools, swings, fib, p):
    n = len(df)
    t = n - 1
    price = float(df["Close"].iloc[-1])
    a = atr[t] if np.isfinite(atr[t]) and atr[t] > 0 else price * 0.02
    cands = []

    for ob in obs:
        st = ob_state(ob, t)
        if st is None:
            continue
        d, kind = st
        name = ("Breaker" if kind == "BREAKER" else "OB") + ("↑" if d == "ALTA" else "↓")
        peso = 3 + (0.5 * ob["stars"])
        if ob["hi"] <= price:
            cands.append((ob["hi"], peso, name, "S"))
        elif ob["lo"] >= price:
            cands.append((ob["lo"], peso, name, "R"))
    for f in fvgs:
        if not fvg_alive(f, t):
            continue
        name = "FVG" + ("↑" if f["tipo"] == "BULL" else "↓")
        if f["hi"] <= price:
            cands.append((f["hi"], 2, name, "S"))
        elif f["lo"] >= price:
            cands.append((f["lo"], 2, name, "R"))
    for pl in pools:
        if pl["status"] != "DISPONIVEL":
            continue
        if pl["nivel"] < price:
            cands.append((pl["nivel"], 3, f"SSL({pl['toques']})", "S"))
        else:
            cands.append((pl["nivel"], 3, f"BSL({pl['toques']})", "R"))
    sh = [s for s in swings if s["tipo"] == "H" and s["conf"] <= t and s["preco"] > price]
    sl = [s for s in swings if s["tipo"] == "L" and s["conf"] <= t and s["preco"] < price]
    if sh:
        s = min(sh, key=lambda x: x["preco"] - price)
        cands.append((s["preco"], 1.5, "Topo", "R"))
    if sl:
        s = min(sl, key=lambda x: price - x["preco"])
        cands.append((s["preco"], 1.5, "Fundo", "S"))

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
            nomes = sorted({x[2] for x in g})
            fibc = False
            if fib:
                allv = [v for _, v in fib["levels_up"]] + [v for _, v in fib["levels_dn"]]
                fibc = any(abs(v - pr) <= 0.3 * a for v in allv)
                if fibc:
                    peso += 1
            merged.append(dict(lado=lado, preco=pr, peso=peso,
                               nome=" + ".join(nomes) + (" +Fib" if fibc else ""),
                               dist_atr=abs(pr - price) / a, n=len(g)))
        merged.sort(key=lambda m: -m["peso"] / (1 + m["dist_atr"]))
        top = merged[:p["sr_count"]]
        top.sort(key=lambda m: m["dist_atr"])
        for i, m in enumerate(top, 1):
            m["rot"] = f"{lado}{i}"
        out += top
    return out


# ------------------------------------------------------------
# PIPELINE
# ------------------------------------------------------------
def analyze(df: pd.DataFrame, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    if p.get("metodo") == "bascka":
        import smc_bascka
        return smc_bascka.analyze(df, p)
    if p.get("metodo") == "tecnica":
        import smc_tecnico
        return smc_tecnico.analyze(df, p)
    df = clean_ohlcv(df)
    if len(df) < 80:
        raise ValueError("Histórico insuficiente (mínimo 80 candles).")
    atr_s = calc_atr(df, p["atr_period"])
    atr = atr_s.to_numpy()
    n = len(df)

    swings = find_swings(df, p["swing_left"], p["swing_right"])
    trend, events = market_structure(df, swings)
    obs = find_order_blocks(df, events, atr, p["ob_lookback"])
    fvgs = find_fvgs(df, atr, p["fvg_min_atr"])
    pools, sweeps = find_liquidity(df, swings, atr, p["liq_tol_atr"])
    enrich_obs(obs, fvgs, pools, atr)
    ev, trig_zone = evaluate(df, atr, trend, obs, fvgs, sweeps, p)

    triggers = []
    for t in np.flatnonzero(ev["trig"].to_numpy() != ""):
        t = int(t)
        fib_t = fib_analysis(df, atr, t, p["fib_window"], p["min_dist_target_atr"], swings)
        plan = build_plan(df, atr, t, ev["trig"].iloc[t], trig_zone[t], fib_t, p, swings)
        if plan is None:
            continue
        triggers.append(dict(
            idx=t, data=df.index[t], dir=ev["trig"].iloc[t], tipo=ev["trig_tipo"].iloc[t],
            ago=n - 1 - t, zona=(trig_zone[t][2] if trig_zone[t] else "Sweep de liquidez"),
            zona_lo=(trig_zone[t][0] if trig_zone[t] else None),
            zona_hi=(trig_zone[t][1] if trig_zone[t] else None),
            pts=float(ev["pts_alta"].iloc[t] if ev["trig"].iloc[t] == "COMPRA" else ev["pts_baixa"].iloc[t]),
            **plan))

    fib = fib_analysis(df, atr, n - 1, p["fib_window"], p["min_dist_target_atr"], swings)
    sr = sr_levels(df, atr, obs, fvgs, pools, swings, fib, p)

    proj, proj_err = None, None
    if len(df) >= 151 and not p.get("skip_proj"):
        try:
            import smc_projection as sp
            proj = sp.projetar_tudo(df, float(ev["pts_alta"].iloc[-1]), float(ev["pts_baixa"].iloc[-1]))
        except Exception as ex:           # projecao e complementar: nao derruba a analise SMC
            proj_err = f"{type(ex).__name__}: {ex}"
    else:
        proj_err = "Projeção estatística (módulos 8.x) exige ao menos 151 candles."
    fc = forecast_paths(df, atr, trend, ev, sr, fib, triggers, p.get("proj_days", 30), proj=proj)

    return dict(df=df, atr=atr, params=p, swings=swings, trend=trend, events=events,
                obs=obs, fvgs=fvgs, pools=pools, sweeps=sweeps, ev=ev,
                triggers=triggers, fib=fib, sr=sr, forecast=fc, proj=proj, proj_err=proj_err)

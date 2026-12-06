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


PADRAO = dict(mm_periodos=PERIODOS, rsi_n=14, rsi_sobrev=30, rsi_sobrec=70, rsi_c_lo=45, rsi_c_hi=75,
              macd_r=12, macd_l=26, macd_s=9, filtro_mm="MM50 (padrão)")
FILTROS = ["MM50 (padrão)", "MM200", "Nenhum"]


def _mm(s: pd.Series, n: int, tipo: str, i: int = 3) -> pd.Series:
    exp = tipo.startswith("Exponencial") or (tipo.startswith("Misto") and i <= 1)
    if exp:
        return s.ewm(span=n, adjust=False, min_periods=n).mean()
    return s.rolling(n, min_periods=n).mean()


def indicadores(df: pd.DataFrame, tipo: str = TIPOS_MM[0], per=PERIODOS, rsi_n: int = RSI_N,
                macd_r: int = MACD_RAPIDA, macd_l: int = MACD_LENTA, macd_s: int = MACD_SINAL) -> dict:
    c = df["Close"]
    ma = {int(n): _mm(c, int(n), tipo, i) for i, n in enumerate(per)}
    ema_f = c.ewm(span=macd_r, adjust=False).mean()
    ema_s = c.ewm(span=macd_l, adjust=False).mean()
    macd = ema_f - ema_s
    sig = macd.ewm(span=macd_s, adjust=False).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / rsi_n, adjust=False, min_periods=rsi_n).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / rsi_n, adjust=False, min_periods=rsi_n).mean()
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
    p = {**eng.DEFAULT_PARAMS, **PADRAO, **(params or {})}
    per = tuple(int(x) for x in p["mm_periodos"])
    P1, P2, P3, P4 = per
    sobrev, sobrec = float(p["rsi_sobrev"]), float(p["rsi_sobrec"])
    c_lo, c_hi = float(p["rsi_c_lo"]), float(p["rsi_c_hi"])
    v_lo, v_hi = 100 - c_hi, 100 - c_lo
    df = eng.clean_ohlcv(df)
    if len(df) < 80:
        raise ValueError("Histórico insuficiente (mínimo 80 candles).")
    n = len(df)
    atr = eng.calc_atr(df, p["atr_period"]).to_numpy()
    O, H, L, C = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    ind = indicadores(df, p.get("ma_tipo", TIPOS_MM[0]), per, int(p["rsi_n"]), int(p["macd_r"]), int(p["macd_l"]), int(p["macd_s"]))
    m9, m21, m50, m200 = (ind["ma"][k].to_numpy() for k in per)
    macd, sig, hist, rsi = (ind[k].to_numpy() for k in ("macd", "sig", "hist", "rsi"))
    gt = lambda a, b: np.where(np.isfinite(a) & np.isfinite(b), a > b, False)
    lt = lambda a, b: np.where(np.isfinite(a) & np.isfinite(b), a < b, False)

    x_ma_up, x_ma_dn = _cross_up(m9, m21), _cross_dn(m9, m21)
    x_mc_up, x_mc_dn = _cross_up(macd, sig), _cross_dn(macd, sig)
    r50_up, r50_dn = _cross_up(rsi, np.full(n, 50.0)), _cross_dn(rsi, np.full(n, 50.0))
    r30_up, r70_dn = _cross_up(rsi, np.full(n, sobrev)), _cross_dn(rsi, np.full(n, sobrec))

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
            s += 10 * gt(rsi, np.full(n, 50.0)) + 5 * ((rsi > 50) & (rsi <= sobrec)) + 10 * rc["r_up"]
            s += 15 * rc["ma_up"] + 10 * rc["mc_up"]
            s += 5 * ((C > O) & (vol_rel >= 1.2))
            s -= 10 * (np.nan_to_num(rsi, nan=50) > sobrec + 5)
        else:
            s += 10 * lt(m9, m21) + 10 * lt(m21, m50) + 10 * lt(m50, m200) + 10 * lt(C, m200) + 5 * lt(C, m21)
            s += 10 * lt(macd, sig) + 5 * lt(hist, hist_prev) + 10 * lt(macd, np.zeros(n))
            s += 10 * lt(rsi, np.full(n, 50.0)) + 5 * ((rsi < 50) & (rsi >= sobrev)) + 10 * rc["r_dn"]
            s += 15 * rc["ma_dn"] + 10 * rc["mc_dn"]
            s += 5 * ((C < O) & (vol_rel >= 1.2))
            s -= 10 * (np.nan_to_num(rsi, nan=50) < sobrev - 5)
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
            fm = p["filtro_mm"]
            ref = m200[t] if fm == "MM200" else m50[t]
            ref = ref if np.isfinite(ref) else m21[t]
            lado_ok = True if fm == "Nenhum" else ((C[t] > ref) if bull else (C[t] < ref))
            macd_ok = (macd[t] > sig[t]) if bull else (macd[t] < sig[t])
            ma_ok = (m9[t] > m21[t]) if bull else (m9[t] < m21[t])
            rsi_ok = np.isfinite(rsi[t]) and ((c_lo <= rsi[t] <= c_hi) if bull else (v_lo <= rsi[t] <= v_hi))
            candle_ok = C[t] > O[t] if bull else C[t] < O[t]
            nomes = [x for x, f in ((f"Cruz. MM{P1}/{P2}", ev_ma), ("Cruz. MACD", ev_mc), (f"RSI {int(sobrev)}/50" if bull else f"RSI {int(sobrec)}/50", ev_r)) if f]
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
    for nome, up_, dn_ in ((f"MM{P1}/{P2}", x_ma_up, x_ma_dn), ("MACD", x_mc_up, x_mc_dn)):
        for i in np.flatnonzero(up_):
            cruz.append(dict(idx=int(i), nome=nome, dir="ALTA"))
        for i in np.flatnonzero(dn_):
            cruz.append(dict(idx=int(i), nome=nome, dir="BAIXA"))

    return dict(df=df, atr=atr, params=p, swings=swings, trend=trend, events=[], obs=[], fvgs=[],
                pools=[], sweeps=[], ev=ev, triggers=triggers, fib=fib, sr=sr, forecast=fc,
                proj=proj, proj_err=proj_err, ind=ind, cruzamentos=cruz, metodo="tecnica")


def sr_levels(df, atr, ind, swings, fib, p, extra=()):
    n = len(df)
    price = float(df["Close"].iloc[-1])
    a = atr[-1] if np.isfinite(atr[-1]) and atr[-1] > 0 else price * 0.02
    pesos = (1.5, 2.5, 3.5, 4.5)
    cands = []
    for i, (k, s) in enumerate(ind["ma"].items()):
        v = s.iloc[-1]
        if np.isfinite(v):
            cands.append((float(v), pesos[i], f"MM{k}", "S" if v <= price else "R"))
    cands += list(extra)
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

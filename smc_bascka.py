# ============================================================
# BASCKA EMA 34 PRO + SMC (v2.1 / modulo 15) - conversao do Pine Script v6
# Mesmo formato de saida do smc_engine.analyze(); calcula candle a candle,
# como o Pine (estado persistente: var / :=). Sinais no fechamento do candle.
# ============================================================
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import smc_engine as eng

MINTICK = 0.01

PADRAO = dict(
    bk_ema=34, bk_ang_n=5, bk_atr=14, bk_lim_alta=30.0, bk_lim_baixa=15.0,
    bk_ema200=200, bk_ema200_n=20, bk_filtro_tend=True,
    bk_filtro_adx=False, bk_di=14, bk_adx_s=14, bk_adx_min=20.0, bk_adx_forte=25.0,
    bk_pivot=3, bk_fvg_val=30, bk_filtro_ema=True, bk_reteste=True, bk_val_estr=30,
    bk_buf=0.20, bk_m1=1.0, bk_m2=1.5, bk_max_stop=1.50,
    bk_hor=20, bk_faixa=0.65, bk_p_ema=45.0, bk_p_estr=30.0, bk_p_sweep=15.0, bk_p_fvg=10.0,
)


# ---------- indicadores no padrao do Pine ----------
def ema_pine(x, n):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    out[n - 1] = np.mean(x[:n])
    a = 2.0 / (n + 1)
    for i in range(n, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def rma_pine(x, n):
    """ta.rma: semente = media simples dos n primeiros valores validos consecutivos."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    start = None
    for i in range(n - 1, len(x)):
        if ok[i - n + 1:i + 1].all():
            start = i
            break
    if start is None:
        return out
    out[start] = np.mean(x[start - n + 1:start + 1])
    for i in range(start + 1, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n if ok[i] else np.nan
    return out


def true_range(H, L, C):
    tr = H - L
    tr[1:] = np.maximum.reduce([H[1:] - L[1:], np.abs(H[1:] - C[:-1]), np.abs(L[1:] - C[:-1])])
    return tr


def dmi(H, L, C, di_n, adx_n):
    n = len(H)
    up = np.r_[np.nan, np.diff(H)]
    dn = np.r_[np.nan, -np.diff(L)]
    plus = np.where(np.isfinite(up) & (up > dn) & (up > 0), up, 0.0)
    minus = np.where(np.isfinite(dn) & (dn > up) & (dn > 0), dn, 0.0)
    plus[0] = minus[0] = np.nan
    tr = rma_pine(true_range(H, L, C), di_n)
    dip = 100 * rma_pine(plus, di_n) / tr
    dim = 100 * rma_pine(minus, di_n) / tr
    s = dip + dim
    s = np.where(s == 0, 1.0, s)
    adx = 100 * rma_pine(np.abs(dip - dim) / s, adx_n)
    return dip, dim, adx


def pivots(H, L, k):
    n = len(H)
    ph, pl = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(2 * k, n):
        c = i - k
        if H[c] > H[c - k:c].max() and H[c] > H[c + 1:i + 1].max():
            ph[i] = H[c]
        if L[c] < L[c - k:c].min() and L[c] < L[c + 1:i + 1].min():
            pl[i] = L[c]
    return ph, pl


def _ok(*v):
    return all(x is not None and np.isfinite(x) for x in v)


def analyze(df: pd.DataFrame, params: dict | None = None) -> dict:
    p = {**eng.DEFAULT_PARAMS, **PADRAO, **(params or {})}
    df = eng.clean_ohlcv(df)
    n = len(df)
    if n < 80:
        raise ValueError("Histórico insuficiente (mínimo 80 candles).")
    O, H, L, C = (df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
    ema_n, ang_n = int(p["bk_ema"]), int(p["bk_ang_n"])
    emaMin, emaClose, emaMax = ema_pine(L, ema_n), ema_pine(C, ema_n), ema_pine(H, ema_n)
    ema200 = ema_pine(C, int(p["bk_ema200"]))
    atr = rma_pine(true_range(H, L, C), int(p["bk_atr"]))
    diP, diM, adx = dmi(H, L, C, int(p["bk_di"]), int(p["bk_adx_s"]))
    pH, pL = pivots(H, L, int(p["bk_pivot"]))
    piv = int(p["bk_pivot"])
    lim_a, lim_b = float(p["bk_lim_alta"]), float(p["bk_lim_baixa"])

    def ang(m):
        out = np.full(n, np.nan)
        for i in range(ang_n, n):
            if _ok(m[i], m[i - ang_n], atr[i]) and atr[i] > 0:
                out[i] = math.degrees(math.atan((m[i] - m[i - ang_n]) / atr[i]))
        return out

    aMin, aClose, aMax = ang(emaMin), ang(emaClose), ang(emaMax)

    # ---- estado persistente (var) ----
    topo = fundo = np.nan
    barra_topo = barra_fundo = None
    top_at = top_ant = fun_at = fun_ant = np.nan
    dir_av = 0
    sw_topo = sw_fundo = np.nan
    ext_alta = ext_baixa = np.nan
    b_sw_alta = b_sw_baixa = None
    ag_alta = ag_baixa = False
    dir_estr = 0
    bull_fvg = None            # (topo, fundo, barra)
    bear_fvg = None
    ag_fvg_a = ag_fvg_b = False
    b_fvg_a = b_fvg_b = None
    em_op, dir_op = False, 0
    trade = None
    trades, sweeps, events, fvgs = [], [], [], []
    ult_tipo_conf = {"ALTA": "BOS", "BAIXA": "BOS"}
    ult_sweep_tipo = {"ALTA": "", "BAIXA": ""}

    trend = np.array(["NEUTRO"] * n, dtype=object)
    pts_a, pts_b = np.zeros(n), np.zeros(n)
    score_arr = np.zeros(n)
    dir_estr_arr = np.zeros(n, int)
    ag_arr = np.zeros(n, int)

    w = [float(p["bk_p_ema"]), float(p["bk_p_estr"]), float(p["bk_p_sweep"]), float(p["bk_p_fvg"])]
    soma_w = sum(w)
    n200, nsl = int(p["bk_ema200_n"]), ang_n
    max_ret, val_estr = int(p["bk_fvg_val"]), int(p["bk_val_estr"])

    for i in range(n):
        # modulo 4: pivots / estrutura avancada
        if np.isfinite(pH[i]):
            topo, barra_topo = pH[i], i - piv
            top_ant, top_at = top_at, pH[i]
        if np.isfinite(pL[i]):
            fundo, barra_fundo = pL[i], i - piv
            fun_ant, fun_at = fun_at, pL[i]
        if _ok(top_at, top_ant, fun_at, fun_ant):
            if top_at > top_ant and fun_at > fun_ant:
                dir_av = 1
            elif top_at < top_ant and fun_at < fun_ant:
                dir_av = -1

        # modulo 14: tendencia principal
        e200_up = i >= n200 and _ok(ema200[i], ema200[i - n200]) and ema200[i] > ema200[i - n200]
        e200_dn = i >= n200 and _ok(ema200[i], ema200[i - n200]) and ema200[i] < ema200[i - n200]
        e34_up = i >= nsl and _ok(emaClose[i], emaClose[i - nsl]) and emaClose[i] > emaClose[i - nsl]
        e34_dn = i >= nsl and _ok(emaClose[i], emaClose[i - nsl]) and emaClose[i] < emaClose[i - nsl]
        tp_alta = _ok(ema200[i]) and C[i] > ema200[i] and e200_up and e34_up
        tp_baixa = _ok(ema200[i]) and C[i] < ema200[i] and e200_dn and e34_dn
        trend[i] = "ALTA" if tp_alta else "BAIXA" if tp_baixa else "NEUTRO"

        t_alta = _ok(aMin[i], aMax[i], aClose[i]) and aMin[i] > 0 and aMax[i] > 0 and aClose[i] >= lim_a
        t_baixa = _ok(aMin[i], aMax[i], aClose[i]) and aMin[i] < 0 and aMax[i] < 0 and aClose[i] <= -lim_b

        # modulo 15: ADX
        adx_ok = (not p["bk_filtro_adx"]) or (np.isfinite(adx[i]) and adx[i] >= float(p["bk_adx_min"]))

        a = atr[i]
        # modulo 5: sweep
        sweep_bsl = _ok(topo) and H[i] > topo and C[i] < topo and (not np.isfinite(sw_topo) or sw_topo != topo)
        sweep_ssl = _ok(fundo) and L[i] < fundo and C[i] > fundo and (not np.isfinite(sw_fundo) or sw_fundo != fundo)
        if sweep_bsl:
            sweeps.append(dict(idx=i, dir="BAIXA", ext=float(H[i]), nivel=float(topo),
                               qual="MEDIA", forca_atr=(float(H[i] - topo) / a if _ok(a) and a > 0 else 0.0)))
            sw_topo, ext_baixa, b_sw_baixa, ag_baixa, ag_alta = topo, H[i], i, True, False
        if sweep_ssl:
            sweeps.append(dict(idx=i, dir="ALTA", ext=float(L[i]), nivel=float(fundo),
                               qual="MEDIA", forca_atr=(float(fundo - L[i]) / a if _ok(a) and a > 0 else 0.0)))
            sw_fundo, ext_alta, b_sw_alta, ag_alta, ag_baixa = fundo, L[i], i, True, False

        # modulo 6: BOS / CHoCH
        conf_a = conf_b = False
        rompeu_topo = _ok(topo) and i > 0 and C[i] > topo and C[i - 1] <= topo
        rompeu_fundo = _ok(fundo) and i > 0 and C[i] < fundo and C[i - 1] >= fundo
        if rompeu_topo:
            tipo = "CHoCH" if dir_estr == -1 else "BOS"
            events.append(dict(idx=i, tipo=tipo, dir="ALTA", nivel=float(topo), origem=int(barra_topo)))
            dir_estr = 1
            if ag_alta and b_sw_alta is not None and i > b_sw_alta:
                conf_a, ag_alta = True, False
                ult_tipo_conf["ALTA"] = tipo
        if rompeu_fundo:
            tipo = "CHoCH" if dir_estr == 1 else "BOS"
            events.append(dict(idx=i, tipo=tipo, dir="BAIXA", nivel=float(fundo), origem=int(barra_fundo)))
            dir_estr = -1
            if ag_baixa and b_sw_baixa is not None and i > b_sw_baixa:
                conf_b, ag_baixa = True, False
                ult_tipo_conf["BAIXA"] = tipo

        # modulo 7: FVG
        if i >= 2 and L[i] > H[i - 2]:
            bull_fvg = (L[i], H[i - 2], i)
            fvgs.append(dict(id=len(fvgs) + 1, idx=i, start=i - 2, tipo="BULL", lo=float(H[i - 2]), hi=float(L[i]),
                             forca_atr=((L[i] - H[i - 2]) / a if _ok(a) and a > 0 else 0.0), qual="MEDIA",
                             first_touch=None, end=min(n, i + max_ret), estado="ABERTO"))
        if i >= 2 and H[i] < L[i - 2]:
            bear_fvg = (L[i - 2], H[i], i)
            fvgs.append(dict(id=len(fvgs) + 1, idx=i, start=i - 2, tipo="BEAR", lo=float(H[i]), hi=float(L[i - 2]),
                             forca_atr=((L[i - 2] - H[i]) / a if _ok(a) and a > 0 else 0.0), qual="MEDIA",
                             first_touch=None, end=min(n, i + max_ret), estado="ABERTO"))

        # modulo 8: confluencia e entradas
        if conf_a:
            ag_fvg_a, ag_fvg_b, b_fvg_a = True, False, i
        if conf_b:
            ag_fvg_b, ag_fvg_a, b_fvg_b = True, False, i
        if ag_fvg_a and i - b_fvg_a > val_estr:
            ag_fvg_a = False
        if ag_fvg_b and i - b_fvg_b > val_estr:
            ag_fvg_b = False

        f_ema_c = (not p["bk_filtro_ema"]) or (t_alta and _ok(emaClose[i]) and C[i] > emaClose[i])
        f_ema_v = (not p["bk_filtro_ema"]) or (t_baixa and _ok(emaClose[i]) and C[i] < emaClose[i])
        f_tend_c = (not p["bk_filtro_tend"]) or (tp_alta and dir_av != -1)
        f_tend_v = (not p["bk_filtro_tend"]) or (tp_baixa and dir_av != 1)
        f_c, f_v = f_ema_c and f_tend_c and adx_ok, f_ema_v and f_tend_v and adx_ok

        ret_a = (bull_fvg is not None and i > bull_fvg[2] and i - bull_fvg[2] <= max_ret
                 and L[i] <= bull_fvg[0] and H[i] >= bull_fvg[1] and C[i] > bull_fvg[1])
        ret_b = (bear_fvg is not None and i > bear_fvg[2] and i - bear_fvg[2] <= max_ret
                 and H[i] >= bear_fvg[1] and L[i] <= bear_fvg[0] and C[i] < bear_fvg[0])
        cond_c = ag_fvg_a and ((not p["bk_reteste"]) or ret_a) and f_c
        cond_v = ag_fvg_b and ((not p["bk_reteste"]) or ret_b) and f_v

        buf, mx = float(p["bk_buf"]), float(p["bk_max_stop"])
        risco_c = (C[i] - (ext_alta - a * buf)) if _ok(ext_alta, a) else np.nan
        risco_v = ((ext_baixa + a * buf) - C[i]) if _ok(ext_baixa, a) else np.nan
        ok_c = _ok(a, risco_c) and MINTICK < risco_c <= a * mx
        ok_v = _ok(a, risco_v) and MINTICK < risco_v <= a * mx
        ent_c = (not em_op) and cond_c and ok_c and C[i] > ext_alta - a * 0.01
        ent_v = (not em_op) and cond_v and ok_v and C[i] < ext_baixa + a * 0.01

        # modulo 9: entradas
        def abrir(direcao, risco, stop, fvg):
            nonlocal em_op, dir_op, trade
            ent = C[i]
            sgn = 1 if direcao == "COMPRA" else -1
            trade = dict(idx=i, dir=direcao, entry=float(ent), stop=float(stop), risk=float(risco),
                         alvo1=float(ent + sgn * risco * float(p["bk_m1"])),
                         alvo2=float(ent + sgn * risco * float(p["bk_m2"])),
                         tp1_idx=None, end_idx=None, saida=None, fvg=fvg, atr=float(a),
                         zona=("Sweep SSL → " if direcao == "COMPRA" else "Sweep BSL → ")
                              + ult_tipo_conf["ALTA" if direcao == "COMPRA" else "BAIXA"]
                              + (" → reteste FVG" if p["bk_reteste"] else " → FVG"))
            trades.append(trade)
            em_op, dir_op = True, sgn

        if ent_c and risco_c > MINTICK:
            abrir("COMPRA", risco_c, ext_alta - a * buf, bull_fvg)
            ag_fvg_a = False
        if ent_v and risco_v > MINTICK:
            abrir("VENDA", risco_v, ext_baixa + a * buf, bear_fvg)
            ag_fvg_b = False

        if em_op and trade is not None and i > trade["idx"]:
            if dir_op == 1:
                if L[i] <= trade["stop"]:
                    trade["saida"], trade["end_idx"], em_op = "STOP", i, False
                elif H[i] >= trade["alvo2"]:
                    trade["saida"], trade["end_idx"], em_op = "TP2", i, False
                elif H[i] >= trade["alvo1"] and trade["tp1_idx"] is None:
                    trade["tp1_idx"] = i
            else:
                if H[i] >= trade["stop"]:
                    trade["saida"], trade["end_idx"], em_op = "STOP", i, False
                elif L[i] <= trade["alvo2"]:
                    trade["saida"], trade["end_idx"], em_op = "TP2", i, False
                elif L[i] <= trade["alvo1"] and trade["tp1_idx"] is None:
                    trade["tp1_idx"] = i
            if not em_op:
                dir_op = 0

        # modulo 12: pontuacao do cenario (por candle)
        c_ema = max(-1.0, min(1.0, (aClose[i] if np.isfinite(aClose[i]) else 0.0) / 45.0))
        c_sw = 1.0 if ag_alta else -1.0 if ag_baixa else 0.0
        fva = bull_fvg is not None and i - bull_fvg[2] <= max_ret
        fvb = bear_fvg is not None and i - bear_fvg[2] <= max_ret
        c_fvg = 1.0 if (fva and C[i] > bull_fvg[1]) else -1.0 if (fvb and C[i] < bear_fvg[0]) else 0.0
        bruta = (c_ema * w[0] + dir_estr * w[1] + c_sw * w[2] + c_fvg * w[3]) / soma_w if soma_w > 0 else 0.0
        sc = max(-1.0, min(1.0, bruta))
        score_arr[i] = sc
        pts_a[i], pts_b[i] = max(0.0, sc) * 100, max(0.0, -sc) * 100
        dir_estr_arr[i] = dir_estr
        ag_arr[i] = 1 if ag_alta else -1 if ag_baixa else 0

    # ---------- pacote no formato do app ----------
    ev = pd.DataFrame({"pts_alta": pts_a, "pts_baixa": pts_b, "trend": trend, "trig": [""] * n,
                       "trig_tipo": [""] * n,
                       "vol_rel": (df["Volume"] / df["Volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
                                   ).fillna(0).to_numpy()}, index=df.index)
    swings = eng.find_swings(df, piv, piv)

    triggers = []
    for tr in trades:
        t = tr["idx"]
        sgn = 1 if tr["dir"] == "COMPRA" else -1
        fvg = tr["fvg"]
        if tr["saida"] == "STOP":
            status = "STOP APÓS TP1" if tr["tp1_idx"] is not None else "STOP ATINGIDO"
            estado = "INVALIDADO"
        elif tr["saida"] == "TP2":
            status, estado = "ALVO 2 ATINGIDO", "ALVO ATINGIDO"
        else:
            status = "ALVO 1 ATINGIDO (aberto)" if tr["tp1_idx"] is not None else "EM ANDAMENTO"
            estado = "ABERTO"
        ev.iloc[t, ev.columns.get_loc("trig")] = tr["dir"]
        ev.iloc[t, ev.columns.get_loc("trig_tipo")] = "CONFIRMADO"
        triggers.append(dict(
            idx=t, data=df.index[t], dir=tr["dir"], tipo="CONFIRMADO", ago=n - 1 - t, zona=tr["zona"],
            zona_lo=(float(fvg[1]) if fvg else None), zona_hi=(float(fvg[0]) if fvg else None),
            pts=float(pts_a[t] if sgn == 1 else pts_b[t]),
            entry=tr["entry"], stop=tr["stop"], risk=tr["risk"], risk_pct=tr["risk"] / tr["entry"] * 100,
            t1=(f"{float(p['bk_m1']):.1f}R", tr["alvo1"]), t2=(f"{float(p['bk_m2']):.1f}R", tr["alvo2"]),
            estrutural=None, rr1=float(p["bk_m1"]), rr2=float(p["bk_m2"]),
            status=status, estado=estado, end_idx=tr["end_idx"], tp1_idx=tr["tp1_idx"]))

    fib = eng.fib_analysis(df, atr, n - 1, p["fib_window"], p["min_dist_target_atr"], swings)
    ind_sr = dict(ma={ema_n: pd.Series(emaClose, index=df.index), int(p["bk_ema200"]): pd.Series(ema200, index=df.index)})
    import smc_tecnico as tec
    extra = []
    price = float(C[-1])
    if np.isfinite(topo):
        extra.append((float(topo), 3.0, "BSL", "R" if topo > price else "S"))
    if np.isfinite(fundo):
        extra.append((float(fundo), 3.0, "SSL", "S" if fundo < price else "R"))
    for k, bnd in (("min", emaMin), ("max", emaMax)):
        if np.isfinite(bnd[-1]):
            extra.append((float(bnd[-1]), 1.5, f"EMA{ema_n}{k}", "S" if bnd[-1] <= price else "R"))
    sr = tec.sr_levels(df, atr, ind_sr, swings, fib, p, extra=extra)

    pools = []
    if np.isfinite(topo):
        pools.append(dict(id=1, tipo="BSL", nivel=float(topo), status="DISPONIVEL", toques=1,
                          first_idx=int(barra_topo), form_idx=int(barra_topo)))
    if np.isfinite(fundo):
        pools.append(dict(id=2, tipo="SSL", nivel=float(fundo), status="DISPONIVEL", toques=1,
                          first_idx=int(barra_fundo), form_idx=int(barra_fundo)))

    # ---------- projecao do Pine (modulo 12) ----------
    a = atr[-1]
    bascka = dict(emas=dict(min=emaMin, close=emaClose, max=emaMax, ema200=ema200), ang=dict(min=aMin, close=aClose, max=aMax),
                  adx=adx, di_mais=diP, di_menos=diM, score=float(score_arr[-1]), dir_estr=int(dir_estr),
                  dir_av=int(dir_av), tend_alta=bool(t_alta), tend_baixa=bool(t_baixa), aguardando=int(ag_arr[-1]),
                  ag_fvg_alta=bool(ag_fvg_a), ag_fvg_baixa=bool(ag_fvg_b), em_operacao=bool(em_op), proj=[])
    sc = float(score_arr[-1])
    bascka["texto"] = "CENÁRIO COMPRADOR" if sc >= 0.25 else "CENÁRIO VENDEDOR" if sc <= -0.25 else "CENÁRIO LATERAL"
    if _ok(a) and a > 0 and n > ang_n and _ok(emaClose[-1], emaClose[-1 - ang_n]):
        incl = (emaClose[-1] - emaClose[-1 - ang_n]) / ang_n
        mov = max(-a * 0.20, min(a * 0.20, incl * 0.60 + sc * a * 0.035))
        for passo in range(1, int(p["bk_hor"]) + 1):
            fs = max(1.0 - 0.025 * (passo - 1), 0.40)
            pc = price + mov * passo * fs
            amp = a * float(p["bk_faixa"]) * math.sqrt(passo)
            bascka["proj"].append(dict(passo=passo, central=float(pc), sup=float(pc + amp), inf=float(pc - amp)))
        bascka["mov"] = float(mov)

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
                            rotulo="BASCKA (EMA 34 + SMC: pontuação do cenário)")

    return dict(df=df, atr=atr, params=p, swings=swings, trend=trend, events=events, obs=[], fvgs=fvgs,
                pools=pools, sweeps=sweeps, ev=ev, triggers=triggers, fib=fib, sr=sr, forecast=fc,
                proj=proj, proj_err=proj_err, bascka=bascka, cruzamentos=[], metodo="bascka")

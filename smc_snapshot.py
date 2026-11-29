# ============================================================
# PRINT (SNAPSHOT) DA ANALISE E COMPARACAO COM OS CANDLES SEGUINTES
# - build_snapshot: guarda o que o app previu num dado dia (JSON simples)
# - compare: confere o que se realizou nos candles posteriores
# - figura: grafico com o print sobreposto aos candles reais
# Nao e backtest estatistico: e uma conferencia de UMA analise especifica.
# ============================================================
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

VERSION = 1


def _f(x):
    return None if x is None else float(x)


def build_snapshot(R: dict, ativo: str) -> dict:
    df, n = R["df"], len(R["df"])
    price = float(df["Close"].iloc[-1])
    fc, proj = R["forecast"], R.get("proj")
    weekly = n > 2 and (df.index[-1] - df.index[-2]).days >= 5

    cone = []
    if proj is not None and len(proj["M82"]):
        for r in proj["M82"].itertuples():
            cone.append(dict(h=int(r.Horizonte), base=float(r.Preco_Base), lo=float(r.Preco_Pessimista),
                             hi=float(r.Preco_Otimista), p_alta=float(r.Probabilidade_Alta)))
    gatilhos = []
    for t in R["triggers"]:
        if t["estado"] != "ABERTO":
            continue
        gatilhos.append(dict(dir=t["dir"], tipo=t["tipo"], data=t["data"].isoformat(), zona=t["zona"],
                             entry=float(t["entry"]), stop=float(t["stop"]),
                             t1=_f(t["t1"][1]) if t["t1"] else None, k1=_f(t["t1"][0]) if t["t1"] else None,
                             t2=_f(t["t2"][1]) if t["t2"] else None, k2=_f(t["t2"][0]) if t["t2"] else None))
    fib = R.get("fib") or {}
    return dict(
        versao=VERSION, ativo=ativo, t0=df.index[-1].isoformat(), price=price, weekly=bool(weekly),
        tendencia=str(R["trend"][-1]), pts_alta=float(R["ev"]["pts_alta"].iloc[-1]),
        pts_baixa=float(R["ev"]["pts_baixa"].iloc[-1]),
        cenario=dict(
            main=dict(dir=fc["main"]["dir"], motivo=fc["main"]["motivo"],
                      pts=[(p[0].isoformat(), float(p[1])) for p in fc["main"]["pts"]]),
            alt=dict(dir=fc["alt"]["dir"], pts=[(p[0].isoformat(), float(p[1])) for p in fc["alt"]["pts"]])),
        cone=cone, gatilhos=gatilhos,
        sr=[dict(rot=l["rot"], preco=float(l["preco"]), lado=l["lado"], nome=l["nome"]) for l in R["sr"]],
        fib=[dict(nome=f"Alvo {i} {lado}", preco=float(v), k=float(k))
             for lado, key in (("Alta", "alvo_up"), ("Baixa", "alvo_dn")) for i, (k, v) in enumerate(fib.get(key, []), 1)],
    )


def to_json(snap: dict) -> bytes:
    return json.dumps(snap, ensure_ascii=False, indent=1).encode("utf-8")


def from_json(raw: bytes | str) -> dict:
    snap = json.loads(raw)
    if "t0" not in snap or "price" not in snap or "cenario" not in snap:
        raise ValueError("Arquivo não parece um print gerado por este app.")
    return snap


def _h_date(t0: pd.Timestamp, h: int, weekly: bool):
    return t0 + (pd.Timedelta(days=7 * h) if weekly else pd.offsets.BDay(h))


def _simular(after: pd.DataFrame, g: dict):
    long = g["dir"] == "COMPRA"
    H, L = after["High"].to_numpy(), after["Low"].to_numpy()
    for j in range(len(after)):
        hs = L[j] <= g["stop"] if long else H[j] >= g["stop"]
        h1 = g["t1"] is not None and (H[j] >= g["t1"] if long else L[j] <= g["t1"])
        if hs and h1:
            return "STOP (ambíguo)", after.index[j]
        if hs:
            return "STOP ATINGIDO", after.index[j]
        if h1:
            for k in range(j, len(after)):
                if g["t2"] is not None and (H[k] >= g["t2"] if long else L[k] <= g["t2"]):
                    return "ALVO 2 ATINGIDO", after.index[k]
                if k > j and (L[k] <= g["stop"] if long else H[k] >= g["stop"]):
                    break
            return "ALVO 1 ATINGIDO", after.index[j]
    return "EM ANDAMENTO", None


def _toque(after, nivel, ref):
    """Primeiro candle em que o preco alcancou o nivel (a partir do preco de referencia)."""
    if nivel >= ref:
        hit = after.index[after["High"].to_numpy() >= nivel]
    else:
        hit = after.index[after["Low"].to_numpy() <= nivel]
    return hit[0] if len(hit) else None


def compare(df: pd.DataFrame, snap: dict) -> dict:
    t0 = pd.Timestamp(snap["t0"])
    idx0 = int(df.index.searchsorted(t0, side="right")) - 1
    after = df.iloc[idx0 + 1:] if idx0 >= 0 else df.iloc[0:0]
    out = dict(n_after=len(after), itens=[], ok=0, erro=0, idx0=idx0)
    if len(after) == 0:
        return out
    p0 = snap["price"]
    last = float(after["Close"].iloc[-1])
    ret = last / p0 - 1
    out.update(last=last, ret=ret, last_date=after.index[-1])

    def add(item, previsto, real, res, pontua=True):
        out["itens"].append({"Item": item, "Previsto": previsto, "Real": real, "Resultado": res})
        if pontua:
            if res.startswith("✅"):
                out["ok"] += 1
            elif res.startswith("❌"):
                out["erro"] += 1

    main = snap["cenario"]["main"]
    acertou = (ret > 0) == (main["dir"] == "ALTA")
    add("Cenário principal (direção)", "Alta ▲" if main["dir"] == "ALTA" else "Baixa ▼",
        f"{ret * 100:+.2f}% em {len(after)} candle(s)", "✅ acertou" if acertou else "❌ errou")

    for c in snap.get("cone", []):
        if c["h"] <= len(after):
            real = float(after["Close"].iloc[c["h"] - 1])
            dentro = c["lo"] <= real <= c["hi"]
            dir_ok = (c["base"] > p0) == (real > p0)
            add(f"Cone {c['h']} pregões", f"base {c['base']:.2f} · faixa {c['lo']:.2f}–{c['hi']:.2f}",
                f"{real:.2f} (erro vs base {(real / c['base'] - 1) * 100:+.1f}%)",
                ("✅ dentro da faixa" if dentro else "❌ fora da faixa") + (" · direção ✔" if dir_ok else " · direção ✖"))
        else:
            add(f"Cone {c['h']} pregões", f"base {c['base']:.2f} · faixa {c['lo']:.2f}–{c['hi']:.2f}",
                "—", "⏳ ainda sem candles", pontua=False)

    for g in snap.get("gatilhos", []):
        st_, quando = _simular(after, g)
        res = {"EM ANDAMENTO": "⏳ em andamento"}.get(
            st_, ("✅ " if st_.startswith("ALVO") else "❌ ") + st_.lower())
        add(f"Gatilho {g['dir'].lower()} {g['tipo'].lower()}",
            f"entrada {g['entry']:.2f} · stop {g['stop']:.2f}" + (f" · T1 {g['t1']:.2f}" if g["t1"] else "")
            + (f" · T2 {g['t2']:.2f}" if g["t2"] else ""),
            (f"{st_}" + (f" em {quando:%d/%m}" if quando is not None else "")), res)

    for i, (d, lv) in enumerate(main["pts"][1:], 1):
        d = pd.Timestamp(d)
        q = _toque(after, lv, p0)
        if q is not None:
            res = f"✅ atingido em {q:%d/%m}"
        elif after.index[-1] >= d:
            res = "❌ não atingido até a data estimada"
        else:
            res = "⏳ ainda não (prazo não venceu)"
        add(f"Cenário principal: nível {i}", f"{lv:.2f} (est. {d:%d/%m})", "tocou" if q is not None else "não tocou", res)

    for x in snap.get("fib", []):
        q = _toque(after, x["preco"], p0)
        add(x["nome"], f"{x['preco']:.2f} (Fib {x['k']:g})", f"tocou em {q:%d/%m}" if q is not None else "não tocou",
            "🎯 tocou" if q is not None else "· não tocou", pontua=False)
    for x in snap.get("sr", []):
        q = _toque(after, x["preco"], p0)
        add(f"{x['rot']} {'suporte' if x['lado'] == 'S' else 'resistência'}", f"{x['preco']:.2f} · {x['nome']}",
            f"tocou em {q:%d/%m}" if q is not None else "não tocou", "🎯 tocou" if q is not None else "· não tocou",
            pontua=False)
    return out


def figura(df: pd.DataFrame, snap: dict, cmp: dict, tema: dict, altura=620) -> go.Figure:
    UP, DN, FG, BG, GRID = tema["UP"], tema["DN"], tema["FG"], tema["BG"], tema["GRID"]
    t0 = pd.Timestamp(snap["t0"])
    idx0 = cmp["idx0"]
    ini = max(0, idx0 - 70)
    vis = df.iloc[ini:]
    fig = go.Figure(go.Candlestick(x=vis.index, open=vis["Open"], high=vis["High"], low=vis["Low"],
                                   close=vis["Close"], name="Preço real", increasing_line_color=UP,
                                   decreasing_line_color=DN, increasing_fillcolor=UP, decreasing_fillcolor=DN))
    weekly = snap.get("weekly", False)
    x_end = vis.index[-1]
    cone = snap.get("cone", [])
    if cone:
        xs = [t0] + [_h_date(t0, c["h"], weekly) for c in cone]
        x_end = max(x_end, xs[-1])
        fig.add_trace(go.Scatter(x=xs, y=[snap["price"]] + [c["hi"] for c in cone], mode="lines",
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=[snap["price"]] + [c["lo"] for c in cone], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(179,157,219,.22)", name="Faixa prevista ±1σ",
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=[snap["price"]] + [c["base"] for c in cone], mode="lines+markers",
                                 line=dict(color="#b39ddb", width=2.5, dash="dash"), name="Preço base previsto"))
    for key, cor, dash, w, nome in (("alt", tema.get("ALT", "#90a4ae"), "dot", 2.5, "Cenário alternativo"),
                                    ("main", None, "solid", 3, "Cenário principal previsto")):
        sc = snap["cenario"][key]
        if len(sc["pts"]) < 2:
            continue
        c_ = cor or tema.get("MAIN", UP)
        fig.add_trace(go.Scatter(x=[pd.Timestamp(p[0]) for p in sc["pts"]], y=[p[1] for p in sc["pts"]],
                                 mode="lines+markers", line=dict(color=c_, width=w, dash=dash), name=nome))
        x_end = max(x_end, pd.Timestamp(sc["pts"][-1][0]))
    shapes = [dict(type="line", xref="x", yref="paper", x0=t0, x1=t0, y0=0, y1=1,
                   line=dict(color="#ffb300", width=1.5, dash="dot"))]
    for g in snap.get("gatilhos", []):
        for y, cor, dash in ((g["entry"], "#42a5f5", "solid"), (g["stop"], "#e53935", "dot"),
                             (g["t1"], UP if g["dir"] == "COMPRA" else DN, "dash"),
                             (g["t2"], UP if g["dir"] == "COMPRA" else DN, "dash")):
            if y is not None:
                shapes.append(dict(type="line", xref="x", yref="y", x0=t0, x1=x_end, y0=y, y1=y,
                                   line=dict(color=cor, width=1, dash=dash)))
    ann = [dict(x=t0, y=1, xref="x", yref="paper", text="📸 print", showarrow=False, xanchor="left",
                yanchor="top", font=dict(color="#ffb300", size=11))]
    fig.update_layout(shapes=shapes, annotations=ann, height=altura, template=tema["TEMPLATE"],
                      paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=FG), xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.04, x=0),
                      dragmode="pan")
    fig.update_xaxes(gridcolor=GRID, range=[vis.index[0], x_end + pd.Timedelta(days=4)])
    fig.update_yaxes(gridcolor=GRID)
    return fig

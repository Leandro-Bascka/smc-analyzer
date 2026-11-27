import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import smc_engine as eng

st.set_page_config(page_title="SMC Analyzer", layout="wide", page_icon="📈")

UP, DN = "#26a69a", "#ef5350"
BLUE, AMBER, GREY = "#42a5f5", "#ffb300", "#90a4ae"


# ------------------------------------------------------------
# DADOS
# ------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner="Baixando dados...")
def load_yf(ticker: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval,
                     auto_adjust=False, progress=False)
    return df


@st.cache_data(show_spinner="Analisando SMC...")
def run(df: pd.DataFrame, params: dict):
    return eng.analyze(df, params)


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
st.sidebar.title("SMC Analyzer")
fonte = st.sidebar.radio("Fonte de dados", ["Yahoo Finance", "Arquivo CSV", "Demo (sintético)"])
df_raw = None
if fonte == "Yahoo Finance":
    ticker = st.sidebar.text_input("Ticker", "PETR4.SA",
                                   help="Ex.: PETR4.SA, VALE3.SA, AAPL, BTC-USD, EURUSD=X")
    c1, c2 = st.sidebar.columns(2)
    period = c1.selectbox("Período", ["1y", "2y", "3y", "5y"], index=1)
    interval = c2.selectbox("Intervalo", ["1d", "1wk"], index=0)
    try:
        df_raw = load_yf(ticker.strip(), period, interval)
    except Exception as e:
        st.error(f"Falha ao baixar dados: {e}")
elif fonte == "Arquivo CSV":
    up = st.sidebar.file_uploader("CSV com Date/Open/High/Low/Close/Volume", type="csv")
    if up is not None:
        df_raw = pd.read_csv(up, index_col=0, parse_dates=True)
else:
    df_raw = eng.synthetic_ohlcv()
    st.sidebar.info("Dados sintéticos, apenas para demonstração.")

st.sidebar.markdown("### Camadas do gráfico")
show_struct = st.sidebar.checkbox("BOS / CHoCH", True)
show_ob = st.sidebar.checkbox("Order Blocks / Breakers", True)
show_fvg = st.sidebar.checkbox("Fair Value Gaps", True)
show_liq = st.sidebar.checkbox("Liquidez (BSL/SSL) e Sweeps", True)
show_swings = st.sidebar.checkbox("Swings (HH/HL/LH/LL)", False)
show_trig = st.sidebar.checkbox("Gatilhos de entrada", True)
show_ant = st.sidebar.checkbox("  incluir antecipados antigos", False)
show_proj = st.sidebar.checkbox("Projeção 30 dias (S/R SMC)", True)
show_fib = st.sidebar.checkbox("Alvos Fibonacci", True)
show_fibgrid = st.sidebar.checkbox("Todos os níveis Fibonacci", False)

st.sidebar.markdown("### Visualização")
n_view = st.sidebar.slider("Candles exibidos", 60, 400, 150, 10)
max_zones = st.sidebar.slider("Máx. zonas por tipo (menos poluição)", 1, 8, 3)
proj_days = st.sidebar.slider("Projeção (dias corridos)", 10, 60, 30)

with st.sidebar.expander("Parâmetros SMC"):
    swing_n = st.slider("Janela de swing", 2, 6, 3)
    min_pts = st.slider("Pontuação mínima (confirmado)", 20, 70, 40)
    trig_days = st.slider("Gatilhos: até N candles atrás", 1, 10, 3)
    fib_window = st.slider("Janela da perna Fibonacci", 30, 250, 90, 10)

if df_raw is None or len(df_raw) == 0:
    st.info("Informe um ticker ou envie um CSV para começar.")
    st.stop()

params = dict(swing_left=swing_n, swing_right=swing_n, min_pts=min_pts,
              trigger_lookback=trig_days, fib_window=fib_window)
try:
    R = run(df_raw, params)
except Exception as e:
    st.error(f"Erro na análise: {e}")
    st.stop()

df, atr, ev = R["df"], R["atr"], R["ev"]
n = len(df)
price = float(df["Close"].iloc[-1])
a_now = float(atr[-1]) if np.isfinite(atr[-1]) else price * 0.02
v0 = max(0, n - n_view)                      # primeiro candle visível
x_last = df.index[-1]
step = pd.Timedelta(days=7) if (len(df) > 2 and (df.index[-1] - df.index[-2]).days >= 5) else pd.Timedelta(days=1)
x_end = x_last + pd.Timedelta(days=proj_days)


def X(i):
    return df.index[min(max(i, 0), n - 1)]


# ------------------------------------------------------------
# CABEÇALHO: GATILHOS RECENTES
# ------------------------------------------------------------
st.title("Análise SMC")
tr = R["trend"][-1]
cA, cB, cC, cD = st.columns(4)
cA.metric("Último preço", f"{price:,.2f}")
cB.metric("Tendência (estrutura)", {"ALTA": "Alta ▲", "BAIXA": "Baixa ▼"}.get(tr, "Neutra"))
cC.metric("Pontos compra / venda", f"{ev['pts_alta'].iloc[-1]:.0f} / {ev['pts_baixa'].iloc[-1]:.0f}")
cD.metric("ATR(14)", f"{a_now:,.2f}")

recent = [t for t in R["triggers"] if t["ago"] <= trig_days]
recent.sort(key=lambda t: t["idx"], reverse=True)
if recent:
    for t in recent:
        quando = "hoje" if t["ago"] == 0 else f"{t['ago']} candle(s) atrás"
        msg = (f"**{t['dir']} {t['tipo'].lower()}** em {t['data']:%d/%m/%Y} ({quando}) — "
               f"zona: {t['zona']} · entrada {t['entry']:,.2f} · stop {t['stop']:,.2f} "
               f"({t['risk_pct']:.1f}%) · ")
        if t["t1"]:
            msg += f"alvo 1 {t['t1'][1]:,.2f} (Fib {t['t1'][0]}, RR {t['rr1']:.1f})"
        if t["t2"]:
            msg += f" · alvo 2 {t['t2'][1]:,.2f} (Fib {t['t2'][0]}, RR {t['rr2']:.1f})"
        msg += f" · situação: {t['status']}"
        (st.success if t["dir"] == "COMPRA" else st.error)(msg, icon="🟢" if t["dir"] == "COMPRA" else "🔴")
else:
    st.warning(f"Nenhum gatilho de entrada nos últimos {trig_days} candles. "
               f"Veja o histórico de gatilhos abaixo do gráfico.")

# ------------------------------------------------------------
# GRÁFICO
# ------------------------------------------------------------
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.02)
vis = df.iloc[v0:]
fig.add_trace(go.Candlestick(x=vis.index, open=vis["Open"], high=vis["High"], low=vis["Low"],
                             close=vis["Close"], name="Preço",
                             increasing_line_color=UP, decreasing_line_color=DN,
                             increasing_fillcolor=UP, decreasing_fillcolor=DN), row=1, col=1)
vcol = np.where(vis["Close"] >= vis["Open"], UP, DN)
fig.add_trace(go.Bar(x=vis.index, y=vis["Volume"], marker_color=vcol, opacity=.5,
                     name="Volume", showlegend=False), row=2, col=1)

shapes, annots = [], []


def rect(x0, x1, y0, y1, color, alpha, dash=None):
    shapes.append(dict(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=y0, y1=y1,
                       fillcolor=color, opacity=alpha, line=dict(width=0), layer="below"))


def hline(x0, x1, y, color, dash="solid", width=1):
    shapes.append(dict(type="line", xref="x", yref="y", x0=x0, x1=x1, y0=y, y1=y,
                       line=dict(color=color, width=width, dash=dash)))


def label(x, y, text, color, xanchor="left", size=10, bg=True):
    annots.append(dict(x=x, y=y, xref="x", yref="y", text=text, showarrow=False,
                       xanchor=xanchor, yanchor="middle", font=dict(color=color, size=size),
                       bgcolor="rgba(20,20,20,.65)" if bg else None, borderpad=1))


def near(lo, hi, k=6.0):
    return zone_d(lo, hi) <= k * a_now


def zone_d(lo, hi):
    return eng.zone_dist(lo, hi, price)


# Swings
if show_swings:
    for s in R["swings"]:
        if s["idx"] >= v0:
            up_ = s["tipo"] == "H"
            fig.add_trace(go.Scatter(x=[X(s["idx"])], y=[s["preco"]], mode="text", text=[s["rot"]],
                                     textposition="top center" if up_ else "bottom center",
                                     textfont=dict(size=9, color=GREY), showlegend=False,
                                     hoverinfo="skip"), row=1, col=1)

# BOS / CHoCH: somente os últimos
if show_struct:
    evs = [e for e in R["events"] if e["idx"] >= v0][-8:]
    for e in evs:
        col = UP if e["dir"] == "ALTA" else DN
        dash = "solid" if e["tipo"] == "CHoCH" else "dot"
        x0 = X(max(e["origem"], v0))
        hline(x0, X(e["idx"]), e["nivel"], col, dash, 1.2)
        label(X((max(e["origem"], v0) + e["idx"]) // 2), e["nivel"], e["tipo"], col, "center", 9)

# Order Blocks / Breakers vivos, mais próximos do preço
if show_ob:
    cand = []
    for ob in R["obs"]:
        st_ = eng.ob_state(ob, n - 1)
        if st_ is None or not near(ob["lo"], ob["hi"]):
            continue
        cand.append((zone_d(ob["lo"], ob["hi"]) - 0.2 * ob["stars"] * a_now, ob, st_))
    cand.sort(key=lambda c: c[0])
    for _, ob, (d, kind) in cand[:max_zones * 2]:
        col = UP if d == "ALTA" else DN
        x0 = X(max(ob["idx"], v0))
        rect(x0, x_end if show_proj else x_last, ob["lo"], ob["hi"], col, 0.16)
        nm = ("Breaker" if kind == "BREAKER" else "OB") + ("↑" if d == "ALTA" else "↓") + ("★" * ob["stars"])
        label(x0, ob["hi"], nm, col, "left", 9)

# FVG vivos
if show_fvg:
    cand = []
    for f in R["fvgs"]:
        if not eng.fvg_alive(f, n - 1) or f["idx"] < v0 - 30 or not near(f["lo"], f["hi"], 5.0):
            continue
        cand.append((zone_d(f["lo"], f["hi"]), f))
    cand.sort(key=lambda c: c[0])
    for _, f in cand[:max_zones * 2]:
        col = "#66bb6a" if f["tipo"] == "BULL" else "#ff7043"
        x0 = X(max(f["start"], v0))
        rect(x0, x_last, f["lo"], f["hi"], col, 0.22)
        label(x0, (f["lo"] + f["hi"]) / 2, "FVG", col, "left", 8, bg=False)

# Liquidez
if show_liq:
    pools = [p for p in R["pools"] if p["status"] == "DISPONIVEL"
             and abs(p["nivel"] - price) <= 8 * a_now]
    pools.sort(key=lambda p: abs(p["nivel"] - price))
    for p in pools[:max_zones * 2]:
        x0 = X(max(p["first_idx"], v0))
        hline(x0, x_last, p["nivel"], AMBER, "dash", 1)
        label(x_last, p["nivel"], f"{p['tipo']}×{p['toques']}", AMBER, "left", 9)
    for sw in [s for s in R["sweeps"] if s["idx"] >= v0][-6:]:
        up_ = sw["dir"] == "ALTA"
        fig.add_trace(go.Scatter(x=[X(sw["idx"])], y=[sw["ext"]], mode="markers+text",
                                 marker=dict(symbol="x", size=9, color=AMBER),
                                 text=["Sweep"], textposition="bottom center" if up_ else "top center",
                                 textfont=dict(size=9, color=AMBER), showlegend=False,
                                 hovertext=f"Sweep {sw['qual']} @ {sw['nivel']:.2f}"), row=1, col=1)

# Gatilhos (marcadores)
if show_trig:
    tv = [t for t in R["triggers"] if t["idx"] >= v0]
    for kind, sym in (("CONFIRMADO", "triangle"), ("ANTECIPADO", "circle-open")):
        for dr in ("COMPRA", "VENDA"):
            sel = [t for t in tv if t["tipo"] == kind and t["dir"] == dr
                   and (kind == "CONFIRMADO" or show_ant or t["ago"] <= trig_days)]
            if not sel:
                continue
            buy = dr == "COMPRA"
            fig.add_trace(go.Scatter(
                x=[t["data"] for t in sel],
                y=[df["Low"].iloc[t["idx"]] - 0.5 * atr[t["idx"]] if buy else df["High"].iloc[t["idx"]] + 0.5 * atr[t["idx"]] for t in sel],
                mode="markers",
                marker=dict(symbol=sym if kind == "ANTECIPADO" else ("triangle-up" if buy else "triangle-down"),
                            size=12 if kind == "CONFIRMADO" else 10,
                            color=UP if buy else DN, line=dict(width=2, color=UP if buy else DN)),
                name=f"{dr.title()} {kind.lower()}",
                hovertext=[f"{t['dir']} {t['tipo']} · {t['zona']}<br>Entrada {t['entry']:.2f} · Stop {t['stop']:.2f}"
                           f"<br>Pontos {t['pts']:.0f} · {t['status']}" for t in sel],
                hoverinfo="text"), row=1, col=1)
    # plano do gatilho mais recente (entrada/stop)
    if recent:
        t = recent[0]
        x0 = t["data"]
        hline(x0, x_end if show_proj else x_last, t["entry"], BLUE, "solid", 1)
        hline(x0, x_end if show_proj else x_last, t["stop"], "#e53935", "dot", 1)
        label(x_last + (x_end - x_last) * 0.5, t["entry"], f"Entrada {t['entry']:.2f}", BLUE, "center")
        label(x_last + (x_end - x_last) * 0.5, t["stop"], f"Stop {t['stop']:.2f}", "#e53935", "center")

# Projeção de S/R (SMC)
if show_proj:
    shapes.append(dict(type="rect", xref="x", yref="paper", x0=x_last, x1=x_end, y0=0.2, y1=1,
                       fillcolor="#ffffff", opacity=0.03, line=dict(width=0), layer="below"))
    for lv in R["sr"]:
        col = UP if lv["lado"] == "S" else DN
        hline(x_last, x_end, lv["preco"], col, "dashdot", 1.5)
        nm_ = lv["nome"] if len(lv["nome"]) <= 26 else lv["nome"][:25] + "…"
        label(x_end, lv["preco"], f"{lv['rot']} {lv['preco']:.2f} · {nm_}", col, "left", 9)

# Fibonacci
fib = R["fib"]
if show_fib and fib:
    x0 = X(max(fib["lo_i"], fib["hi_i"], v0))
    xf = x_end if show_proj else x_last
    if show_fibgrid:
        for k, v in fib["levels_up"] + [(k, v) for k, v in fib["levels_dn"] if k < 1.0]:
            if abs(v - price) <= 8 * a_now:
                hline(X(max(fib["lo_i"], fib["hi_i"])), xf, v, "#7e57c2", "dot", 0.8)
                label(xf, v, f"Fib {k}", "#7e57c2", "left", 8, bg=False)
    for lado, alvos, col in (("Alta", fib["alvo_up"], UP), ("Baixa", fib["alvo_dn"], DN)):
        for i, (k, v) in enumerate(alvos, 1):
            hline(x_last, xf, v, col, "dot", 1.2)
            label(x_last + (xf - x_last) * 0.12, v, f"Alvo {i} {lado} {v:.2f} (Fib {k})", col, "left", 10)

fig.update_layout(shapes=shapes, annotations=annots, height=760, template="plotly_dark",
                  margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                  legend=dict(orientation="h", y=1.02, x=0), hovermode="closest", dragmode="pan",
                  paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font=dict(color="#cfd8dc"))
fig.update_xaxes(gridcolor="#1f2430")
fig.update_yaxes(gridcolor="#1f2430")
fig.update_xaxes(range=[vis.index[0], x_end + pd.Timedelta(days=int(proj_days * 0.9))])
ymin = vis["Low"].min()
ymax = vis["High"].max()
pad = (ymax - ymin) * 0.06
ys = [ymin, ymax] + [lv["preco"] for lv in R["sr"]]
if fib and show_fib:
    ys += [v for _, v in fib["alvo_up"] + fib["alvo_dn"]]
fig.update_yaxes(range=[min(ys) - pad, max(ys) + pad], row=1, col=1)
# fins de semana ocultos so em dados diarios de ativos que nao negociam sabado/domingo
if step == pd.Timedelta(days=1) and not (df.index.dayofweek >= 5).any():
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
st.plotly_chart(fig, width='stretch', config=dict(scrollZoom=True, displaylogo=False))

# ------------------------------------------------------------
# TABELAS
# ------------------------------------------------------------
t1, t2, t3 = st.tabs(["Alvos Fibonacci", "Suportes e resistências projetados", "Histórico de gatilhos"])
with t1:
    if fib:
        st.caption(f"Perna de {fib['leg'].lower()}: mínima {fib['low']:.2f} → máxima {fib['high']:.2f} "
                   f"(últimos {R['params']['fib_window']} candles). Alvos: níveis Fibonacci "
                   f"(retração/extensão da perna) ao menos 0,5 ATR distantes do preço.")
        rows = []
        for lado, alvos in (("Subida", fib["alvo_up"]), ("Descida", fib["alvo_dn"])):
            for i, (k, v) in enumerate(alvos, 1):
                rows.append({"Cenário": lado, "Alvo": f"Alvo {i}", "Fib": k, "Preço": round(v, 2),
                             "Distância %": round((v / price - 1) * 100, 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        eu = fib["struct_up"]
        ed = fib["struct_dn"]
        st.caption(f"Referência estrutural: topo mais próximo {eu:.2f}" if eu else "")
        if ed:
            st.caption(f"Fundo estrutural mais próximo: {ed:.2f}")
with t2:
    rows = [{"Nível": lv["rot"], "Tipo": "Suporte" if lv["lado"] == "S" else "Resistência",
             "Preço": round(lv["preco"], 2), "Distância %": round((lv["preco"] / price - 1) * 100, 2),
             "Confluência SMC": lv["nome"], "Peso": round(lv["peso"], 1)} for lv in R["sr"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption("Níveis agrupam OB/Breaker ativos, FVG abertos, pools de liquidez, topos/fundos e coincidência com Fibonacci; "
               "ranqueados por peso e proximidade.")
with t3:
    rows = []
    for t in sorted(R["triggers"], key=lambda t: -t["idx"])[:40]:
        rows.append({"Data": t["data"].strftime("%d/%m/%Y"), "Há (candles)": t["ago"], "Direção": t["dir"],
                     "Tipo": t["tipo"], "Zona": t["zona"], "Pontos": round(t["pts"]),
                     "Entrada": round(t["entry"], 2), "Stop": round(t["stop"], 2),
                     "Alvo 1": round(t["t1"][1], 2) if t["t1"] else None,
                     "Alvo 2": round(t["t2"][1], 2) if t["t2"] else None,
                     "RR1": round(t["rr1"], 2) if t["rr1"] else None, "Situação": t["status"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption("A coluna Situação apenas informa o que o preço fez após o gatilho; não é um backtest.")

st.caption("Ferramenta educacional, não é recomendação de investimento.")

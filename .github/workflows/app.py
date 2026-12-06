import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import smc_engine as eng
import smc_scanner as sc
import smc_github as gh
import smc_snapshot as snp
import smc_imagens as imgs
import smc_tecnico as tec
import smc_bascka as bk

st.set_page_config(page_title="SMC Analyzer", layout="wide", page_icon="📈")

UP, DN = "#26a69a", "#ef5350"
BLUE, AMBER, GREY = "#42a5f5", "#ffb300", "#90a4ae"

# Tema: o grafico acompanha o tema do app (menu ⋮ > Settings > Theme). Padrao: escuro (.streamlit/config.toml)
try:
    _tema = st.context.theme.type
except Exception:
    _tema = st.get_option("theme.base") or "dark"
DARK = _tema != "light"
MAIN_C = "#00c853"             # cenario principal: verde
if DARK:
    BG, GRID, FG, LABEL_BG, TEMPLATE, WM, OVL = "#0e1117", "#1f2430", "#cfd8dc", "rgba(20,20,20,.65)", "plotly_dark", "rgba(255,255,255,.07)", "#ffffff"
    ALT_C = "#6b7a8a"          # cinza escuro, ainda visivel no fundo escuro
else:
    BG, GRID, FG, LABEL_BG, TEMPLATE, WM, OVL = "#ffffff", "#e6e9ef", "#37474f", "rgba(255,255,255,.78)", "plotly_white", "rgba(0,0,0,.07)", "#000000"
    ALT_C = "#546e7a"


# ------------------------------------------------------------
# PREFERENCIAS SALVAS NO APARELHO (localStorage do navegador)
# ------------------------------------------------------------
try:
    from streamlit_js_eval import streamlit_js_eval
    PREFS_ON = True
except Exception:                           # sem o componente o app funciona, so nao lembra as escolhas
    PREFS_ON = False

PREF_KEYS = ["modo", "metodo", "l_mm_bk", "l_bkproj", "bk_ema", "bk_ang_n", "bk_atr", "bk_lim_alta", "bk_lim_baixa", "bk_ema200",
             "bk_ema200_n", "bk_filtro_tend", "bk_filtro_adx", "bk_di", "bk_adx_s", "bk_adx_min", "bk_adx_forte", "bk_pivot", "bk_fvg_val",
             "bk_filtro_ema", "bk_reteste", "bk_val_estr", "bk_buf", "bk_m1", "bk_m2", "bk_max_stop", "bk_hor", "bk_faixa",
             "bk_p_ema", "bk_p_estr", "bk_p_sweep", "bk_p_fvg", "ma_tipo", "mm1", "mm2", "mm3", "mm4", "rsi_n", "rsi_sobrev", "rsi_sobrec", "rsi_c_lo", "rsi_c_hi", "macd_r", "macd_l", "macd_s", "filtro_mm", "l_mm", "l_mm_smc", "l_cruz", "fonte", "ticker", "per", "intv", "l_struct", "l_ob", "l_fvg", "l_liq", "l_swings", "l_trig",
             "l_ant", "l_closed", "l_path", "l_cone", "l_proj", "l_fib", "l_fibgrid", "n_view", "max_zones",
             "proj_days", "swing_n", "min_pts", "trig_days", "fib_window", "atr_n", "ob_look", "fvg_min", "liq_tol",
             "diff_pts", "stop_buf", "min_dist", "sr_n",
             "scan_lista", "scan_extras", "scan_dist", "scan_dias", "scan_tipos", "scan_contra"]


def prefs_load():
    """Le as escolhas gravadas no navegador (1a execucao da sessao)."""
    if st.session_state.get("_prefs_ok"):
        return
    if not PREFS_ON:
        st.session_state["_prefs_ok"] = True
        return
    raw = streamlit_js_eval(js_expressions="(()=>{try{return localStorage.getItem('smc_prefs')||'{}'}catch(e){return '{}'}})()",
                            key="ls_get")
    if raw is None:                         # o navegador ainda nao respondeu
        st.caption("Carregando suas preferências…")
        if st.button("Continuar sem carregar"):
            st.session_state["_prefs_ok"] = True
            st.rerun()
        st.stop()
    try:
        d = json.loads(raw)
        d = d if isinstance(d, dict) else {}
    except Exception:
        d = {}
    st.session_state["_prefs_cache"] = {k: v for k, v in d.items() if k in PREF_KEYS}
    st.session_state["_prefs_saved"] = json.dumps(st.session_state["_prefs_cache"], sort_keys=True, ensure_ascii=False)
    st.session_state["_prefs_ok"] = True


def prefs_save():
    """Grava no navegador quando alguma escolha mudou."""
    if not PREFS_ON:
        return
    c = st.session_state.setdefault("_prefs_cache", {})
    for k in PREF_KEYS:
        if k in st.session_state:
            c[k] = st.session_state[k]
    s_ = json.dumps(c, sort_keys=True, ensure_ascii=False)
    if s_ != st.session_state.get("_prefs_saved"):
        st.session_state["_prefs_saved"] = s_
        n_ = st.session_state["_prefs_n"] = st.session_state.get("_prefs_n", 0) + 1
        # want_output=False: so grava, nao devolve valor => nao dispara nova execucao do script
        # (a nova execucao concorrente fazia a tela perder os valores iniciais dos widgets)
        streamlit_js_eval(js_expressions="(()=>{try{localStorage.setItem('smc_prefs'," + json.dumps(s_) + ")}catch(e){}})()",
                          want_output=False, key=f"ls_set_{n_}")


def _init(key, default, ok):
    """Define o valor inicial do widget: o salvo no aparelho (se valido) ou o padrao."""
    if key not in st.session_state:
        v = st.session_state.get("_prefs_cache", {}).get(key, default)
        try:
            v = v if ok(v) else default
        except Exception:
            v = default
        st.session_state[key] = v


def p_check(box, label, key, default):
    _init(key, default, lambda v: isinstance(v, bool))
    return box.checkbox(label, key=key)


def p_slider(box, label, key, lo, hi, default, step=1):
    _init(key, default, lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi)
    return box.slider(label, lo, hi, step=step, key=key)


def p_radio(box, label, key, options, default, **kw):
    _init(key, default, lambda v: v in options)
    return box.radio(label, options, key=key, **kw)


def p_select(box, label, key, options, default):
    _init(key, default, lambda v: v in options)
    return box.selectbox(label, options, key=key)


def p_text(box, label, key, default, area=False, **kw):
    _init(key, default, lambda v: isinstance(v, str))
    return (box.text_area if area else box.text_input)(label, key=key, **kw)


def p_multi(box, label, key, options, default):
    _init(key, default, lambda v: isinstance(v, list) and all(x in options for x in v))
    return box.multiselect(label, options, key=key)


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
# SCANNER B3
# ------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def load_batch(tickers: tuple, period: str):
    return sc.download_batch(list(tickers), period=period)


def _abrir(ticker):
    """Pede para abrir o ativo no analisador; aplicado no topo da proxima execucao."""
    st.session_state["_abrir_pendente"] = ticker
    st.session_state["scan_gen"] = st.session_state.get("scan_gen", 0) + 1   # invalida a selecao antiga das tabelas


def render_scanner():
    st.title("Scanner B3")
    st.caption("Procura ativos com gatilho de entrada SMC já ocorrido (e ainda em aberto) e ativos a "
               "poucos % de uma zona de entrada (OB, Breaker ou FVG ativos, a favor da estrutura).")
    sb = st.sidebar
    fonte_s = sb.radio("Fonte do scan", ["Yahoo Finance", "Demo (sintético)"], key="scan_fonte")
    _ops = [f"Principais ({len(sc.B3_LIQUIDAS)})", f"Ampla ({len(sc.B3_AMPLA)})"]
    lista = p_radio(sb, "Universo", "scan_lista", _ops, _ops[0])
    extras = p_text(sb, "Tickers extras (espaço ou vírgula)", "scan_extras", "", area=True, placeholder="Ex.: BOVA11 SMAL11")
    max_dist = p_slider(sb, "Distância máxima até a zona (%)", "scan_dist", 1.0, 10.0, 5.0, 0.5) / 100
    dias = p_slider(sb, "Gatilho: até N candles atrás", "scan_dias", 1, 10, 3)
    tipos = p_multi(sb, "Tipos de gatilho", "scan_tipos", ["Confirmado", "Antecipado"], ["Confirmado", "Antecipado"])
    contra = p_check(sb, "Incluir zonas contra a tendência", "scan_contra", False)
    prefs_save()
    rodar = sb.button("Escanear", type="primary", width="stretch")

    if rodar:
        base = sc.B3_LIQUIDAS if lista.startswith("Principais") else sc.B3_AMPLA
        tk = sc.normalize(list(base) + extras.replace(",", " ").split())
        barra = st.progress(0.0, text="Baixando dados...")
        if fonte_s == "Yahoo Finance":
            dados, falhas = load_batch(tuple(tk), "2y")
        else:
            dados, falhas = sc.synthetic_batch(tk[:60])
        res, erros = sc.scan_all(dados, {**SMC_P, **MET_P}, dias, max_dist, contra,
                                 progress=lambda f, t: barra.progress(f, text=f"Analisando {t}"))
        barra.empty()
        ultimo = max((d.index[-1] for d in dados.values()), default=None)
        st.session_state["scan"] = dict(res=res, falhas=falhas, erros=erros, n=len(dados), ultimo=ultimo,
                                        fonte=fonte_s, dist=max_dist * 100, dias=dias)

    S = st.session_state.get("scan")
    if not S:
        st.info("Ajuste os filtros na lateral e clique em **Escanear**.")
        return
    res = S["res"]
    if len(res):
        res = res[(res["Situação"] != "GATILHO OCORREU") | (res["Tipo"].isin(tipos))]
    sit = res["Situação"] if len(res) else pd.Series(dtype=str)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ativos analisados", S["n"])
    c2.metric("Gatilho ocorreu", int((sit == "GATILHO OCORREU").sum()))
    c3.metric("Na zona de entrada", int((sit == "NA ZONA DE ENTRADA").sum()))
    c4.metric(f"Perto da entrada (≤{S['dist']:.1f}%)", int((sit == "PERTO DA ENTRADA").sum()))
    st.caption(f"Dados até {S['ultimo']:%d/%m/%Y}" if S["ultimo"] is not None else "Sem dados.")
    if S["fonte"] != "Yahoo Finance":
        st.warning("Resultado com dados sintéticos: serve só para testar o scanner.")
    if S["falhas"]:
        with st.expander(f"{len(S['falhas'])} ticker(s) sem dados (renomeados, deslistados ou histórico curto)"):
            st.write(", ".join(t.replace('.SA', '') for t in S["falhas"]))
    if S["erros"]:
        with st.expander(f"{len(S['erros'])} erro(s) de análise"):
            st.write(S["erros"])
    if not len(res):
        st.warning("Nenhum ativo atende aos filtros.")
        return

    def mostrar(df_, chave):
        d = df_.copy().reset_index(drop=True)
        d["Direção"] = d["Direção"].map({"COMPRA": "🟢 COMPRA", "VENDA": "🔴 VENDA"})
        ev_ = st.dataframe(d, hide_index=True, width="stretch",
                           key=f"{chave}_{st.session_state.get('scan_gen', 0)}",
                           on_select="rerun", selection_mode="single-row")
        if ev_.selection.rows:               # clique na linha -> abre a analise do ativo
            _abrir(d.iloc[ev_.selection.rows[0]]["Ativo"])
            st.rerun()

    st.caption("👆 Clique na linha do ativo para abrir a análise completa dele.")
    ta, tb = st.tabs([f"Gatilho ocorreu ({int((sit == 'GATILHO OCORREU').sum())})",
                      f"Na zona / perto da entrada ({int((sit != 'GATILHO OCORREU').sum())})"])
    with ta:
        g = res[res["Situação"] == "GATILHO OCORREU"].dropna(axis=1, how="all")
        if len(g):
            mostrar(g, "tab_gatilho")
        else:
            st.caption("Nenhum gatilho em aberto nos últimos candles.")
    with tb:
        p = res[res["Situação"] != "GATILHO OCORREU"][["Ativo", "Preço", "Tendência", "Situação", "Direção", "Zona",
                                                       "Dist. zona %", "Entrada", "Pts compra", "Pts venda"]]
        if len(p):
            mostrar(p, "tab_perto")
        else:
            st.caption("Nenhum ativo perto de uma zona de entrada.")
    st.download_button("Baixar resultado (CSV)", res.to_csv(index=False).encode("utf-8-sig"),
                       "scanner_b3.csv", "text/csv")
    st.caption("“Perto da entrada” = distância do preço até a borda da zona mais próxima. A coluna Entrada é a borda da zona. "
               "Ferramenta educacional, não é recomendação de investimento.")



def render_github_panel():
    """Botao para disparar o workflow do GitHub Actions (token em st.secrets)."""
    with st.sidebar.expander("GitHub Actions"):
        try:
            cfg = gh.get_cfg(st.secrets)
        except Exception:
            cfg = None
        if cfg is None:
            st.caption("Não configurado. Em **Settings → Secrets** do app no Streamlit Cloud (ou em "
                       "`.streamlit/secrets.toml` local) adicione:")
            st.code('[github]\ntoken = "github_pat_..."\nrepo = "SEU_USUARIO/smc-analyser"\n'
                    'workflow = "test.yml"\nref = "main"', language="toml")
            st.caption("O token precisa da permissão **Actions: Read and write** apenas neste repositório.")
            return
        st.caption(f"{cfg['repo']} · {cfg['workflow']} · {cfg['ref']}")
        c1, c2 = st.columns(2)
        if c1.button("▶ Rodar", key="gh_run", width="stretch"):
            ok, msg = gh.dispatch(cfg)
            (st.success if ok else st.error)(msg)
        c2.button("↻ Status", key="gh_status", width="stretch")   # o rerun ja atualiza abaixo
        run, err = gh.latest_run(cfg)
        if err:
            st.error(err)
        elif run is None:
            st.caption("Nenhuma execução ainda.")
        else:
            st.markdown(f"Última execução #{run['numero']}: **{gh.estado_legivel(run)}**  \n"
                        f"[ver no GitHub]({run['url']})")

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
st.sidebar.title("Analisador de Mercado")
prefs_load()
_pend = st.session_state.pop("_abrir_pendente", None)
if _pend:                                   # veio de um clique no scanner
    st.session_state["modo"] = "Análise individual"
    st.session_state["fonte"] = "Yahoo Finance"
    st.session_state["ticker"] = _pend if any(c in _pend for c in "-=.") else _pend + ".SA"
modo = p_radio(st.sidebar, "Modo", "modo", ["Análise individual", "Scanner B3"], "Análise individual")
METODOS = ["SMC (Smart Money)", "Técnica (MM 9/21/50/200 + MACD + RSI)", "BASCKA (EMA 34 + SMC)"]
metodo_sel = p_radio(st.sidebar, "Metodologia", "metodo", METODOS, METODOS[0])
TECNICA = metodo_sel == METODOS[1]
BASCKA = metodo_sel == METODOS[2]
MET_P = {"metodo": "tecnica"} if TECNICA else {"metodo": "bascka"} if BASCKA else {}
NOME_MET = "Técnica" if TECNICA else "BASCKA" if BASCKA else "SMC"
# ---- Parâmetros: valores-base FIXOS (padrões) e editáveis; botão restaura os padrões ----
_D = eng.DEFAULT_PARAMS
DEF_COMUM = dict(swing_n=_D["swing_left"], min_pts=_D["min_pts"], diff_pts=_D["diff_pts"], trig_days=_D["trigger_lookback"],
                 fib_window=_D["fib_window"], stop_buf=_D["stop_buffer_atr"], min_dist=_D["min_dist_target_atr"],
                 sr_n=_D["sr_count"], atr_n=_D["atr_period"])
DEF_SMC = dict(ob_look=_D["ob_lookback"], fvg_min=_D["fvg_min_atr"], liq_tol=_D["liq_tol_atr"])
DEF_TEC = dict(ma_tipo=tec.TIPOS_MM[0], mm1=9, mm2=21, mm3=50, mm4=200, rsi_n=14, rsi_sobrev=30, rsi_sobrec=70,
               rsi_c_lo=45, rsi_c_hi=75, macd_r=12, macd_l=26, macd_s=9, filtro_mm=tec.FILTROS[0])


def _restaurar(*dicts):
    for d_ in dicts:
        for k_, v_ in d_.items():
            st.session_state[k_] = v_


if TECNICA:
    with st.sidebar.expander("Indicadores: médias, RSI e MACD", expanded=False):
        st.caption("Os valores abaixo já vêm nos padrões. Altere só se precisar; o botão restaura. "
                   "Vale na hora para o ativo; no Scanner B3, na próxima vez que clicar em Escanear.")
        st.button("↺ Restaurar padrões dos indicadores", key="rst_tec", on_click=_restaurar, args=(DEF_TEC,))
        ma_tipo = p_select(st, "Tipo das médias móveis", "ma_tipo", tec.TIPOS_MM, DEF_TEC["ma_tipo"])
        st.markdown("**Médias móveis (períodos)**")
        _c = st.columns(4)
        mm1 = p_slider(_c[0], "MM 1", "mm1", 2, 60, DEF_TEC["mm1"])
        mm2 = p_slider(_c[1], "MM 2", "mm2", 3, 100, DEF_TEC["mm2"])
        mm3 = p_slider(_c[2], "MM 3", "mm3", 5, 150, DEF_TEC["mm3"])
        mm4 = p_slider(_c[3], "MM 4", "mm4", 20, 400, DEF_TEC["mm4"])
        st.markdown("**RSI**")
        rsi_n = p_slider(st, "Período do RSI", "rsi_n", 2, 30, DEF_TEC["rsi_n"])
        rsi_sobrev = p_slider(st, "Sobrevenda (abaixo de)", "rsi_sobrev", 10, 45, DEF_TEC["rsi_sobrev"])
        rsi_sobrec = p_slider(st, "Sobrecompra (acima de)", "rsi_sobrec", 55, 90, DEF_TEC["rsi_sobrec"])
        rsi_c_lo = p_slider(st, "Compra confirmada: RSI mínimo", "rsi_c_lo", 30, 60, DEF_TEC["rsi_c_lo"])
        rsi_c_hi = p_slider(st, "Compra confirmada: RSI máximo", "rsi_c_hi", 60, 90, DEF_TEC["rsi_c_hi"])
        st.caption(f"Venda confirmada usa a faixa espelhada: {100 - rsi_c_hi} a {100 - rsi_c_lo}.")
        st.markdown("**MACD**")
        macd_r = p_slider(st, "Média rápida", "macd_r", 3, 30, DEF_TEC["macd_r"])
        macd_l = p_slider(st, "Média lenta", "macd_l", 10, 60, DEF_TEC["macd_l"])
        macd_s = p_slider(st, "Linha de sinal", "macd_s", 3, 20, DEF_TEC["macd_s"])
        filtro_mm = p_select(st, "Filtro de lado (confirmado)", "filtro_mm", tec.FILTROS, DEF_TEC["filtro_mm"])
    _ok = mm1 < mm2 < mm3 < mm4 and macd_r < macd_l and rsi_c_lo < rsi_c_hi
    if not _ok:
        st.sidebar.warning("Confira: médias em ordem crescente, MACD rápida < lenta e RSI mínimo < máximo. Usando os padrões.")
    MET_P.update(tec.PADRAO if not _ok else dict(
        mm_periodos=(mm1, mm2, mm3, mm4), rsi_n=rsi_n, rsi_sobrev=rsi_sobrev, rsi_sobrec=rsi_sobrec,
        rsi_c_lo=rsi_c_lo, rsi_c_hi=rsi_c_hi, macd_r=macd_r, macd_l=macd_l, macd_s=macd_s, filtro_mm=filtro_mm))
    MET_P["ma_tipo"] = ma_tipo

DEF_BK = dict(bk.PADRAO)
if BASCKA:
    with st.sidebar.expander("Parâmetros BASCKA (EMA 34 + SMC)", expanded=False):
        st.caption("Padrões = os do indicador original (Pine). Altere só se precisar; o botão restaura todos.")
        st.button("↺ Restaurar padrões BASCKA", key="rst_bk", on_click=_restaurar, args=(DEF_BK,))
        st.markdown("**EMAs e ângulo**")
        bk_ema = p_slider(st, "Período das EMAs", "bk_ema", 5, 100, DEF_BK["bk_ema"])
        bk_ang_n = p_slider(st, "Candles para medir o ângulo", "bk_ang_n", 1, 20, DEF_BK["bk_ang_n"])
        bk_atr = p_slider(st, "Período do ATR", "bk_atr", 5, 30, DEF_BK["bk_atr"])
        bk_lim_alta = p_slider(st, "Ângulo mínimo de alta (°)", "bk_lim_alta", 5.0, 60.0, DEF_BK["bk_lim_alta"], 1.0)
        bk_lim_baixa = p_slider(st, "Ângulo mínimo de baixa (°)", "bk_lim_baixa", 5.0, 60.0, DEF_BK["bk_lim_baixa"], 1.0)
        st.markdown("**Tendência principal (EMA longa)**")
        bk_filtro_tend = p_check(st, "Exigir tendência principal nas entradas", "bk_filtro_tend", DEF_BK["bk_filtro_tend"])
        bk_ema200 = p_slider(st, "Período da EMA principal", "bk_ema200", 50, 400, DEF_BK["bk_ema200"])
        bk_ema200_n = p_slider(st, "Candles p/ inclinação da EMA principal", "bk_ema200_n", 2, 60, DEF_BK["bk_ema200_n"])
        bk_filtro_ema = p_check(st, "Exigir tendência das EMAs (ângulo)", "bk_filtro_ema", DEF_BK["bk_filtro_ema"])
        st.markdown("**ADX / DMI**")
        bk_filtro_adx = p_check(st, "Exigir ADX mínimo nas entradas", "bk_filtro_adx", DEF_BK["bk_filtro_adx"])
        bk_di = p_slider(st, "Período DI", "bk_di", 2, 30, DEF_BK["bk_di"])
        bk_adx_s = p_slider(st, "Suavização ADX", "bk_adx_s", 2, 30, DEF_BK["bk_adx_s"])
        bk_adx_min = p_slider(st, "ADX mínimo (mercado direcional)", "bk_adx_min", 5.0, 40.0, DEF_BK["bk_adx_min"], 0.5)
        bk_adx_forte = p_slider(st, "ADX de tendência forte", "bk_adx_forte", 10.0, 60.0, DEF_BK["bk_adx_forte"], 0.5)
        st.markdown("**Liquidez, estrutura e FVG**")
        bk_pivot = p_slider(st, "Força dos pivots", "bk_pivot", 1, 10, DEF_BK["bk_pivot"])
        bk_fvg_val = p_slider(st, "Validade do FVG (candles)", "bk_fvg_val", 5, 100, DEF_BK["bk_fvg_val"])
        bk_val_estr = p_slider(st, "Validade da confirmação estrutural (candles)", "bk_val_estr", 5, 100, DEF_BK["bk_val_estr"])
        bk_reteste = p_check(st, "Exigir retorno ao FVG", "bk_reteste", DEF_BK["bk_reteste"])
        st.markdown("**Risco**")
        bk_buf = p_slider(st, "Margem do stop (× ATR)", "bk_buf", 0.0, 1.0, DEF_BK["bk_buf"], 0.05)
        bk_m1 = p_slider(st, "Alvo 1 (× risco)", "bk_m1", 0.5, 4.0, DEF_BK["bk_m1"], 0.1)
        bk_m2 = p_slider(st, "Alvo 2 (× risco)", "bk_m2", 0.5, 6.0, DEF_BK["bk_m2"], 0.1)
        bk_max_stop = p_slider(st, "Distância máxima do stop (× ATR)", "bk_max_stop", 0.25, 4.0, DEF_BK["bk_max_stop"], 0.25)
        st.markdown("**Projeção de cenário (Pine)**")
        bk_hor = p_slider(st, "Horizonte (candles)", "bk_hor", 5, 100, DEF_BK["bk_hor"])
        bk_faixa = p_slider(st, "Amplitude da faixa (× ATR)", "bk_faixa", 0.1, 3.0, DEF_BK["bk_faixa"], 0.05)
        bk_p_ema = p_slider(st, "Peso das EMAs (%)", "bk_p_ema", 0.0, 100.0, DEF_BK["bk_p_ema"], 5.0)
        bk_p_estr = p_slider(st, "Peso da estrutura SMC (%)", "bk_p_estr", 0.0, 100.0, DEF_BK["bk_p_estr"], 5.0)
        bk_p_sweep = p_slider(st, "Peso dos sweeps (%)", "bk_p_sweep", 0.0, 100.0, DEF_BK["bk_p_sweep"], 5.0)
        bk_p_fvg = p_slider(st, "Peso dos FVG (%)", "bk_p_fvg", 0.0, 100.0, DEF_BK["bk_p_fvg"], 5.0)
    MET_P.update(bk_ema=bk_ema, bk_ang_n=bk_ang_n, bk_atr=bk_atr, bk_lim_alta=bk_lim_alta, bk_lim_baixa=bk_lim_baixa,
                 bk_ema200=bk_ema200, bk_ema200_n=bk_ema200_n, bk_filtro_tend=bk_filtro_tend, bk_filtro_adx=bk_filtro_adx,
                 bk_di=bk_di, bk_adx_s=bk_adx_s, bk_adx_min=bk_adx_min, bk_adx_forte=bk_adx_forte, bk_pivot=bk_pivot,
                 bk_fvg_val=bk_fvg_val, bk_filtro_ema=bk_filtro_ema, bk_reteste=bk_reteste, bk_val_estr=bk_val_estr,
                 bk_buf=bk_buf, bk_m1=bk_m1, bk_m2=bk_m2, bk_max_stop=bk_max_stop, bk_hor=bk_hor, bk_faixa=bk_faixa,
                 bk_p_ema=bk_p_ema, bk_p_estr=bk_p_estr, bk_p_sweep=bk_p_sweep, bk_p_fvg=bk_p_fvg)

_tit = ("Parâmetros do SMC (identificações base)" if not (TECNICA or BASCKA)
        else "Gatilhos recentes, Fibonacci e S/R" if BASCKA else "Parâmetros de gatilho, stop e alvos")
with st.sidebar.expander(_tit):
    st.caption("Padrões fixos do modelo; altere só se precisar. O botão restaura todos.")
    st.button("↺ Restaurar padrões", key="rst_smc", on_click=_restaurar,
              args=((DEF_COMUM,) if (TECNICA or BASCKA) else (DEF_COMUM, DEF_SMC)))
    swing_n, atr_n, min_pts, diff_pts, stop_buf, min_dist = (DEF_COMUM[k] for k in
                                                             ("swing_n", "atr_n", "min_pts", "diff_pts", "stop_buf", "min_dist"))
    if not BASCKA:
        swing_n = p_slider(st, "Janela de swing (candles de cada lado)", "swing_n", 2, 6, DEF_COMUM["swing_n"])
    if not (TECNICA or BASCKA):
        ob_look = p_slider(st, "Order Block: busca para trás (candles)", "ob_look", 4, 30, DEF_SMC["ob_look"])
        fvg_min = p_slider(st, "FVG: tamanho mínimo (× ATR)", "fvg_min", 0.0, 0.5, DEF_SMC["fvg_min"], 0.01)
        liq_tol = p_slider(st, "Liquidez: tolerância de topos/fundos iguais (× ATR)", "liq_tol", 0.05, 0.60, DEF_SMC["liq_tol"], 0.05)
    if not BASCKA:
        atr_n = p_slider(st, "Período do ATR", "atr_n", 5, 30, DEF_COMUM["atr_n"])
        min_pts = p_slider(st, "Pontuação mínima (confirmado)", "min_pts", 20, 70, DEF_COMUM["min_pts"])
        diff_pts = p_slider(st, "Vantagem mínima sobre o lado oposto (pontos)", "diff_pts", 0, 30, DEF_COMUM["diff_pts"])
    trig_days = p_slider(st, "Gatilhos: até N candles atrás", "trig_days", 1, 10, DEF_COMUM["trig_days"])
    if not BASCKA:
        stop_buf = p_slider(st, "Margem do stop (× ATR)", "stop_buf", 0.0, 1.0, DEF_COMUM["stop_buf"], 0.05)
    fib_window = p_slider(st, "Janela da perna Fibonacci", "fib_window", 30, 250, DEF_COMUM["fib_window"], 10)
    if not BASCKA:
        min_dist = p_slider(st, "Distância mínima do alvo (× ATR)", "min_dist", 0.2, 2.0, DEF_COMUM["min_dist"], 0.1)
    sr_n = p_slider(st, "Suportes/resistências por lado", "sr_n", 1, 6, DEF_COMUM["sr_n"])
SMC_P = dict(swing_left=swing_n, swing_right=swing_n, min_pts=min_pts, diff_pts=diff_pts, trigger_lookback=trig_days,
             fib_window=fib_window, stop_buffer_atr=stop_buf, min_dist_target_atr=min_dist, sr_count=sr_n, atr_period=atr_n)
if not (TECNICA or BASCKA):
    SMC_P.update(ob_lookback=ob_look, fvg_min_atr=fvg_min, liq_tol_atr=liq_tol)

render_github_panel()
if modo == "Scanner B3":
    render_scanner()
    st.stop()
fonte = p_radio(st.sidebar, "Fonte de dados", "fonte", ["Yahoo Finance", "Arquivo CSV", "Demo (sintético)"], "Yahoo Finance")
df_raw = None
if fonte == "Yahoo Finance":
    ticker = p_text(st.sidebar, "Ticker", "ticker", "PETR4.SA",
                    help="Ex.: PETR4.SA, VALE3.SA, AAPL, BTC-USD, EURUSD=X")
    c1, c2 = st.sidebar.columns(2)
    period = p_select(c1, "Período", "per", ["1y", "2y", "3y", "5y"], "2y")
    interval = p_select(c2, "Intervalo", "intv", ["1d", "1wk"], "1d")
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
if TECNICA:
    show_mm = p_check(st.sidebar, "Médias móveis", "l_mm", True)
    show_cruz = p_check(st.sidebar, "Marcar cruzamentos (MM e MACD)", "l_cruz", True)
    show_struct = show_ob = show_fvg = show_liq = False
elif BASCKA:
    show_mm = p_check(st.sidebar, "EMAs 34 (mín/fech/máx) e EMA principal", "l_mm_bk", True)
    show_cruz = False
    show_ob = False
    show_struct = p_check(st.sidebar, "BOS / CHoCH", "l_struct", True)
    show_fvg = p_check(st.sidebar, "Fair Value Gaps", "l_fvg", True)
    show_liq = p_check(st.sidebar, "Liquidez (BSL/SSL) e Sweeps", "l_liq", True)
else:
    show_mm = p_check(st.sidebar, "Médias móveis", "l_mm_smc", False)
    show_cruz = False
    show_struct = p_check(st.sidebar, "BOS / CHoCH", "l_struct", True)
    show_ob = p_check(st.sidebar, "Order Blocks / Breakers", "l_ob", True)
    show_fvg = p_check(st.sidebar, "Fair Value Gaps", "l_fvg", True)
    show_liq = p_check(st.sidebar, "Liquidez (BSL/SSL) e Sweeps", "l_liq", True)
show_swings = p_check(st.sidebar, "Swings (HH/HL/LH/LL)", "l_swings", False)
show_trig = p_check(st.sidebar, "Gatilhos de entrada", "l_trig", True)
show_ant = p_check(st.sidebar, "  incluir antecipados antigos", "l_ant", False)
show_closed = p_check(st.sidebar, "  mostrar gatilhos encerrados (alvo/stop)", "l_closed", False)
show_path = p_check(st.sidebar, f"Caminho previsto (cenários {NOME_MET})", "l_path", True)
show_cone = p_check(st.sidebar, "Cone de projeção estatística (5–30 pregões)", "l_cone", True)
show_bkproj = p_check(st.sidebar, "Projeção BASCKA (faixa do indicador)", "l_bkproj", True) if BASCKA else False
show_proj = p_check(st.sidebar, f"Projeção 30 dias (S/R {NOME_MET})", "l_proj", False)
show_fib = p_check(st.sidebar, "Alvos Fibonacci", "l_fib", True)
show_fibgrid = p_check(st.sidebar, "Todos os níveis Fibonacci", "l_fibgrid", False)

st.sidebar.markdown("### Visualização")
n_view = p_slider(st.sidebar, "Candles exibidos", "n_view", 60, 400, 150, 10)
max_zones = p_slider(st.sidebar, "Máx. zonas por tipo (menos poluição)", "max_zones", 1, 8, 3)
proj_days = p_slider(st.sidebar, "Projeção (dias corridos)", "proj_days", 10, 60, 30)

prefs_save()

if df_raw is None or len(df_raw) == 0:
    if fonte == "Yahoo Finance":
        st.warning(f"Sem dados para **{ticker.strip()}**: ticker inexistente ou renomeado, sem histórico, "
                   f"ou o Yahoo Finance está indisponível agora. Confira o código (ex.: PETR4.SA) e tente de novo.")
    else:
        st.info("Informe um ticker ou envie um CSV para começar.")
    st.stop()

params = dict(proj_days=proj_days, **SMC_P, **MET_P)
if TECNICA and len(df_raw) < MET_P.get("mm_periodos", (9, 21, 50, 200))[3] + 10:
    st.warning("Histórico curto: a média mais longa ainda não existe e fica de fora da análise.")
try:
    R = run(df_raw, params)
except Exception as e:
    st.error(f"Erro na análise: {e}")
    st.stop()
if (BASCKA and R.get("metodo") != "bascka") or (TECNICA and R.get("metodo") != "tecnica"):
    st.error("A metodologia escolhida precisa de arquivos atualizados no repositório: confira se `smc_engine.py`, "
             "`smc_tecnico.py` e `smc_bascka.py` (todos na raiz) são as versões mais recentes e reinicie o app "
             "(Manage app → Reboot app).")
    st.stop()

if fonte == "Yahoo Finance":
    ativo_nome = ticker.strip().upper().replace(".SA", "")
elif fonte == "Arquivo CSV" and up is not None:
    ativo_nome = up.name.rsplit(".", 1)[0].upper()
else:
    ativo_nome = "DEMO"
df, atr, ev = R["df"], R["atr"], R["ev"]
n = len(df)
price = float(df["Close"].iloc[-1])
a_now = float(atr[-1]) if np.isfinite(atr[-1]) else price * 0.02
v0 = max(0, n - n_view)                      # primeiro candle visível
x_last = df.index[-1]
step = pd.Timedelta(days=7) if (len(df) > 2 and (df.index[-1] - df.index[-2]).days >= 5) else pd.Timedelta(days=1)
x_end = x_last + pd.Timedelta(days=proj_days)
weekly = step >= pd.Timedelta(days=7)
PROJ = R.get("proj")


def h_date(h):
    return x_last + (pd.Timedelta(days=7 * h) if weekly else pd.offsets.BDay(h))


if show_cone and PROJ is not None and len(PROJ["M82"]):
    x_end = max(x_end, h_date(int(PROJ["M82"]["Horizonte"].max())))


def X(i):
    return df.index[min(max(i, 0), n - 1)]


# ------------------------------------------------------------
# CABEÇALHO: GATILHOS RECENTES
# ------------------------------------------------------------
st.title("Análise Técnica (MM + MACD + RSI)" if TECNICA else "BASCKA — EMA 34 + SMC" if BASCKA else "Análise SMC")
tr = R["trend"][-1]
cA, cB, cC, cD = st.columns(4)
cA.metric("Último preço", f"{price:,.2f}")
cB.metric("Tendência (estrutura)", {"ALTA": "Alta ▲", "BAIXA": "Baixa ▼"}.get(tr, "Neutra"))
cC.metric("Pontos compra / venda", f"{ev['pts_alta'].iloc[-1]:.0f} / {ev['pts_baixa'].iloc[-1]:.0f}")
cD.metric("ATR(14)", f"{a_now:,.2f}")

def painel_bascka(R):
    """Painel do indicador BASCKA (equivalente à tabela do Pine) e painel da projeção."""
    b, P, d_ = R["bascka"], R["params"], R["df"]
    f = lambda v: "N/D" if not np.isfinite(v) else f"{v:.1f}"
    la, lb = P["bk_lim_alta"], P["bk_lim_baixa"]
    st_ang = lambda g: "N/D" if not np.isfinite(g) else "ALTA" if g >= la else "BAIXA" if g <= -lb else "LATERAL"
    c_, o_ = float(d_["Close"].iloc[-1]), float(d_["Open"].iloc[-1])
    ec = b["emas"]["close"][-1]
    tp = R["trend"][-1]
    if tp == "ALTA":
        oper = "IMPULSO ALTA" if (c_ > ec and c_ >= o_) else "CORREÇÃO ALTA" if c_ < ec else "TRANSIÇÃO"
    elif tp == "BAIXA":
        oper = "IMPULSO BAIXA" if (c_ < ec and c_ <= o_) else "CORREÇÃO BAIXA" if c_ > ec else "TRANSIÇÃO"
    else:
        oper = "TRANSIÇÃO"
    ad, dp, dm = b["adx"][-1], b["di_mais"][-1], b["di_menos"][-1]
    adx_txt = ("N/D" if not np.isfinite(ad) else f"{ad:.1f} — " + ("lateral/fraco" if ad < P["bk_adx_min"]
               else "em desenvolvimento" if ad < P["bk_adx_forte"] else "tendência forte"))
    rows = [
        (f"EMA {P['bk_ema']} mínima", f"{f(b['ang']['min'][-1])}°", st_ang(b["ang"]["min"][-1])),
        (f"EMA {P['bk_ema']} fechamento", f"{f(b['ang']['close'][-1])}°", st_ang(b["ang"]["close"][-1])),
        (f"EMA {P['bk_ema']} máxima", f"{f(b['ang']['max'][-1])}°", st_ang(b["ang"]["max"][-1])),
        ("Tendência (EMAs)", "COMPRADORA" if b["tend_alta"] else "VENDEDORA" if b["tend_baixa"] else "LATERAL", f"EMA {P['bk_ema']}"),
        ("Liquidez", "AGUARDANDO ALTA" if b["aguardando"] == 1 else "AGUARDANDO BAIXA" if b["aguardando"] == -1 else "SEM SWEEP PENDENTE", f"{len(R['sweeps'])} sweeps"),
        ("Estrutura (BOS/CHoCH)", "ALTA" if b["dir_estr"] == 1 else "BAIXA" if b["dir_estr"] == -1 else "INDEFINIDA", "SMC"),
        ("Operação", "ATIVA" if b["em_operacao"] else "AGUARDANDO", "—"),
        ("Tend. principal", {"ALTA": "ALTA", "BAIXA": "BAIXA"}.get(tp, "NEUTRA"), f"EMA {P['bk_ema200']}"),
        ("Tend. estrutural", "HH + HL" if b["dir_av"] == 1 else "LH + LL" if b["dir_av"] == -1 else "INDEFINIDA", "PIVOTS"),
        ("Tend. operacional", oper, f"EMA {P['bk_ema']}"),
        ("Força ADX", adx_txt, "filtro ligado" if P["bk_filtro_adx"] else "só monitora"),
        ("+DI / -DI", f"{f(dp)} / {f(dm)}", "compradora" if dp > dm else "vendedora" if dm > dp else "equilibrada"),
    ]
    t1 = pd.DataFrame(rows, columns=["BASCKA PRO", "Valor", "Status"])
    last = b["proj"][-1] if b["proj"] else None
    t2 = pd.DataFrame([
        ("Cenário", b["texto"]), ("Força direcional", f"{b['score'] * 100:+.0f}%"),
        (f"Preço central D+{P['bk_hor']}", f"{last['central']:.2f}" if last else "N/D"),
    ], columns=["BASCKA — projeção", "Valor"])
    return t1, t2


if BASCKA and R.get("bascka"):
    with st.expander("📋 Painel BASCKA (ângulos, tendências, ADX, projeção)", expanded=True):
        _c1, _c2 = st.columns([3, 2])
        _t1, _t2 = painel_bascka(R)
        _c1.dataframe(_t1, hide_index=True, width="stretch")
        _c2.dataframe(_t2, hide_index=True, width="stretch")
    _fn = R["bascka"]["funil"]
    _ntrig = len(R["triggers"])
    with st.expander(f"🔎 Diagnóstico BASCKA: por que {'não há gatilhos' if _ntrig == 0 else f'há {_ntrig} gatilho(s)'} no histórico", expanded=(_ntrig == 0)):
        st.markdown(
            f"Etapas da estratégia no histórico carregado ({len(R['df'])} candles): "
            f"**sweeps** {_fn['sweep_ssl']} de fundo (SSL) e {_fn['sweep_bsl']} de topo (BSL) → "
            f"**BOS/CHoCH confirmando** {_fn['conf_alta']} de alta e {_fn['conf_baixa']} de baixa → "
            f"**gatilhos executados: {_ntrig}**.")
        _bl = {k: v for k, v in _fn["bloq"].items() if not k.startswith("Livre")}
        if _bl:
            st.markdown("Candles em que o setup estava pronto (aguardando entrada) e o que barrou, em ordem:")
            st.dataframe(pd.DataFrame(sorted(_bl.items(), key=lambda kv: -kv[1]), columns=["Bloqueio", "Candles"]),
                         hide_index=True, width="stretch")
        st.caption("Um candle pode ser barrado por mais de um motivo ao mesmo tempo. Para ver mais sinais, afrouxe um filtro "
                   "em 'Parâmetros BASCKA': desligar 'Exigir tendência das EMAs (ângulo)' ou 'Exigir retorno ao FVG', ou "
                   "subir a 'Distância máxima do stop'. Isso aumenta a quantidade de sinais, mas também reduz a seletividade.")

ESTADO_ICON = {"ABERTO": "🟢 ABERTO", "ALVO ATINGIDO": "🎯 ALVO ATINGIDO", "INVALIDADO": "❌ INVALIDADO (stop)"}
abertos = sorted([t for t in R["triggers"] if t["estado"] == "ABERTO"], key=lambda t: -t["idx"])
recent = sorted([t for t in R["triggers"] if t["ago"] <= trig_days], key=lambda t: -t["idx"])
fc = R["forecast"]

if abertos:
    st.success(f"**Gatilho de entrada: JÁ OCORREU e segue em aberto** ({len(abertos)} em andamento, "
               f"nenhum alvo ou stop atingido ainda).", icon="✅")
elif recent:
    st.info(f"Gatilho ocorreu nos últimos {trig_days} candles, mas já foi encerrado (alvo ou stop). "
            f"Não há entrada em aberto.", icon="ℹ️")
else:
    st.warning(f"**Gatilho de entrada: NÃO ocorreu** nos últimos {trig_days} candles e não há nenhum em aberto.",
               icon="⏳")

mostrar = abertos + [t for t in recent if t["estado"] != "ABERTO"]
for t in mostrar:
    quando = "hoje" if t["ago"] == 0 else f"{t['ago']} candle(s) atrás"
    msg = (f"**{t['dir']} {t['tipo'].lower()}** em {t['data']:%d/%m/%Y} ({quando}) — "
           f"zona: {t['zona']} · entrada {t['entry']:,.2f} · stop {t['stop']:,.2f} "
           f"({t['risk_pct']:.1f}%) · ")
    if t["t1"]:
        msg += f"alvo 1 {t['t1'][1]:,.2f} (Fib {t['t1'][0]}, RR {t['rr1']:.1f})"
    if t["t2"]:
        msg += f" · alvo 2 {t['t2'][1]:,.2f} (Fib {t['t2'][0]}, RR {t['rr2']:.1f})"
    msg += f" · **{ESTADO_ICON[t['estado']]}**"
    if t["estado"] == "ABERTO":
        (st.success if t["dir"] == "COMPRA" else st.error)(msg, icon="🟢" if t["dir"] == "COMPRA" else "🔴")
    else:
        st.markdown(f"<div style='opacity:.55;font-size:.9rem'>{msg}</div>", unsafe_allow_html=True)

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


def setas(t):
    """Pinta as setas dos rotulos: ↑/▲ verde, ↓/▼ vermelho."""
    for a_, c_ in (("↑", UP), ("▲", UP), ("↓", DN), ("▼", DN)):
        t = t.replace(a_, f'<span style="color:{c_}">{a_}</span>')
    return t


def label(x, y, text, color, xanchor="left", size=10, bg=True):
    annots.append(dict(x=x, y=y, xref="x", yref="y", text=setas(text), showarrow=False,
                       xanchor=xanchor, yanchor="middle", font=dict(color=color, size=size),
                       bgcolor=LABEL_BG if bg else None, borderpad=1))


def near(lo, hi, k=6.0):
    return zone_d(lo, hi) <= k * a_now


def zone_d(lo, hi):
    return eng.zone_dist(lo, hi, price)


# EMAs BASCKA
if BASCKA and show_mm and R.get("bascka"):
    _e = R["bascka"]["emas"]
    for _k, _nm, _cor, _w in (("min", f"EMA{R['params']['bk_ema']} mín.", "#e53935", 1.2), ("close", f"EMA{R['params']['bk_ema']} fech.", "#fdd835", 1.8),
                              ("max", f"EMA{R['params']['bk_ema']} máx.", "#76ff03", 1.2), ("ema200", f"EMA{R['params']['bk_ema200']}", "#2979ff", 2.2)):
        fig.add_trace(go.Scatter(x=vis.index, y=_e[_k][v0:], mode="lines", name=_nm, line=dict(color=_cor, width=_w),
                                 hovertemplate=_nm + ": %{y:.2f}<extra></extra>"), row=1, col=1)
# Médias móveis e cruzamentos
IND = R.get("ind") or tec.indicadores(df)
MM_CORES = ["#fdd835", "#fb8c00", "#42a5f5", "#ab47bc"]
if show_mm and not BASCKA:
    for i_, (k_, s_) in enumerate(IND["ma"].items()):
        fig.add_trace(go.Scatter(x=vis.index, y=s_.iloc[v0:], mode="lines", name=f"MM{k_}",
                                 line=dict(color=MM_CORES[i_], width=1.6 if i_ < 2 else 2.2),
                                 hovertemplate=f"MM{k_}: %{{y:.2f}}<extra></extra>"), row=1, col=1)
if show_cruz:
    for c in [x_ for x_ in R.get("cruzamentos", []) if x_["idx"] >= v0][-10:]:
        up_ = c["dir"] == "ALTA"
        fig.add_trace(go.Scatter(x=[df.index[c["idx"]]], y=[df["Low"].iloc[c["idx"]] if up_ else df["High"].iloc[c["idx"]]],
                                 mode="markers+text", text=[c["nome"]], textposition="bottom center" if up_ else "top center",
                                 textfont=dict(size=9, color=UP if up_ else DN),
                                 marker=dict(symbol="triangle-up" if up_ else "triangle-down", size=9, color=UP if up_ else DN),
                                 showlegend=False, hoverinfo="skip"), row=1, col=1)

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
        label(x0, (f["lo"] + f["hi"]) / 2, "FVG" + ("↑" if f["tipo"] == "BULL" else "↓"), col, "left", 9, bg=False)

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

# Gatilhos: abertos em cor; encerrados (alvo/stop) so se pedido, em cinza
GREYC = "#78909c"
if show_trig:
    tv = [t for t in R["triggers"] if t["idx"] >= v0]

    def visivel(t):
        if t["estado"] == "ABERTO":
            return t["tipo"] == "CONFIRMADO" or show_ant or t["ago"] <= trig_days
        return show_closed

    for estado in ("ABERTO", "ENCERRADO"):
        for dr in ("COMPRA", "VENDA"):
            sel = [t for t in tv if visivel(t) and t["dir"] == dr
                   and (t["estado"] == "ABERTO") == (estado == "ABERTO")]
            if not sel:
                continue
            buy = dr == "COMPRA"
            cor = (UP if buy else DN) if estado == "ABERTO" else GREYC
            fig.add_trace(go.Scatter(
                x=[t["data"] for t in sel],
                y=[df["Low"].iloc[t["idx"]] - 0.5 * atr[t["idx"]] if buy else df["High"].iloc[t["idx"]] + 0.5 * atr[t["idx"]] for t in sel],
                mode="markers",
                marker=dict(symbol=("triangle-up" if buy else "triangle-down"), size=13 if estado == "ABERTO" else 9,
                            color=cor, opacity=1 if estado == "ABERTO" else .6, line=dict(width=1, color=cor)),
                name=f"{dr.title()} " + ("em aberto" if estado == "ABERTO" else "encerrado"),
                hovertext=[f"{t['dir']} {t['tipo']} · {t['zona']}<br>Entrada {t['entry']:.2f} · Stop {t['stop']:.2f}"
                           f"<br>Pontos {t['pts']:.0f} · {ESTADO_ICON[t['estado']]}<br>{t['status']}" for t in sel],
                hoverinfo="text"), row=1, col=1)
    # encerrados: riscar o trecho entrada -> fim
    if show_closed:
        for t in tv:
            if t["estado"] != "ABERTO" and t["end_idx"] is not None:
                shapes.append(dict(type="line", xref="x", yref="y", x0=t["data"], x1=X(t["end_idx"]),
                                   y0=t["entry"], y1=t["entry"], line=dict(color=GREYC, width=1, dash="dot")))
                fig.add_trace(go.Scatter(x=[X(t["end_idx"])], y=[t["entry"]], mode="text",
                                         text=["🎯" if t["estado"] == "ALVO ATINGIDO" else "✖"],
                                         showlegend=False, hoverinfo="skip"), row=1, col=1)
    # plano dos gatilhos em aberto (entrada, stop, alvos)
    xx = x_end if show_proj else x_last
    for k, t in enumerate(abertos[:3]):
        main_ = k == 0
        cor = UP if t["dir"] == "COMPRA" else DN
        w = 1.4 if main_ else 0.8
        hline(t["data"], xx, t["entry"], BLUE, "solid", w)
        hline(t["data"], xx, t["stop"], "#e53935", "dot", w)
        for tg, nm in ((t["t1"], "T1"), (t["t2"], "T2")):
            if tg:
                hline(t["data"], xx, tg[1], cor, "dash", w)
        if main_:
            xm = x_last + (x_end - x_last) * 0.5
            label(xm, t["entry"], f"Entrada {t['entry']:.2f}", BLUE, "center")
            label(xm, t["stop"], f"Stop {t['stop']:.2f}", "#e53935", "center")
            for tg, nm in ((t["t1"], "T1"), (t["t2"], "T2")):
                if tg:
                    label(xm, tg[1], f"{nm} {tg[1]:.2f}", cor, "center")

# Projeção de S/R (SMC)
if show_proj:
    shapes.append(dict(type="rect", xref="x", yref="paper", x0=x_last, x1=x_end, y0=0.2, y1=1,
                       fillcolor=OVL, opacity=0.03, line=dict(width=0), layer="below"))
    for lv in R["sr"]:
        col = UP if lv["lado"] == "S" else DN
        hline(x_last, x_end, lv["preco"], col, "dashdot", 1.5)
        nm_ = lv["nome"] if len(lv["nome"]) <= 26 else lv["nome"][:25] + "…"
        label(x_end, lv["preco"], f"{lv['rot']} {lv['preco']:.2f} · {nm_}", col, "left", 9)

# Caminho previsto (cenarios)
if show_path:
    for key, cor, dash, w, nome in (("alt", ALT_C, "dot", 2.5, "Cenário alternativo"),
                                    ("main", None, "solid", 3.5, "Cenário principal")):
        sc = fc[key]
        if len(sc["pts"]) < 2:
            continue
        c_ = cor or MAIN_C
        seta = "▲" if sc["dir"] == "ALTA" else "▼"
        fig.add_trace(go.Scatter(
            x=[p[0] for p in sc["pts"]], y=[p[1] for p in sc["pts"]], mode="lines+markers",
            line=dict(color=c_, width=w, dash=dash), marker=dict(size=7, color=c_),
            name=f"{nome} {seta}",
            hovertext=[f"{nome}<br>{p[0]:%d/%m} · {p[1]:.2f}" for p in sc["pts"]], hoverinfo="text"),
            row=1, col=1)
        label(sc["pts"][-1][0], sc["pts"][-1][1], f"{nome} {seta}", c_, "left", 9)

# Projeção BASCKA (modulo 12 do Pine): linha central e faixa
if show_bkproj and R.get("bascka") and R["bascka"]["proj"]:
    _pj = R["bascka"]["proj"]
    _xs = [x_last] + [h_date(r["passo"]) for r in _pj]
    fig.add_trace(go.Scatter(x=_xs, y=[price] + [r["sup"] for r in _pj], mode="lines", line=dict(width=1, dash="dash", color="rgba(76,175,80,.7)"),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=_xs, y=[price] + [r["inf"] for r in _pj], mode="lines", line=dict(width=1, dash="dash", color="rgba(229,57,53,.7)"),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=_xs, y=[price] + [r["central"] for r in _pj], mode="lines", line=dict(width=2, color="#00e5ff"),
                             name=f"Projeção BASCKA ({R['bascka']['texto'].title()})",
                             hovertext=["Hoje"] + [f"D+{r['passo']}: {r['central']:.2f} (faixa {r['inf']:.2f} – {r['sup']:.2f})" for r in _pj],
                             hoverinfo="text"), row=1, col=1)

# Cone de projecao estatistica (modelo 8.2: preco base e faixa +-1 desvio)
if show_cone and PROJ is not None and len(PROJ["M82"]):
    m = PROJ["M82"]
    xs = [x_last] + [h_date(int(h)) for h in m["Horizonte"]]
    base = [price] + list(m["Preco_Base"])
    hi_ = [price] + list(m["Preco_Otimista"])
    lo_ = [price] + list(m["Preco_Pessimista"])
    fig.add_trace(go.Scatter(x=xs, y=hi_, mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=xs, y=lo_, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(179,157,219,.20)", name="Faixa ±1σ (8.2)",
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=xs, y=base, mode="lines+markers+text", line=dict(color="#b39ddb", width=2.5, dash="dash"),
        marker=dict(size=6, color="#b39ddb"), name="Preço base (8.2)",
        text=[""] + [f"{int(h)}p" for h in m["Horizonte"]], textposition="top center",
        textfont=dict(size=9, color="#b39ddb"),
        hovertext=["Hoje"] + [f"{int(r.Horizonte)} pregões · base {r.Preco_Base:.2f}<br>faixa {r.Preco_Pessimista:.2f} – "
                              f"{r.Preco_Otimista:.2f}<br>P(alta) {r.Probabilidade_Alta:.0f}%" for r in m.itertuples()],
        hoverinfo="text"), row=1, col=1)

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

annots.append(dict(text=f"<b>{ativo_nome}</b>", xref="paper", yref="paper", x=0.40, y=0.58,
                   showarrow=False, font=dict(size=110, color=WM), xanchor="center", yanchor="middle"))
fig.update_layout(shapes=shapes, annotations=annots, height=760, template=TEMPLATE,
                  margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                  legend=dict(orientation="h", y=1.02, x=0, font=dict(color=FG)), hovermode="closest", dragmode="pan",
                  paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=FG))
fig.update_xaxes(gridcolor=GRID)
fig.update_yaxes(gridcolor=GRID)
fig.update_xaxes(range=[vis.index[0], x_end + pd.Timedelta(days=int(proj_days * 0.9))])
ymin = vis["Low"].min()
ymax = vis["High"].max()
pad = (ymax - ymin) * 0.06
ys = [ymin, ymax] + [lv["preco"] for lv in R["sr"]]
if show_path:
    ys += [p[1] for k in ("main", "alt") for p in fc[k]["pts"]]
if show_cone and PROJ is not None and len(PROJ["M82"]):
    ys += list(PROJ["M82"]["Preco_Otimista"]) + list(PROJ["M82"]["Preco_Pessimista"])
if show_bkproj and R.get("bascka") and R["bascka"]["proj"]:
    ys += [r["sup"] for r in R["bascka"]["proj"]] + [r["inf"] for r in R["bascka"]["proj"]]
if fib and show_fib:
    ys += [v for _, v in fib["alvo_up"] + fib["alvo_dn"]]
fig.update_yaxes(range=[min(ys) - pad, max(ys) + pad], row=1, col=1)
# fins de semana ocultos so em dados diarios de ativos que nao negociam sabado/domingo
if step == pd.Timedelta(days=1) and not (df.index.day_of_week >= 5).any():
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
SNAP_ATUAL = snp.build_snapshot(R, ativo_nome)
_c1, _c2 = st.columns([5, 2])
_c1.caption("📷 Câmera na barra do gráfico = imagem PNG · botão ao lado = print dos dados (cone, cenários, gatilhos, níveis) "
            "para conferir depois na aba **Verificação**.")
_c2.download_button("📸 Salvar print da análise", data=snp.to_json(SNAP_ATUAL), width="stretch",
                    file_name=f"print_{ativo_nome}_{pd.Timestamp(SNAP_ATUAL['t0']):%Y%m%d}.json", mime="application/json",
                    help="Baixa um arquivo com a análise de hoje. Carregue-o na aba Verificação nos próximos dias.")
st.plotly_chart(fig, width='stretch', config=dict(
    scrollZoom=True, displaylogo=False, displayModeBar=True,
    toImageButtonOptions=dict(format="png", scale=2, filename=f"{ativo_nome}_{pd.Timestamp(SNAP_ATUAL['t0']):%Y%m%d}")))

# ------------------------------------------------------------
# TABELAS
# ------------------------------------------------------------
ABAS = ["Caminho previsto", "Alvos Fibonacci", "Suportes e resistências projetados", "Histórico de gatilhos",
        "Verificação (print)", "Comparar imagens", "Indicadores (MM/MACD/RSI)"]
# Seleção guardada no session_state (st.tabs volta para a 1a aba a cada envio de arquivo/recarga)
st.session_state.setdefault("aba_sel", ABAS[0])
if st.session_state["aba_sel"] not in ABAS:
    st.session_state["aba_sel"] = ABAS[0]
aba_sel = st.radio("Seção", ABAS, horizontal=True, key="aba_sel", label_visibility="collapsed")
if aba_sel == ABAS[0]:
    if BASCKA and R.get("bascka") and R["bascka"]["proj"]:
        _b = R["bascka"]
        st.markdown(f"**Projeção do indicador BASCKA:** {_b['texto']} · força direcional {_b['score'] * 100:+.0f}% "
                    f"· estrutura {'alta' if _b['dir_estr'] == 1 else 'baixa' if _b['dir_estr'] == -1 else 'indefinida'} "
                    f"· {'aguardando sweep de alta' if _b['aguardando'] == 1 else 'aguardando sweep de baixa' if _b['aguardando'] == -1 else 'sem sweep pendente'}")
        _rows = [{"Passo": f"D+{r['passo']}", "Data estimada": h_date(r["passo"]).strftime("%d/%m/%Y"), "Central": round(r["central"], 2),
                  "Faixa": f"{r['inf']:.2f} – {r['sup']:.2f}"} for r in _b["proj"] if r["passo"] in (1, 5, 10, 15, 20) or r["passo"] == len(_b["proj"])]
        st.dataframe(pd.DataFrame(_rows), hide_index=True, width="stretch")
        st.caption("Reprodução da projeção do Pine: inclinação da EMA + pontuação do cenário, suavizada; faixa = ATR × amplitude × √passo.")
        st.markdown("---")
    m, al = fc["main"], fc["alt"]
    st.markdown(f"**Cenário principal: {'ALTA ▲' if m['dir'] == 'ALTA' else 'BAIXA ▼'}** — base: {m['motivo']}.")
    rows = [{"Etapa": i, "Data estimada": p[0].strftime("%d/%m/%Y"), "Preço": round(p[1], 2),
             "Variação %": round((p[1] / price - 1) * 100, 2)} for i, p in enumerate(m["pts"][1:], 1)]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    else:
        st.caption("Sem níveis à frente nessa direção.")
    st.markdown(f"**Cenário alternativo: {'ALTA ▲' if al['dir'] == 'ALTA' else 'BAIXA ▼'}** (se o principal falhar).")
    rows = [{"Etapa": i, "Data estimada": p[0].strftime("%d/%m/%Y"), "Preço": round(p[1], 2),
             "Variação %": round((p[1] / price - 1) * 100, 2)} for i, p in enumerate(al["pts"][1:], 1)]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption("O caminho liga, em ordem, os próximos níveis SMC e Fibonacci na direção do viés, "
               "com ritmo de 0,25 ATR por candle. É um roteiro de níveis, não uma previsão estatística; "
               "as datas são estimativas.")
    st.markdown("---")
    st.markdown(f"**Como o cenário principal foi decidido** (saldo {fc['saldo']:+d}):")
    for nome, v, w in fc["votos"]:
        st.markdown(f"- {nome}: {'🟢 alta' if v > 0 else '🔴 baixa' if v < 0 else '⚪ neutro'}" + (f" (peso {w})" if w > 1 else ""))
    if PROJ is None:
        st.info(R.get("proj_err") or "Projeção estatística indisponível.")
    else:
        st.markdown("**Projeção estatística por horizonte (pregões)**")
        m8, m81, m82 = PROJ["M8"], PROJ["M81"], PROJ["M82"]
        rows = []
        for h in m82["Horizonte"]:
            r2 = m82[m82["Horizonte"] == h].iloc[0]
            r8 = m8[m8["Horizonte_Pregoes"] == h].iloc[0]
            r81 = m81[m81["Horizonte"] == h].iloc[0]
            rows.append({"Horizonte": int(h), "Data est.": h_date(int(h)).strftime("%d/%m/%Y"),
                         "8.2 base": round(r2["Preco_Base"], 2), "8.2 faixa": f"{r2['Preco_Pessimista']:.2f} – {r2['Preco_Otimista']:.2f}",
                         "8.2 P(alta)": f"{r2['Probabilidade_Alta']:.0f}%",
                         "8.1 base": round(r81["Cenario_Base"], 2), "8.1 P(alta)": f"{r81['Probabilidade_Alta_%']:.0f}%",
                         "8 base": round(r8["Cenario_Base"], 2), "8 P(alta)": f"{r8['Probabilidade_Alta']:.0f}%"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        d83 = PROJ["M83_atual"]
        st.markdown(f"**Reversão / confirmação (módulo 8.3):** sinal **{d83['Sinal']}** ({d83['Tipo_Sinal']}) · "
                    f"pontos alta {d83['Pontos_Alta']:.0f} / baixa {d83['Pontos_Baixa']:.0f} · RSI {d83['RSI']:.0f} · "
                    f"ADX {d83['ADX']:.0f} · estrutura alta/baixa: {d83['Estrutura_Alta']}/{d83['Estrutura_Baixa']} · "
                    f"divergência alta/baixa: {'sim' if d83['Divergencia_Alta'] else 'não'}/{'sim' if d83['Divergencia_Baixa'] else 'não'}")
        st.caption("Modelo 8.2 (EMAs 9/21/50/200, RSI, MACD, ADX, volume) é o que desenha o cone; 8.1 e 8 aparecem para comparação. "
                   "A faixa é ±1 desvio da volatilidade de 60 pregões. As probabilidades vêm da distribuição normal do drift; "
                   "não foram validadas por backtest aqui.")
if aba_sel == ABAS[1]:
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
if aba_sel == ABAS[2]:
    rows = [{"Nível": lv["rot"], "Tipo": "Suporte" if lv["lado"] == "S" else "Resistência",
             "Preço": round(lv["preco"], 2), "Distância %": round((lv["preco"] / price - 1) * 100, 2),
             "Confluência": lv["nome"], "Peso": round(lv["peso"], 1)} for lv in R["sr"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption("Níveis agrupam OB/Breaker ativos, FVG abertos, pools de liquidez, topos/fundos e coincidência com Fibonacci; "
               "ranqueados por peso e proximidade.")
if aba_sel == ABAS[3]:
    rows = []
    for t in sorted(R["triggers"], key=lambda t: -t["idx"])[:40]:
        rows.append({"Data": t["data"].strftime("%d/%m/%Y"), "Há (candles)": t["ago"], "Direção": t["dir"],
                     "Tipo": t["tipo"], "Zona": t["zona"], "Pontos": round(t["pts"]),
                     "Entrada": round(t["entry"], 2), "Stop": round(t["stop"], 2),
                     "Alvo 1": round(t["t1"][1], 2) if t["t1"] else None,
                     "Alvo 2": round(t["t2"][1], 2) if t["t2"] else None,
                     "RR1": round(t["rr1"], 2) if t["rr1"] else None, "Estado": ESTADO_ICON[t["estado"]], "Detalhe": t["status"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption("A coluna Situação apenas informa o que o preço fez após o gatilho; não é um backtest.")

if aba_sel == ABAS[4]:
    st.markdown("**Conferir se a análise estava certa.** Compara o que o app previu num dia com os candles que vieram depois.")
    origem = st.radio("Origem do print", ["Voltar no tempo (replay)", "Arquivo de print salvo"], horizontal=True, key="ver_origem")
    snap_c, erro_c = None, None
    if origem.startswith("Voltar"):
        N = st.slider("Refazer a análise como estaria N candles atrás", 5, 90, 20, key="ver_n",
                      help="O motor é causal: usa só os dados até aquela data, como o app mostraria na época.")
        if len(df) - N < 80:
            erro_c = "Histórico insuficiente para voltar tanto. Escolha um N menor ou um período maior."
        else:
            try:
                R_old = run(df_raw.iloc[:-N] if len(df_raw) > N else df_raw, params)
                snap_c = snp.build_snapshot(R_old, ativo_nome)
            except Exception as ex:
                erro_c = f"Não foi possível refazer a análise: {ex}"
    else:
        up_p = st.file_uploader("Arquivo de print (.json) baixado com “📸 Salvar print da análise”", type="json", key="ver_up")
        if up_p is not None:
            try:
                snap_c = snp.from_json(up_p.getvalue())
                if snap_c.get("ativo") and snap_c["ativo"] != ativo_nome:
                    st.warning(f"O print é de **{snap_c['ativo']}**, mas o ativo aberto é **{ativo_nome}**. "
                               f"Abra o mesmo ativo para comparar.")
                    snap_c = None
            except Exception as ex:
                erro_c = f"Arquivo inválido: {ex}"
        else:
            st.info("Envie um print salvo anteriormente. Os candles novos vêm do Yahoo Finance (ou do CSV aberto).")
    if erro_c:
        st.error(erro_c)
    if snap_c is not None:
        cmp = snp.compare(df, snap_c)
        t0_ = pd.Timestamp(snap_c["t0"])
        if cmp["n_after"] == 0:
            st.info(f"O print é de {t0_:%d/%m/%Y} e ainda não há candles depois dele. Volte mais tarde.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Print de", f"{t0_:%d/%m/%Y}")
            m2.metric("Candles depois", cmp["n_after"])
            m3.metric("Variação real", f"{cmp['ret'] * 100:+.2f}%")
            tot = cmp["ok"] + cmp["erro"]
            m4.metric("Acertos / erros", f"{cmp['ok']} / {cmp['erro']}" + (f" ({cmp['ok'] / tot * 100:.0f}%)" if tot else ""))
            figc = snp.figura(df, snap_c, cmp, dict(UP=UP, DN=DN, FG=FG, BG=BG, GRID=GRID, TEMPLATE=TEMPLATE, MAIN=MAIN_C, ALT=ALT_C))
            figc.add_annotation(text=f"<b>{ativo_nome}</b>", xref="paper", yref="paper", x=0.4, y=0.55, showarrow=False,
                                font=dict(size=90, color=WM))
            st.plotly_chart(figc, width="stretch", config=dict(scrollZoom=True, displaylogo=False))
            st.dataframe(pd.DataFrame(cmp["itens"]), hide_index=True, width="stretch")
            st.caption("Pontuam como acerto/erro: direção do cenário, faixa do cone, gatilhos (alvo ou stop) e níveis do cenário "
                       "com prazo vencido. Alvos Fibonacci e S/R aparecem só como informação. É a conferência de UMA análise, "
                       "não um backtest: poucos candles ou uma única amostra não provam que o método funciona.")

if aba_sel == ABAS[5]:
    st.markdown("**Compare dois prints de imagem** do gráfico (PNG ou JPG, por exemplo os gerados pela câmera do gráfico).")
    ca, cb = st.columns(2)
    fa = ca.file_uploader("Antes (print mais antigo)", type=["png", "jpg", "jpeg", "webp"], key="img_a")
    fb = cb.file_uploader("Depois (print mais recente)", type=["png", "jpg", "jpeg", "webp"], key="img_b")
    if fa is not None and fb is not None:
        try:
            A, B = imgs.abrir(fa.getvalue()), imgs.abrir(fb.getvalue())
        except Exception as ex:
            st.error(f"Não consegui abrir uma das imagens: {ex}")
            A = B = None
        if A is not None:
            modo_i = st.radio("Modo", ["Lado a lado", "Sobreposição", "Diferença"], horizontal=True, key="img_modo")
            if imgs.tamanhos_diferentes(A, B):
                st.warning(f"As imagens têm tamanhos diferentes ({A.width}×{A.height} e {B.width}×{B.height}). Na sobreposição "
                           f"e na diferença a segunda é esticada ao tamanho da primeira, o que desalinha o gráfico. "
                           f"Para comparar bem, gere os dois prints com o mesmo tamanho de tela e o mesmo zoom.")
            if modo_i == "Lado a lado":
                c1, c2 = st.columns(2)
                c1.image(A, caption="Antes", width="stretch")
                c2.image(B, caption="Depois", width="stretch")
            elif modo_i == "Sobreposição":
                alfa = st.slider("Mistura: 0 = só o Antes · 100 = só o Depois", 0, 100, 50, key="img_alpha")
                st.image(imgs.misturar(A, B, alfa / 100), width="stretch")
                st.caption("Arraste o controle para alternar entre os dois prints no mesmo lugar.")
            else:
                st.image(imgs.diferenca(A, B), width="stretch")
                st.caption(f"Preto = igual; claro ou colorido = mudou. Cerca de {imgs.percentual_mudado(A, B):.1f}% da imagem mudou. "
                           f"O candle novo aparece como a diferença no lado direito.")
    elif fa is not None or fb is not None:
        st.info("Falta enviar a segunda imagem.")
    else:
        st.info("Envie o print antigo e o novo. Para conferir acertos e erros automaticamente, use a aba **Verificação (print)** "
                "com o arquivo .json.")

st.caption("Ferramenta educacional, não é recomendação de investimento.")

if aba_sel == ABAS[6]:
    if BASCKA and R.get("bascka"):
        _t1, _t2 = painel_bascka(R)
        st.dataframe(_t1, hide_index=True, width="stretch")
        st.dataframe(_t2, hide_index=True, width="stretch")
        st.markdown("---")
    _p = R["params"] if TECNICA else {}
    st.markdown(f"**MACD ({_p.get('macd_r', 12)}, {_p.get('macd_l', 26)}, {_p.get('macd_s', 9)}) e RSI ({_p.get('rsi_n', 14)})** "
                "com os últimos candles exibidos. Cruzamentos das duas primeiras médias e do MACD entram como gatilhos na metodologia Técnica.")
    xi = df.index[v0:]
    f2 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.06,
                       subplot_titles=("MACD", "RSI"))
    hv = IND["hist"].iloc[v0:]
    f2.add_trace(go.Bar(x=xi, y=hv, marker_color=np.where(hv >= 0, UP, DN), opacity=.55, name="Histograma"), row=1, col=1)
    f2.add_trace(go.Scatter(x=xi, y=IND["macd"].iloc[v0:], name="MACD", line=dict(color="#42a5f5", width=1.6)), row=1, col=1)
    f2.add_trace(go.Scatter(x=xi, y=IND["sig"].iloc[v0:], name="Sinal", line=dict(color="#fb8c00", width=1.6)), row=1, col=1)
    f2.add_trace(go.Scatter(x=xi, y=IND["rsi"].iloc[v0:], name="RSI", line=dict(color="#ab47bc", width=1.8)), row=2, col=1)
    for y_, c_ in ((_p.get("rsi_sobrec", 70), DN), (50, GREY), (_p.get("rsi_sobrev", 30), UP)):
        f2.add_hline(y=y_, line_dash="dot", line_color=c_, opacity=.6, row=2, col=1)
    f2.update_yaxes(range=[0, 100], row=2, col=1)
    f2.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])] if not weekly else [])
    f2.update_layout(template=TEMPLATE, height=520, margin=dict(l=10, r=10, t=30, b=10),
                     paper_bgcolor=BG, plot_bgcolor=BG, legend=dict(orientation="h", y=1.08))
    st.plotly_chart(f2, width="stretch")
    r_ = float(IND["rsi"].iloc[-1]); m_ = float(IND["hist"].iloc[-1])
    st.caption(f"RSI atual {r_:.0f} ({'sobrecomprado' if r_ > 70 else 'sobrevendido' if r_ < 30 else 'zona neutra'}); "
               f"histograma MACD {'positivo' if m_ > 0 else 'negativo'}.")

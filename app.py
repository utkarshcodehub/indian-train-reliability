import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="TrainIQ — Indian Railway Reliability",
    page_icon="🚂",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Inter:wght@400;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] { background-color: #070d1f; color: #e8e8e8; }
[data-testid="stAppViewContainer"] { background: #070d1f; }
[data-testid="stHeader"] { background: transparent; }
h1,h2,h3 { font-family: 'Inter', sans-serif; }

.board-title {
    font-family: 'Share Tech Mono', monospace;
    font-size: 2.4rem; color: #f5a623;
    letter-spacing: 4px; text-align: center;
    text-shadow: 0 0 20px rgba(245,166,35,0.4);
    margin-bottom: 4px;
}
.board-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem; color: #6b7a99;
    text-align: center; letter-spacing: 2px;
    margin-bottom: 32px;
}
.section-header {
    font-family: 'Share Tech Mono', monospace;
    color: #f5a623; font-size: 0.8rem;
    letter-spacing: 3px;
    border-bottom: 1px solid #1e2d54;
    padding-bottom: 8px; margin: 24px 0 16px 0;
}
.ticker-row {
    background: #0d1530; border: 1px solid #1e2d54;
    border-left: 4px solid #f5a623; border-radius: 6px;
    padding: 14px 18px; margin-bottom: 10px;
    font-family: 'Share Tech Mono', monospace;
}
.grade-badge {
    display: inline-block; font-family: 'Share Tech Mono', monospace;
    font-size: 2rem; font-weight: bold;
    width: 60px; height: 60px; line-height: 60px;
    text-align: center; border-radius: 8px;
}
.grade-A { background:#0d2e1a; color:#2ecc71; border:2px solid #2ecc71; }
.grade-B { background:#1a2e0d; color:#a8e063; border:2px solid #a8e063; }
.grade-C { background:#2e2a0d; color:#f5c842; border:2px solid #f5c842; }
.grade-D { background:#2e1a0d; color:#f5a623; border:2px solid #f5a623; }
.grade-F { background:#2e0d0d; color:#e74c3c; border:2px solid #e74c3c; }
.metric-card {
    background:#0d1530; border:1px solid #1e2d54;
    border-radius:8px; padding:16px; text-align:center;
}
.metric-val { font-family:'Share Tech Mono',monospace; font-size:1.8rem; color:#f5a623; }
.metric-label { font-size:0.72rem; color:#6b7a99; letter-spacing:1px; text-transform:uppercase; margin-top:4px; }
.station-badge {
    display:inline-block; background:#1e2d54; color:#f5a623;
    font-family:'Share Tech Mono',monospace; font-size:0.75rem;
    padding:2px 8px; border-radius:4px; margin:2px;
}
div[data-testid="stTextInput"] input {
    background:#0d1530; border:1px solid #1e2d54;
    color:#e8e8e8; font-family:'Share Tech Mono',monospace; border-radius:6px;
}
.stButton > button {
    background:#f5a623; color:#070d1f;
    font-family:'Share Tech Mono',monospace; font-weight:bold;
    border:none; border-radius:6px; padding:8px 24px; letter-spacing:2px;
}
.stButton > button:hover { background:#ffc04d; color:#070d1f; }
.stTabs [data-baseweb="tab"] {
    font-family:'Share Tech Mono',monospace; color:#6b7a99; background:#0d1530;
}
.stTabs [aria-selected="true"] { color:#f5a623 !important; border-bottom:2px solid #f5a623 !important; }
[data-testid="stDataFrame"] { background:#0d1530; }
</style>
""", unsafe_allow_html=True)


# ── Load & clean ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("train_delay_data.csv")
    df.columns = df.columns.str.strip()
    num_cols = ['average_delay_minutes', 'pct_right_time',
                'pct_slight_delay', 'pct_significant_delay', 'pct_cancelled_unknown']
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['train_number'] = df['train_number'].astype(str).str.strip()
    df['station_name'] = df['station_name'].str.strip()
    df['station_code'] = df['station_code'].str.strip().str.upper()
    # Drop rows where data is clearly garbage
    df = df[df['pct_cancelled_unknown'] < 80]
    df = df[df['average_delay_minutes'].notna()]
    return df


# ── Scoring ───────────────────────────────────────────────────────────────────
def compute_score(tdf):
    avg_delay = tdf['average_delay_minutes'].mean()
    pct_rt    = tdf['pct_right_time'].mean()
    pct_sig   = tdf['pct_significant_delay'].mean()
    score = pct_rt - (pct_sig * 0.3) - (min(avg_delay, 60) / 60 * 10)
    score = max(0, min(100, score))
    grade = 'A' if score >= 80 else 'B' if score >= 65 else 'C' if score >= 50 else 'D' if score >= 35 else 'F'
    return round(score, 1), grade, round(avg_delay, 1), round(pct_rt, 1), round(pct_sig, 1)


@st.cache_data
def compute_station_dna(_df):
    s = _df.groupby(['station_code', 'station_name']).agg(
        avg_delay=('average_delay_minutes', 'mean'),
        trains_tracked=('train_number', 'nunique'),
        avg_on_time=('pct_right_time', 'mean')
    ).reset_index().round(1)
    return s.sort_values('avg_delay', ascending=False)


@st.cache_data
def compute_all_scores(_df):
    rows = []
    for tn, tdf in _df.groupby('train_number'):
        if len(tdf) < 3:
            continue
        sc, gr, ad, pr, ps = compute_score(tdf)
        rows.append({'train_number': tn, 'train_name': tdf['train_name'].iloc[0],
                     'score': sc, 'grade': gr, 'avg_delay': ad,
                     'pct_rt': pr, 'pct_sig': ps, 'stations': len(tdf)})
    return pd.DataFrame(rows).sort_values('score', ascending=False).reset_index(drop=True)


PLOT_LAYOUT = dict(
    plot_bgcolor='#0d1530', paper_bgcolor='#070d1f',
    font=dict(family='Share Tech Mono, monospace', color='#e8e8e8', size=11),
)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="board-title">◈ TRAINIQ ◈</div>', unsafe_allow_html=True)
st.markdown('<div class="board-sub">INDIAN RAILWAY RELIABILITY INTELLIGENCE · PRE-BOOKING ANALYSIS</div>', unsafe_allow_html=True)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Place train_delay_data.csv in the same folder as app.py and restart.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["  TRAIN LOOKUP  ", "  ROUTE COMPARE  ", "  STATION DNA  ", "  LEADERBOARD  "])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — TRAIN LOOKUP
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">▶ ENTER ANY TRAIN NUMBER</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([4, 1])
    with c1:
        train_input = st.text_input("", placeholder="e.g.  12301  or  12673", label_visibility="collapsed")
    with c2:
        st.write("")
        go1 = st.button("SEARCH", key="s1")

    if go1 and train_input.strip():
        tno = train_input.strip()
        tdf = df[df['train_number'] == tno]

        if tdf.empty:
            # fuzzy: partial match
            matches = df[df['train_number'].str.startswith(tno[:4])]['train_number'].unique()
            if len(matches):
                st.warning(f"Train {tno} not found. Did you mean: {', '.join(matches[:5])}?")
            else:
                st.warning(f"Train {tno} not found in dataset.")
        else:
            sc, gr, ad, pr, ps = compute_score(tdf)
            name = tdf['train_name'].iloc[0]

            cg, ci = st.columns([1, 6])
            with cg:
                st.markdown(f'<div class="grade-badge grade-{gr}">{gr}</div>', unsafe_allow_html=True)
            with ci:
                st.markdown(f"### {name}")
                st.markdown(
                    f'<span style="font-family:\'Share Tech Mono\',monospace;color:#6b7a99;font-size:0.85rem;">'
                    f'TRAIN #{tno} &nbsp;·&nbsp; RELIABILITY SCORE: <span style="color:#f5a623">{sc}/100</span></span>',
                    unsafe_allow_html=True)

            st.markdown("")
            m1, m2, m3, m4 = st.columns(4)
            for col, val, label in zip(
                [m1, m2, m3, m4],
                [f"{pr}%", f"{ad} min", f"{ps}%", str(len(tdf))],
                ["ON TIME RATE", "AVG DELAY", "SIGNIFICANT DELAYS", "STATIONS TRACKED"]
            ):
                with col:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-val">{val}</div>'
                        f'<div class="metric-label">{label}</div></div>',
                        unsafe_allow_html=True)

            st.markdown("")
            st.markdown('<div class="section-header">▶ DELAY CASCADE — HOW THIS TRAIN BEHAVES STATION BY STATION</div>', unsafe_allow_html=True)

            cdf = tdf[['station_name', 'station_code', 'average_delay_minutes']].dropna()
            colors = ['#e74c3c' if d > 20 else '#f5a623' if d > 10 else '#2ecc71'
                      for d in cdf['average_delay_minutes']]

            fig = go.Figure(go.Bar(
                x=cdf['station_code'], y=cdf['average_delay_minutes'],
                marker_color=colors, text=cdf['station_name'],
                hovertemplate='<b>%{text}</b><br>Avg Delay: %{y:.1f} min<extra></extra>',
            ))
            fig.update_layout(**PLOT_LAYOUT, height=300,
                              margin=dict(t=20, b=40),
                              xaxis=dict(gridcolor='#1e2d54'),
                              yaxis=dict(gridcolor='#1e2d54', title='Avg Delay (min)'))
            st.plotly_chart(fig, use_container_width=True)

            wc, bc = st.columns(2)
            with wc:
                st.markdown('<div class="section-header">▶ WORST STATIONS</div>', unsafe_allow_html=True)
                for _, r in cdf.nlargest(3, 'average_delay_minutes').iterrows():
                    st.markdown(
                        f'<div class="ticker-row"><span class="station-badge">{r["station_code"]}</span>'
                        f' &nbsp;{r["station_name"]}<br>'
                        f'<span style="color:#e74c3c;font-family:\'Share Tech Mono\',monospace;">+{r["average_delay_minutes"]:.1f} min avg</span></div>',
                        unsafe_allow_html=True)
            with bc:
                st.markdown('<div class="section-header">▶ SMOOTHEST STATIONS</div>', unsafe_allow_html=True)
                for _, r in cdf.nsmallest(3, 'average_delay_minutes').iterrows():
                    st.markdown(
                        f'<div class="ticker-row"><span class="station-badge">{r["station_code"]}</span>'
                        f' &nbsp;{r["station_name"]}<br>'
                        f'<span style="color:#2ecc71;font-family:\'Share Tech Mono\',monospace;">+{r["average_delay_minutes"]:.1f} min avg</span></div>',
                        unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — ROUTE COMPARE
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">▶ FIND THE MOST RELIABLE TRAIN BETWEEN TWO STATIONS</div>', unsafe_allow_html=True)
    st.caption("Use station codes — e.g. NDLS (New Delhi), BCT (Mumbai Central), MAS (Chennai Central), HWH (Howrah)")

    r1, r2, r3 = st.columns([2, 2, 1])
    with r1:
        origin = st.text_input("", placeholder="FROM  e.g. NDLS", key="orig", label_visibility="collapsed")
    with r2:
        dest = st.text_input("", placeholder="TO  e.g. BCT", key="dst", label_visibility="collapsed")
    with r3:
        st.write("")
        go2 = st.button("COMPARE", key="s2")

    if go2 and origin.strip() and dest.strip():
        o, d = origin.strip().upper(), dest.strip().upper()
        at_o = set(df[df['station_code'] == o]['train_number'])
        at_d = set(df[df['station_code'] == d]['train_number'])
        common = at_o & at_d

        if not common:
            st.warning(f"No trains found connecting {o} → {d}. Check station codes.")
        else:
            rows = []
            for tn in common:
                tdf2 = df[df['train_number'] == tn]
                sc, gr, ad, pr, ps = compute_score(tdf2)
                rows.append({'train_number': tn, 'train_name': tdf2['train_name'].iloc[0],
                             'score': sc, 'grade': gr, 'avg_delay': ad, 'pct_rt': pr})
            res = pd.DataFrame(rows).sort_values('score', ascending=False)

            st.markdown(
                f'<div class="section-header">▶ {len(res)} TRAINS ON {o} → {d} · RANKED BY RELIABILITY</div>',
                unsafe_allow_html=True)

            for _, r in res.iterrows():
                cg2, ci2, cm2 = st.columns([1, 5, 3])
                with cg2:
                    st.markdown(f'<div class="grade-badge grade-{r["grade"]}">{r["grade"]}</div>', unsafe_allow_html=True)
                with ci2:
                    st.markdown(f'**{r["train_name"]}**')
                    st.markdown(
                        f'<span style="font-family:\'Share Tech Mono\',monospace;color:#6b7a99;font-size:0.8rem;">#{r["train_number"]}</span>',
                        unsafe_allow_html=True)
                with cm2:
                    st.markdown(
                        f'<span style="font-family:\'Share Tech Mono\',monospace;font-size:0.85rem;color:#f5a623;">'
                        f'{r["pct_rt"]}% on time &nbsp;·&nbsp; +{r["avg_delay"]} min avg</span>',
                        unsafe_allow_html=True)
                st.divider()


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — STATION DNA
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">▶ WHICH JUNCTIONS ARE KILLING YOUR TRAINS?</div>', unsafe_allow_html=True)

    sdna = compute_station_dna(df)
    top_n = st.slider("Show top N worst stations", 10, 50, 25)
    worst = sdna.head(top_n)

    fig2 = go.Figure(go.Bar(
        x=worst['avg_delay'], y=worst['station_name'],
        orientation='h',
        marker=dict(color=worst['avg_delay'],
                    colorscale=[[0, '#2ecc71'], [0.5, '#f5a623'], [1, '#e74c3c']]),
        text=[f"{v:.1f} min" for v in worst['avg_delay']],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Avg delay: %{x:.1f} min<extra></extra>',
    ))
    fig2.update_layout(
        **PLOT_LAYOUT,
        height=max(420, top_n * 22),
        xaxis=dict(gridcolor='#1e2d54', title='Avg Delay (min)'),
        yaxis=dict(gridcolor='#1e2d54'),
        margin=dict(l=200, t=20, b=40, r=100),
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-header">▶ FULL TABLE</div>', unsafe_allow_html=True)
    disp = worst[['station_name', 'station_code', 'avg_delay', 'trains_tracked', 'avg_on_time']].copy()
    disp.columns = ['Station', 'Code', 'Avg Delay (min)', 'Trains Tracked', 'Avg On-Time %']
    st.dataframe(disp, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — LEADERBOARD
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    all_sc = compute_all_scores(df)

    cl, cr = st.columns(2)
    with cl:
        st.markdown('<div class="section-header">▶ TOP 10 — MOST RELIABLE</div>', unsafe_allow_html=True)
        for i, (_, r) in enumerate(all_sc.head(10).iterrows()):
            st.markdown(
                f'<div class="ticker-row">'
                f'<span style="color:#6b7a99;font-family:\'Share Tech Mono\',monospace;font-size:0.8rem;">#{i+1}</span>'
                f' &nbsp;<b>{r["train_name"]}</b> <span class="station-badge">{r["train_number"]}</span><br>'
                f'<span style="color:#2ecc71;font-family:\'Share Tech Mono\',monospace;font-size:0.85rem;">'
                f'{r["pct_rt"]}% on time &nbsp;·&nbsp; Grade {r["grade"]}</span></div>',
                unsafe_allow_html=True)

    with cr:
        st.markdown('<div class="section-header">▶ BOTTOM 10 — WORST OFFENDERS</div>', unsafe_allow_html=True)
        for i, (_, r) in enumerate(all_sc.tail(10).iloc[::-1].iterrows()):
            st.markdown(
                f'<div class="ticker-row">'
                f'<span style="color:#6b7a99;font-family:\'Share Tech Mono\',monospace;font-size:0.8rem;">#{i+1}</span>'
                f' &nbsp;<b>{r["train_name"]}</b> <span class="station-badge">{r["train_number"]}</span><br>'
                f'<span style="color:#e74c3c;font-family:\'Share Tech Mono\',monospace;font-size:0.85rem;">'
                f'+{r["avg_delay"]} min avg &nbsp;·&nbsp; Grade {r["grade"]}</span></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="section-header">▶ GRADE DISTRIBUTION ACROSS ALL TRAINS</div>', unsafe_allow_html=True)
    gc = all_sc['grade'].value_counts().reindex(['A','B','C','D','F']).fillna(0)
    grade_colors = ['#2ecc71','#a8e063','#f5c842','#f5a623','#e74c3c']
    fig3 = go.Figure(go.Bar(
        x=gc.index, y=gc.values,
        marker_color=grade_colors,
        text=gc.values.astype(int), textposition='outside',
    ))
    fig3.update_layout(
        **PLOT_LAYOUT, height=300,
        xaxis=dict(gridcolor='#1e2d54', title='Reliability Grade'),
        yaxis=dict(gridcolor='#1e2d54', title='Number of Trains'),
        margin=dict(t=40, b=40),
    )
    st.plotly_chart(fig3, use_container_width=True)
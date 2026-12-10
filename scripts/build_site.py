#!/usr/bin/env python3
"""Build docs/index.html (interactive Plotly) and a few README PNGs from results/.

Every number on the page comes from results/*.csv, results/run_stats.json (the synthetic run) or
results/real_aggregates.json (aggregate statistics measured on the original private log).
Chart forms follow eforus-overseer/visual-vocabulary-skill: choose the family from the story, bars start
at zero, one highlight colour, no pies.
"""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
RES, DOCS, PNG = ROOT / "results", ROOT / "docs", ROOT / "assets" / "charts"

# visual-vocabulary-skill house palette (same as the Kafkaesque-Odradek site)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
HOT, CONTEXT = C[1], BASE
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

REAL = json.loads((RES / "real_aggregates.json").read_text(encoding="utf-8"))
RUN = json.loads((RES / "run_stats.json").read_text(encoding="utf-8"))
cs = pd.read_csv(RES / "cluster_summary.csv", keep_default_na=False)
tt = pd.read_csv(RES / "top_terms.csv", keep_default_na=False)
comp = pd.read_csv(RES / "recipe_comparison.csv")
elbow = pd.read_csv(RES / "elbow.csv")
cal = pd.read_csv(RES / "calibration_check.csv", keep_default_na=False)
ent = pd.read_csv(RES / "entity_replacement.csv")
mp = pd.read_csv(RES / "map_sample.csv", keep_default_na=False)

GROUPS = {
    "Single-entity lookups": (C[0], ["brand", "domain", "email_handle", "number", "person"]),
    "Wildcard browsing": (C[1], ["wildcard"]),
    "Operator searches": (C[2], ["credentials", "site_keyword", "actor", "tags", "not_filter", "date_range"]),
    "Pasted lists and indicators": (C[6], ["entity_list", "hash_list", "ip_list"]),
    "Free text and boolean": (C[3], ["topical", "boolean_mix", "market_or"]),
    "Non-English": (C[4], ["non_latin"]),
    "Mixed clusters": (BASE, []),
}
FAM2GROUP = {f: g for g, (_, fs) in GROUPS.items() for f in fs}
cs["group"] = [FAM2GROUP[f] if share >= 50 else "Mixed clusters" for f, share in zip(cs.dominant_family, cs.dominant_family_share_pct)]
GROUP_OF_THEME = dict(zip(cs.theme, cs.group))
GCOL = {g: c for g, (c, _) in GROUPS.items()}
TYPE_SHORT = {
    "global consumer-brand protection team": "Brand<br>protection", "mid-size fintech fraud unit": "Fintech<br>fraud",
    "managed security provider serving many clients": "Managed<br>security", "enterprise third-party-risk team": "Vendor<br>risk",
    "public-sector incident response team": "Public<br>sector", "bank security operations centre": "Bank<br>SOC",
    "news and geopolitical monitoring desk": "News<br>monitoring", "critical-infrastructure operator": "Critical<br>infra",
}
N = RUN["n_queries"]


def style(fig, title, subtitle="", top=104):
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{INK2}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(
        title=dict(text=t, x=0, xanchor="left", font=dict(size=18, color=INK, family=FONT)),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(family=FONT, color=INK2, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(color=INK, size=12)),
        margin=dict(l=16, r=16, t=top, b=48), hoverlabel=dict(font_family=FONT, font_size=13, align="left"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=BASE, linecolor=BASE)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BASE, linecolor=BASE)
    return fig


def pct(x, d=1):
    return f"{x:.{d}f}%"


# ------------------------------------------------------------------ charts
def chart_length():
    h = pd.read_csv(RES / "eda_length_hist.csv")
    t = pd.read_csv(RES / "eda_length_tail.csv")
    L = RUN["length"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.7, 0.3], horizontal_spacing=0.1, subplot_titles=["Up to 100 characters", f"The long tail ({t.share_pct.sum():.1f}% of searches)"])
    fig.add_trace(go.Bar(x=h.from_chars + 0.5, y=h.queries, width=1.9, marker_color=SEQ[3], customdata=np.c_[h.from_chars, h.to_chars],
                         hovertemplate="%{customdata[0]}–%{customdata[1]} characters<br>%{y:,} searches<extra></extra>"), 1, 1)
    fig.add_vline(x=L["median"], line=dict(color=HOT, width=2), row=1, col=1)
    fig.add_vline(x=L["mean"], line=dict(color=INK2, width=1.5, dash="dash"), row=1, col=1)
    fig.add_annotation(x=L["median"], y=1.0, yref="y domain", text=f"median {L['median']:.0f}", showarrow=False, font=dict(color=HOT, size=12), xanchor="right", xshift=-4, xref="x")
    fig.add_annotation(x=L["mean"], y=1.0, yref="y domain", text=f"mean {L['mean']:.0f}", showarrow=False, font=dict(color=INK2, size=12), xanchor="left", xshift=4, xref="x")
    labels = [f"{a:,}–<br>{b:,}" for a, b in zip(t.from_chars, t.to_chars)]
    fig.add_trace(go.Bar(x=labels, y=t.queries, marker_color=SEQ[5], text=[f"{v:,}" for v in t.queries], textposition="outside", cliponaxis=False,
                         hovertemplate="%{x} characters<br>%{y:,} searches<extra></extra>"), 1, 2)
    fig.update_xaxes(title="characters in the search", range=[0, 101], row=1, col=1)
    fig.update_xaxes(title="characters", tickangle=0, tickfont=dict(size=10), row=1, col=2)
    fig.update_yaxes(title="searches", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=1, col=2)
    fig.update_layout(showlegend=False, bargap=0.05)
    for an in fig.layout.annotations[:2]:
        an.update(font=dict(size=13, color=INK))
    return style(fig, "Most searches are short, a few are enormous", f"Distribution of query length, {N:,} synthetic searches. Longest: {L['max']:,} characters.", top=120)


def chart_operators():
    ops = pd.read_csv(RES / "eda_operators.csv")
    a = ops.iloc[:5].sort_values("share_pct")
    b = ops.iloc[5:].sort_values("share_pct")
    fig = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5], subplot_titles=["Operators", "Boolean syntax (can combine with anything)"], horizontal_spacing=0.2)
    col = [CONTEXT if "free" in f else SEQ[4] for f in a.feature]
    fig.add_trace(go.Bar(y=a.feature, x=a.share_pct, orientation="h", marker_color=col, text=[pct(v) for v in a.share_pct], textposition="outside", cliponaxis=False,
                         hovertemplate="%{y}: %{x:.1f}% of searches<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(y=b.feature, x=b.share_pct, orientation="h", marker_color=SEQ[2], text=[pct(v) for v in b.share_pct], textposition="outside", cliponaxis=False,
                         hovertemplate="%{y}: %{x:.1f}% of searches<extra></extra>"), 1, 2)
    fig.update_xaxes(range=[0, 100], title="% of searches", row=1, col=1)
    fig.update_xaxes(range=[0, 40], title="% of searches", row=1, col=2)
    fig.update_layout(showlegend=False)
    for an in fig.layout.annotations:
        an.update(font=dict(size=13, color=INK), x=an.x, xanchor="center")
    return style(fig, "Nearly three in four searches use no operator at all",
                 "Share of searches containing each feature (synthetic, calibrated to the original log's operator shares).")


def chart_response():
    h = pd.read_csv(RES / "eda_response_hist.csv")
    syn = 100 * h.synthetic / N
    org = 100 * h.original_log / REAL["n_queries"]
    edges = np.r_[h.from_bytes.values, h.to_bytes.values[-1]]
    stepx = np.repeat(edges, 2)[1:-1]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.22, 0.78], horizontal_spacing=0.08, subplot_titles=["Under 50 bytes", "50 bytes and up"])
    fig.add_trace(go.Bar(x=["synthetic", "original log"], y=[100 * RUN["empty_share"], 100 * REAL["empty_share"]], marker_color=[SEQ[3], HOT], text=[pct(100 * RUN["empty_share"]), pct(100 * REAL["empty_share"])],
                         textposition="outside", cliponaxis=False, hovertemplate="%{x}: %{y:.1f}% of searches<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=stepx, y=np.repeat(syn.values, 2), mode="lines", fill="tozeroy", fillcolor="rgba(57,135,229,0.45)", line=dict(color=SEQ[3], width=1.5), name="synthetic", hoverinfo="skip"), 1, 2)
    mid = np.sqrt(h.from_bytes * h.to_bytes)
    fig.add_trace(go.Scatter(x=mid, y=syn, mode="markers", marker=dict(color=SEQ[4], size=6), name="synthetic", showlegend=False, customdata=np.c_[h.from_bytes, h.to_bytes],
                             hovertemplate="%{customdata[0]:,.0f}–%{customdata[1]:,.0f} bytes<br>%{y:.2f}% of searches<extra>synthetic</extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=stepx, y=np.repeat(org.values, 2), mode="lines", name="original log (aggregate)", line=dict(color=HOT, width=2.5), hoverinfo="skip"), 1, 2)
    fig.update_xaxes(type="log", title="response size in bytes (log scale)", row=1, col=2)
    fig.update_yaxes(title="% of all searches", rangemode="tozero", range=[0, 30], row=1, col=1)
    fig.update_yaxes(rangemode="tozero", range=[0, max(syn.max(), org.max()) * 1.15], row=1, col=2)
    for an in fig.layout.annotations[:2]:
        an.update(font=dict(size=13, color=INK))
    fig.update_layout(showlegend=False)
    return style(fig, "More than one search in four comes back empty", "Two populations: a spike of near-empty pages, then a long, heavy-tailed bulk. Orange: the original log, as aggregate counts.", top=130)


def chart_empty_by_theme():
    d = cs.sort_values("empty_pct")
    overall = 100 * RUN["empty_share"]
    colors = [HOT if v > overall + 5 else CONTEXT for v in d.empty_pct]
    fig = go.Figure(go.Bar(y=d.theme, x=d.empty_pct, orientation="h", marker_color=colors, text=[pct(v, 0) for v in d.empty_pct], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:.1f}% return almost nothing<extra></extra>"))
    fig.add_vline(x=overall, line=dict(color=INK2, dash="dash", width=1.5))
    fig.add_annotation(x=overall, y=1.0, yref="paper", text=f"all searches {overall:.0f}%", showarrow=False, yshift=12, font=dict(color=INK2, size=12))
    fig.update_xaxes(title="% of the cluster's searches that return under 50 bytes", range=[0, 60])
    fig.update_layout(showlegend=False, height=640, margin=dict(l=300))
    return style(fig, "Exact-match lookups fail most often", "Credential, domain, e-mail and number lookups look for one specific thing; wildcards almost never miss.")


def chart_lorenz():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=BASE, dash="dot"), name="perfect equality", hoverinfo="skip"))
    for key, name, col in [("org", "organisations", HOT), ("user", "analysts", C[0])]:
        r = np.array(REAL[f"{key}_lorenz"]); s = np.array(RUN[f"{key}_lorenz"])
        fig.add_trace(go.Scatter(x=r[:, 0], y=r[:, 1], mode="lines", line=dict(color=col, width=3), name=f"{name}, original log", hovertemplate=f"poorest %{{x:.0%}} of {name} write %{{y:.1%}} of searches<extra>original</extra>"))
        fig.add_trace(go.Scatter(x=s[:, 0], y=s[:, 1], mode="lines", line=dict(color=col, width=2, dash="dash"), name=f"{name}, synthetic", hovertemplate=f"poorest %{{x:.0%}} of {name} write %{{y:.1%}} of searches<extra>synthetic</extra>"))
    k = REAL["org_orgs_for_half"]
    fig.add_annotation(x=1 - k / REAL["n_orgs"], y=0.5, text=f"{k} of {REAL['n_orgs']} organisations<br>write half of all searches", ax=-150, ay=-110, showarrow=True, arrowcolor=INK2, font=dict(color=INK, size=12))
    fig.update_xaxes(title="share of organisations / analysts, smallest first", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="cumulative share of searches", tickformat=".0%", range=[0, 1])
    return style(fig, "A dozen organisations write half of all searches", "Lorenz curves. Solid: measured on the original log. Dashed: the synthetic log built to match.", top=130)


def chart_elbow():
    r = REAL["elbow_raw"]
    ri = np.array(r["inertia"]); rk = np.array(r["k"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rk, y=ri / ri[0], mode="lines", name="original log, character recipe", line=dict(color=HOT, width=3), hovertemplate="K=%{x}<br>%{y:.0%} of the K=2 error<extra>original</extra>"))
    fig.add_trace(go.Scatter(x=elbow.k, y=elbow.char_raw / elbow.char_raw.iloc[0], mode="lines", name="synthetic, character recipe", line=dict(color=INK2, width=2, dash="dash"), hovertemplate="K=%{x}<br>%{y:.0%} of the K=2 error<extra>synthetic, chars</extra>"))
    fig.add_trace(go.Scatter(x=elbow.k, y=elbow.word_replaced / elbow.word_replaced.iloc[0], mode="lines", name="synthetic, word recipe (entities replaced)", line=dict(color=C[0], width=2), hovertemplate="K=%{x}<br>%{y:.0%} of the K=2 error<extra>synthetic, words</extra>"))
    for k in (10, 20, 50):
        fig.add_vline(x=k, line=dict(color=GRID, dash="dot"))
        fig.add_annotation(x=k, y=0.02, yref="paper", text=f"K={k}", showarrow=False, font=dict(color=MUTED, size=11), xanchor="left", xshift=3)
    fig.update_xaxes(title="number of clusters K", range=[2, 59])
    fig.update_yaxes(title="inertia, as a share of the K=2 value", tickformat=".0%", rangemode="tozero")
    return style(fig, "No sharp elbow, so K is a choice, not a discovery", "Within-cluster error shrinks smoothly. The original study settled on 20 because the groups stayed readable.", top=130)


def chart_map():
    fig = go.Figure()
    for g, (col, _) in GROUPS.items():
        d = mp[mp.theme.map(GROUP_OF_THEME) == g]
        fig.add_trace(go.Scattergl(x=d.x, y=d.y, mode="markers", name=g, marker=dict(size=5, color=col, opacity=0.78), customdata=np.c_[d.theme, d["query"].map(lambda s: s[:80])],
                                   hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>"))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(height=640, legend=dict(itemsizing="constant"))
    return style(fig, "A map of the search box", f"{len(mp):,} distinct queries, TF-IDF → SVD(50) → t-SNE. Near means similar. Hover for the theme and the (synthetic) query; click a legend item to isolate it.", top=124)


def chart_cluster_sizes():
    d = cs.sort_values("size")
    fig = go.Figure()
    for g, col in GCOL.items():
        x = d[d.group == g]
        if len(x):
            fig.add_trace(go.Bar(y=x.theme, x=x.share_pct, orientation="h", name=g, marker_color=col, text=[pct(v) for v in x.share_pct], textposition="outside", cliponaxis=False,
                                 customdata=np.c_[x["size"], x.dominant_family_share_pct, x.orgs],
                                 hovertemplate="<b>%{y}</b><br>%{customdata[0]:,} searches · %{x:.1f}%<br>%{customdata[1]:.0f}% of one generator family · %{customdata[2]} organisations<extra></extra>"))
    fig.update_xaxes(title="% of all searches", range=[0, d.share_pct.max() * 1.15])
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(d.theme))
    fig.update_layout(height=720, margin=dict(l=330), barmode="stack")
    fig = style(fig, "Twenty clusters, one story each", "Cluster sizes from K-means (K=20) on the word recipe with entities replaced. Colour: kind of search.", top=100)
    fig.update_layout(legend=dict(orientation="v", x=1, xanchor="right", y=0.25, yanchor="middle", bgcolor=SURFACE))
    return fig


def chart_terms():
    fig = go.Figure()
    buttons = []
    order = cs.sort_values("rank")
    for i, row in enumerate(order.itertuples()):
        t = tt[tt.cluster == row.cluster].sort_values("rank").head(10)
        fig.add_trace(go.Bar(y=t.display[::-1], x=t.centroid_weight[::-1], orientation="h", marker_color=GCOL[row.group], visible=(i == 0),
                             hovertemplate="%{y}<br>centroid weight %{x:.3f}<extra></extra>", showlegend=False))
        vis = [j == i for j in range(len(order))]
        samples = row.samples.split(" ¦ ")
        ann = dict(x=0, y=-0.2, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False, align="left", font=dict(size=12, color=INK2),
                   text="<b>Example queries (synthetic)</b><br>" + "<br>".join(x[:100].replace("<", "&lt;").replace(">", "&gt;") for x in samples))
        buttons.append(dict(label=f"{row.rank}. {row.theme[:55]}", method="update", args=[{"visible": vis}, {"annotations": [ann]}]))
    first = buttons[0]["args"][1]["annotations"]
    fig.update_layout(updatemenus=[dict(buttons=buttons, direction="down", x=0, xanchor="left", y=1.02, yanchor="bottom", bgcolor="#fff", bordercolor=GRID, font=dict(size=12))],
                      annotations=first, height=540, margin=dict(b=170, l=190))
    fig.update_xaxes(title="average TF-IDF weight in the cluster", rangemode="tozero")
    return style(fig, "What defines each cluster", "Pick a cluster. Terms are ranked by how far the cluster's average sits above the whole log.", top=170)


def chart_orgtype():
    ot = pd.read_csv(RES / "orgtype_by_cluster.csv", index_col=0)
    ot = ot.loc[list(TYPE_SHORT)]
    z = ot.T.values
    fig = go.Figure(go.Heatmap(z=z, x=[TYPE_SHORT[t] for t in ot.index], y=list(ot.columns), colorscale=[[0, "#f4f8fe"]] + [[(i + 1) / len(SEQ), c] for i, c in enumerate(SEQ)], zmin=0, zmax=40,
                               text=[[f"{v:.0f}" if v >= 6 else "" for v in r] for r in z], texttemplate="%{text}", colorbar=dict(title=dict(text="%", side="top"), thickness=12),
                               customdata=np.array([[t for t in ot.index]] * len(ot.columns)), hovertemplate="<b>%{y}</b><br>%{customdata}<br>%{z:.1f}% of its searches<extra></extra>"))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(side="top", tickfont=dict(size=11), tickangle=0)
    fig.update_layout(height=720, margin=dict(l=330, t=170))
    return style(fig, "Different teams search differently", "Each column sums to 100%: how a type of organisation spreads its searches over the 20 clusters.", top=170)


def chart_wildcard():
    ow = pd.read_csv(RES / "org_wildcard.csv")
    ow = ow[ow.queries >= 50]
    top = ow.nlargest(8, "wildcard_pct")
    fig = go.Figure()
    rest = ow.drop(top.index)
    fig.add_trace(go.Scatter(x=rest.queries, y=rest.wildcard_pct, mode="markers", marker=dict(color=CONTEXT, size=8, opacity=0.8), customdata=np.c_[rest.org_id, rest.org_type],
                             hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{x:,} searches · %{y:.1f}% are just *<extra></extra>", showlegend=False))
    fig.add_trace(go.Scatter(x=top.queries, y=top.wildcard_pct, mode="markers+text", text=top.org_id, textposition="top right", textfont=dict(size=11, color=INK), marker=dict(color=HOT, size=11),
                             customdata=np.c_[top.org_id, top.org_type], hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{x:,} searches · %{y:.1f}% are just *<extra></extra>", showlegend=False))
    fig.update_xaxes(type="log", title="searches written by the organisation (log scale)", tickvals=[50, 100, 300, 1000, 3000], ticktext=["50", "100", "300", "1,000", "3,000"])
    fig.update_yaxes(title="% of its searches that are just “*”", rangemode="tozero", ticksuffix="%")
    return style(fig, "Who just types “*”?", f"{len(ow)} organisations with at least 50 searches. The original study read heavy wildcard use as a sign of trouble narrowing a search.")


def chart_archetypes():
    ap = pd.read_csv(RES / "analyst_profiles.csv")
    arch = list(pd.read_csv(RES / "archetypes.csv").archetype)
    fig = go.Figure()
    for i, a in enumerate(arch):
        d = ap[ap.archetype == a]
        fig.add_trace(go.Scatter(x=d.x, y=d.y, mode="markers", name=f"{a} ({len(d)})", marker=dict(color=C[i % 8], size=np.clip(np.sqrt(d.queries) * 0.9, 6, 30), opacity=0.8, line=dict(color="#fff", width=0.7)),
                                 customdata=np.c_[d.analyst_id, d.org_type, d.queries, d.top_theme, d.top_theme_share_pct, d.second_theme, d.second_theme_share_pct],
                                 hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>%{customdata[2]:,} searches<br>%{customdata[3]}: %{customdata[4]:.0f}%<br>then %{customdata[5]}: %{customdata[6]:.0f}%<extra></extra>"))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(height=620, legend=dict(y=1.0))
    return style(fig, "Analyst search personalities", f"{len(ap)} analysts with 20+ searches, placed by how they spread searches over the clusters (PCA of their profiles). Bubble size: volume. Hover for who and what.", top=160)


def chart_archetype_profile():
    ar = pd.read_csv(RES / "archetypes.csv")
    z = ar.iloc[:, 2:].T.values
    fig = go.Figure(go.Heatmap(z=z, x=[f"{a.replace(' ', '<br>', 1)}<br>({n})" for a, n in zip(ar.archetype, ar.analysts)], y=list(ar.columns[2:]), colorscale=[[0, "#f4f8fe"]] + [[(i + 1) / len(SEQ), c] for i, c in enumerate(SEQ)],
                               zmin=0, zmax=40, text=[[f"{v:.0f}" if v >= 8 else "" for v in r] for r in z], texttemplate="%{text}", colorbar=dict(title=dict(text="%", side="top"), thickness=12),
                               hovertemplate="<b>%{x}</b><br>%{y}<br>%{z:.1f}% of searches<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top", tickfont=dict(size=10), tickangle=0)
    fig.update_layout(height=740, margin=dict(l=330, t=170))
    return style(fig, "What each personality searches for", "Average share of searches per cluster inside each personality group.", top=170)


def chart_entities():
    d = ent.copy()
    d = d[d.placeholder != "any of the five"].sort_values("share_of_queries_pct")
    anyrow = ent[ent.placeholder == "any of the five"].iloc[0]
    fig = go.Figure(go.Bar(y=d.placeholder, x=d.share_of_queries_pct, orientation="h", marker_color=SEQ[4], text=[pct(v) for v in d.share_of_queries_pct], textposition="outside", cliponaxis=False,
                           customdata=d.replacements, hovertemplate="%{y}<br>%{x:.1f}% of searches contain one<br>%{customdata:,} replacements in total<extra></extra>"))
    fig.update_xaxes(title="% of searches touched", range=[0, max(30, d.share_of_queries_pct.max() * 1.25)])
    fig.update_layout(showlegend=False, height=380, margin=dict(l=120))
    return style(fig, f"{anyrow.share_of_queries_pct:.0f}% of searches carry at least one entity", "What the rule-based replacement finds. Every placeholder is a spot where a real log could leak a name, address, account or place.")


def chart_recipes():
    keep = {"word_raw_k20": "Words<br>raw<br>K=20", "word_rep_k20": "Words<br>replaced<br>K=20", "char_raw_k50": "Characters<br>raw<br>K=50", "char_rep_k20": "Characters<br>replaced<br>K=20"}
    d = comp.set_index("run").loc[list(keep)]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Agreement with the hidden query families (NMI)", "Cluster separation (silhouette, cosine)"], horizontal_spacing=0.12)
    for col, metric in ((1, "nmi_vs_generator_family"), (2, "silhouette_cosine")):
        v = d[metric]
        fig.add_trace(go.Bar(x=[keep[k] for k in d.index], y=v, marker_color=[HOT if k == "word_rep_k20" else CONTEXT for k in d.index], text=[f"{x:.2f}" for x in v], textposition="outside", cliponaxis=False,
                             hovertemplate="%{x}<br>%{y:.3f}<extra></extra>"), 1, col)
    fig.update_yaxes(range=[0, 0.95])
    fig.update_xaxes(tickfont=dict(size=11), tickangle=0)
    fig.update_layout(showlegend=False, height=470)
    for an in fig.layout.annotations:
        an.update(font=dict(size=12, color=INK))
    return style(fig, "Replacing entities, and reading words, both help", "Scores on synthetic data, where the true family of every query is known. Higher is better. The two “Characters” runs are the original notebook's recipe.")


def chart_sizes_compare():
    r = np.array(REAL["kmeans20_cluster_sizes"]); r = np.sort(r)[::-1] / r.sum() * 100
    s = np.array(RUN["char_rep_k20_cluster_sizes_sorted"]); s = s / s.sum() * 100
    x = [f"{i}" for i in range(1, 21)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=r, name="original log", marker_color=HOT, hovertemplate="rank %{x}: %{y:.1f}% of searches<extra>original</extra>"))
    fig.add_trace(go.Bar(x=x, y=s, name="synthetic", marker_color=CONTEXT, hovertemplate="rank %{x}: %{y:.1f}% of searches<extra>synthetic</extra>"))
    fig.update_xaxes(title="cluster, biggest to smallest"); fig.update_yaxes(title="% of searches", rangemode="tozero")
    fig.update_layout(barmode="group", bargap=0.2)
    return style(fig, "Same recipe, similar shape", "K=20 with the original character-level recipe, entities replaced. The profile was not tuned for, so it is a check.")


def _hier():
    meta = json.loads((RES / "hierarchical_comparison.json").read_text(encoding="utf-8"))
    tab = pd.read_csv(RES / "hierarchical_comparison.csv")
    return meta, tab


def chart_hierarchical():
    meta, tab = _hier()
    n = meta["sample"]["n"]
    order = ["word_raw_k20", "word_rep_k20", "char_raw_k50", "char_rep_k20", "word_raw_k50"]
    labels = {
        "word_raw_k20": "Words<br>raw<br>K=20",
        "word_rep_k20": "Words<br>replaced<br>K=20",
        "char_raw_k50": "Characters<br>raw<br>K=50",
        "char_rep_k20": "Characters<br>replaced<br>K=20",
        "word_raw_k50": "Words<br>raw<br>K=50",
    }
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1)
    for col, metric, axis in ((1, "nmi_vs_generator_family", "NMI"), (2, "ari_vs_generator_family", "ARI")):
        for method, color, name in (("kmeans", C[0], "K-means"), ("agglomerative", HOT, "Agglomerative")):
            sub = tab[tab.method == method].set_index("run").loc[order]
            fig.add_trace(go.Bar(
                x=[labels[k] for k in order], y=sub[metric], name=name, marker_color=color,
                text=[f"{v:.2f}" for v in sub[metric]], textposition="outside", cliponaxis=False,
                legendgroup=method, showlegend=(col == 1),
                hovertemplate="%{x}<br>%{y:.3f}<extra>" + name + "</extra>",
            ), 1, col)
        fig.update_yaxes(range=[0, 1.15], title=axis, row=1, col=col)
    fig.update_xaxes(tickfont=dict(size=11))
    fig.update_layout(barmode="group", height=520, bargap=0.25)
    return style(fig, "Same recipes, two ways of grouping",
                 f"Agreement with the hidden families, on the same {n:,} searches. K-means was fit on the full log; the tree was fit on this sample.", top=120)


def chart_hierarchical_sizes():
    meta, _tab = _hier()
    n = meta["sample"]["n"]
    sz = pd.read_csv(RES / "hierarchical_sizes.csv")
    d = sz[sz.run == "word_rep_k20"]
    km_top = float(d[(d.method == "kmeans") & (d["rank"] == 1)]["share"].iloc[0])
    ag_top = float(d[(d.method == "agglomerative") & (d["rank"] == 1)]["share"].iloc[0])
    if ag_top > km_top + 0.03:
        title = "Average linkage keeps a larger biggest cluster"
    elif km_top > ag_top + 0.03:
        title = "K-means keeps a larger biggest cluster"
    else:
        title = "The two methods split this sample into similar sizes"
    fig = go.Figure()
    for method, color, name in (("kmeans", C[0], "K-means"), ("agglomerative", HOT, "Agglomerative")):
        s = d[d.method == method].sort_values("rank")
        fig.add_trace(go.Bar(
            x=s["rank"], y=s["share"] * 100, name=name, marker_color=color,
            customdata=s["size"],
            hovertemplate="rank %{x}<br>%{customdata:,} searches · %{y:.1f}% of the sample<extra>" + name + "</extra>",
        ))
    fig.update_layout(barmode="group", bargap=0.2)
    fig.update_xaxes(title="cluster, biggest to smallest", dtick=1)
    fig.update_yaxes(title=f"% of the {n:,}-search sample", rangemode="tozero")
    return style(fig, title,
                 f"Word recipe, entities replaced, K=20. Largest cluster: K-means {100 * km_top:.1f}%, agglomerative {100 * ag_top:.1f}% of the sample.")


def chart_dendrogram():
    D = json.loads((RES / "hierarchical_dendrogram.json").read_text(encoding="utf-8"))
    fig = go.Figure()
    for band, color, name in (("below", C[0], "below the K=20 cut"), ("above", INK, "above the K=20 cut")):
        xs, ys = [], []
        for seg in D["segments"]:
            if seg["band"] != band:
                continue
            xs.extend(seg["x"] + [None])
            ys.extend(seg["y"] + [None])
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=1.6), name=name, hoverinfo="skip"))
    fig.add_hline(y=D["cut_distance"], line=dict(color=HOT, width=1.5, dash="dash"))
    leaves = D["leaves"]
    xs = [leaf["x"] for leaf in leaves]
    heights = [max(seg["y"]) for seg in D["segments"]]
    lo, hi = min(heights), max(heights)
    pad = max(0.008, (hi - lo) * 0.25)
    fig.add_annotation(x=1, xref="paper", y=D["cut_distance"], text="K=20 cut", showarrow=False, xanchor="right",
                       font=dict(color=HOT, size=12), yshift=12)
    fig.update_xaxes(range=[min(xs) - 12, max(xs) + 12], tickmode="array", tickvals=xs, ticktext=[leaf["text"] for leaf in leaves],
                     tickangle=90, showgrid=False, zeroline=False, tickfont=dict(size=10), title="searches under each branch")
    # The stems are drawn down to 0, but every merge in this truncated tree sits near cosine distance 1.
    # Start the axis at the merges so the topology is readable, and say so in the subtitle.
    fig.update_yaxes(title="cosine distance", range=[lo - pad, hi + pad], zeroline=False)
    fig = style(fig, "How the groups merge, above and just below K=20",
                f"Word recipe, entities replaced. Last {D['p']} merges of {D['n_sample']:,} searches (seed {D['seed']}). "
                f"Every merge drawn here sits between cosine distance {lo:.2f} and {hi:.2f}.",
                top=130)
    fig.update_layout(height=680, margin=dict(b=120))
    fig.update_yaxes(range=[lo - pad, hi + pad])
    return fig


def _english_and(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + ", and " + items[-1]


def hierarchical_table() -> str:
    _meta, tab = _hier()
    recipe = {"word": "words", "char": "characters"}
    method = {"kmeans": "K-means", "agglomerative": "agglomerative"}
    rows = []
    for r in tab.itertuples(index=False):
        vs = "" if pd.isna(r.ari_vs_kmeans) else f"{r.ari_vs_kmeans:.3f}"
        rows.append(
            "<tr>"
            f"<td>{recipe[r.recipe]}</td>"
            f"<td>{html.escape(str(r.text))}</td>"
            f"<td>{int(r.k)}</td>"
            f"<td>{method[r.method]}</td>"
            f"<td>{r.nmi_vs_generator_family:.3f}</td>"
            f"<td>{r.ari_vs_generator_family:.3f}</td>"
            f"<td>{r.purity_vs_generator_family:.3f}</td>"
            f"<td>{r.silhouette_cosine:.3f}</td>"
            f"<td>{vs}</td>"
            f"<td>{100 * r.largest_share:.1f}%</td>"
            "</tr>"
        )
    head = ("<table class='hier'><thead><tr>"
            "<th>recipe</th><th>text</th><th>K</th><th>method</th>"
            "<th>NMI</th><th>ARI</th><th>purity</th><th>silhouette</th>"
            "<th>ARI vs K-means</th><th>largest cluster</th>"
            "</tr></thead><tbody>")
    return head + "".join(rows) + "</tbody></table>"


def hierarchical_prose() -> tuple[str, str, str]:
    """Intro, table caption, and the findings paragraph. Every number is read from results/."""
    meta, tab = _hier()
    n = int(meta["sample"]["n"])
    pop = int(meta["sample"]["population"])
    seed = int(meta["sample"]["seed"])
    sil_n = int(meta["silhouette"]["n"])
    intro = (
        f"K-means is one cut of the data. Agglomerative clustering with <b>average linkage</b> and "
        f"<b>cosine distance</b> uses the same TF-IDF recipes and is cut at the same K, so the two can be scored against each other "
        f"and against the generator's hidden families. A tree on all {pop:,} rows would need a distance matrix of about 10 GB, "
        f"so this tree is fit on a stratified sample of {n:,} searches (every hidden family kept in proportion, seed {seed}). "
        f"K-means was fit on the full log; every number in the table is computed on those same {n:,} rows. "
        f"Silhouette uses cosine distance on {sil_n:,} of them."
    )
    caption = (
        f"Purity is the share of the {n:,} whose cluster's majority family is the right one. "
        f"Silhouette is cosine, on {sil_n:,} of the {n:,} (seed {seed}). "
        f"K-means rows leave “ARI vs K-means” blank. The last column is that method's biggest cluster, as a share of the sample."
    )
    m = tab[tab.run == "word_rep_k20"]
    km = m[m.method == "kmeans"].iloc[0]
    ag = m[m.method == "agglomerative"].iloc[0]

    def side(row) -> str:
        return (f"NMI {row.nmi_vs_generator_family:.3f}, ARI {row.ari_vs_generator_family:.3f}, "
                f"purity {row.purity_vs_generator_family:.3f}, silhouette {row.silhouette_cosine:.3f}")

    nmi_gap = float(ag.nmi_vs_generator_family - km.nmi_vs_generator_family)
    ari_gap = float(ag.ari_vs_generator_family - km.ari_vs_generator_family)
    if abs(nmi_gap) < 0.01 and abs(ari_gap) < 0.01:
        lead = (
            f"On the headline recipe (words, entities replaced, K=20) the two methods land within 0.01 of each other. "
            f"Agglomerative clustering: {side(ag)}. K-means: {side(km)}."
        )
    else:
        if nmi_gap > 0:
            leader, trailer, L, T = "Agglomerative clustering", "K-means", ag, km
        else:
            leader, trailer, L, T = "K-means", "Agglomerative clustering", km, ag
        if abs(ari_gap) >= 0.01 and ((nmi_gap > 0) != (ari_gap > 0)):
            ari_leader = "agglomerative clustering" if ari_gap > 0 else "K-means"
            extra = f" ARI, which punishes a family split across clusters, instead favours {ari_leader}."
        elif abs(ari_gap) < 0.01:
            extra = " ARI calls them level, within 0.01."
        else:
            extra = ""
        lead = (
            f"On the headline recipe (words, entities replaced, K=20), <b>{leader}</b> recovers the hidden families better by NMI. "
            f"{leader}: {side(L)}. {trailer}: {side(T)}.{extra}"
        )

    wins_ag = wins_km = ties = 0
    for run in tab["run"].drop_duplicates():
        g = tab[tab.run == run]
        a = float(g.loc[g.method == "agglomerative", "nmi_vs_generator_family"].iloc[0])
        k = float(g.loc[g.method == "kmeans", "nmi_vs_generator_family"].iloc[0])
        if abs(a - k) < 0.01:
            ties += 1
        elif a > k:
            wins_ag += 1
        else:
            wins_km += 1
    bits = []
    n_runs = int(tab["run"].nunique())
    if wins_km == n_runs and not wins_ag and not ties:
        tally = f"K-means leads on all {n_runs} runs by at least 0.01 NMI."
    elif wins_ag == n_runs and not wins_km and not ties:
        tally = f"Agglomerative clustering leads on all {n_runs} runs by at least 0.01 NMI."
    else:
        bits = []
        if wins_ag:
            bits.append(f"agglomerative clustering leads on {wins_ag}")
        if wins_km:
            bits.append(f"K-means leads on {wins_km}")
        if ties:
            bits.append(f"{ties} {'is' if ties == 1 else 'are'} within 0.01")
        tally = "Across the five runs, counting a lead of at least 0.01 NMI as a win, " + _english_and(bits) + "."

    agree = (
        f"On the headline run the two partitions agree at ARI {float(ag.ari_vs_kmeans):.3f} "
        f"and NMI {float(ag.nmi_vs_kmeans):.3f}."
    )
    sizes = (
        f"The largest agglomerative cluster holds {100 * float(ag.largest_share):.1f}% of the sample; "
        f"the largest K-means cluster holds {100 * float(km.largest_share):.1f}%."
    )
    sz = pd.read_csv(RES / "hierarchical_sizes.csv")
    ag_sizes = sz[(sz.run == "word_rep_k20") & (sz.method == "agglomerative")]
    tiny = int((ag_sizes["size"] < 20).sum())
    if float(ag.largest_share) >= 0.5:
        sizes += (
            f" The median agglomerative cluster holds {float(ag.size_median):.0f} searches, "
            f"and {tiny} of the {int(ag.k)} hold fewer than 20. "
            f"Average linkage is peeling small branches off one bulk, so the families inside that bulk stay mixed."
        )
    inv = {k: int(v) for k, v in meta["linkage_inversions"].items()}
    inv_word = inv.get("word_rep", 0)
    inv_total = sum(inv.values())
    if inv_total == 0:
        inv_sentence = "None of the four trees had a linkage inversion."
    else:
        inv_sentence = (
            f"Average linkage can merge two groups at a distance below one of their children. "
            f"The word recipe with entities replaced did that {inv_word} {'time' if inv_word == 1 else 'times'}; "
            f"the four trees together did it {inv_total} {'time' if inv_total == 1 else 'times'}."
        )
    full = float(km.published_kmeans_full_log_nmi)
    sample_nmi = float(km.nmi_vs_generator_family)
    full_sentence = (
        f"Scored on this sample, the published K-means model has headline NMI {sample_nmi:.3f}; "
        f"on the full log the same model scores {full:.3f}."
    )
    if float(ag.largest_share) >= 0.5:
        shape = "Staying on the original TF-IDF with average linkage is what produces this outlier-shaped cut. "
    else:
        shape = "The comparison stays on the original TF-IDF, so the gap is the clustering rule. "
    trade = (
        "K-means scales to every search and is the model behind the map and the theme names. "
        "The tree shows the merge order, and a distance matrix for all 51,901 rows does not fit in memory. "
        + shape +
        "Ward linkage on a reduced dense vector would push the cuts through the bulk and even the sizes; "
        "it would also impose a more equal partition than the families have. "
        "Both scores sit on synthetic templates. Real queries, with typos and mixed languages, would score lower."
    )
    finding = " ".join([lead, tally, agree, sizes, inv_sentence, full_sentence, trade])
    return intro, caption, finding


def calibration_table() -> str:
    rows = []
    for r in cal.itertuples():
        fmt = (lambda v: f"{v:,.3f}".rstrip("0").rstrip(".")) if isinstance(r.original_log, float) and abs(r.original_log) < 5 else (lambda v: f"{v:,.1f}".rstrip("0").rstrip("."))
        outcome = "check" in str(r.note) or "tuned" in str(r.note)
        rows.append(f"<tr class='{'outcome' if outcome else ''}'><td>{html.escape(r.statistic)}</td><td>{fmt(r.original_log)}</td><td>{fmt(r.synthetic)}</td><td>{html.escape(str(r.note)) if outcome else ''}</td></tr>")
    return "<table><thead><tr><th>statistic</th><th>original log</th><th>synthetic</th><th></th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def stat_cards() -> str:
    k = REAL["org_orgs_for_half"]
    items = [(f"{REAL['n_queries']:,}", f"searches in the original log, from {REAL['n_users']} analysts at {REAL['n_orgs']} organisations"),
             (f"{100 * REAL['empty_share']:.1f}%", "of them returned almost nothing (under 50 bytes)"),
             (f"{k} of {REAL['n_orgs']}", "organisations wrote half of all searches"),
             (f"{REAL['operator_share_pct']['free_text']}%", "used no operator: just words, names and numbers")]
    return "".join(f'<div class="stat"><b>{html.escape(a)}</b><span>{html.escape(b)}</span></div>' for a, b in items)


def write_page(sections) -> None:
    S = {a: f'<section id="{a}"><div class="chart">{h}</div><p class="cap">{c}</p></section>' for a, _, h, c in sections}
    h_intro, h_caption, h_finding = hierarchical_prose()
    h_table = hierarchical_table()
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Query Constellations: what do analysts type into a threat-intelligence search box?</title>
<meta name="description" content="K-means on 52k searches, rebuilt on a synthetic log so it can be shared: wildcards, credential lookups, pasted lists, and the analysts who write them.">
<script src="plotly.min.js"></script>
<style>
  :root {{ --ink:{INK}; --secondary:{INK2}; --muted:{MUTED}; --grid:{GRID}; --surface:{SURFACE}; --hot:{HOT}; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--surface); color:var(--ink); font:17px/1.6 "Helvetica Neue", Helvetica, Arial, sans-serif; }}
  .hero {{ width:100%; display:block; image-rendering:pixelated; background:#0e0e10; max-height:380px; object-fit:cover; }}
  main {{ max-width:920px; margin:0 auto; padding:24px 20px 40px; }}
  h1 {{ font-size:2.6rem; letter-spacing:-0.03em; margin:12px 0 4px; line-height:1.1; }}
  h1 small {{ display:block; font-size:1.05rem; color:var(--secondary); font-weight:400; letter-spacing:0; margin-top:8px; }}
  h2 {{ font-size:1.35rem; margin:2.8rem 0 0.4rem; }}
  .lede {{ font-size:1.12rem; }}
  .notice {{ border:1px solid var(--grid); border-left:4px solid var(--hot); border-radius:8px; background:#fff; padding:12px 16px; margin:22px 0; font-size:0.95rem; color:var(--secondary); }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:24px 0; }}
  .stat {{ border:1px solid var(--grid); border-radius:10px; padding:14px; background:#fff; }}
  .stat b {{ display:block; font-size:1.9rem; color:var(--hot); line-height:1.15; }}
  .stat span {{ color:var(--secondary); font-size:0.9rem; }}
  code, .mono {{ font-family:Menlo, Consolas, monospace; font-size:0.9em; background:#f0efec; padding:1px 5px; border-radius:4px; }}
  .chart {{ border:1px solid var(--grid); border-radius:10px; background:#fff; padding:6px; margin-top:14px; overflow:hidden; }}
  .cap {{ color:var(--secondary); font-size:0.95rem; margin:6px 4px 0; }}
  .tag {{ display:inline-block; font-size:0.7rem; letter-spacing:0.05em; text-transform:uppercase; padding:1px 7px; border-radius:99px; border:1px solid var(--grid); color:var(--secondary); margin-right:6px; vertical-align:1px; }}
  .tag.real {{ border-color:var(--hot); color:var(--hot); }}
  table {{ border-collapse:collapse; width:100%; font-size:0.9rem; background:#fff; border:1px solid var(--grid); border-radius:8px; }}
  td, th {{ border-bottom:1px solid var(--grid); padding:6px 10px; text-align:left; vertical-align:top; }}
  td:nth-child(2), td:nth-child(3), th:nth-child(2), th:nth-child(3) {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tr.outcome td {{ color:var(--secondary); font-style:italic; }}
  footer {{ max-width:920px; margin:0 auto; padding:10px 20px 50px; color:var(--secondary); font-size:0.9rem; }}
  a {{ color:#2a78d6; }}
  ul {{ padding-left:1.2rem; }}
  .wide {{ overflow-x:auto; margin-top:14px; }}
  table.hier {{ font-size:0.82rem; }}
  table.hier th, table.hier td {{ white-space:nowrap; }}
  table.hier td:nth-child(n+3), table.hier th:nth-child(n+3) {{ text-align:right; font-variant-numeric:tabular-nums; }}
  table.hier td:nth-child(1), table.hier td:nth-child(2), table.hier td:nth-child(4),
  table.hier th:nth-child(1), table.hier th:nth-child(2), table.hier th:nth-child(4) {{ text-align:left; }}
</style></head>
<body>
<img class="hero" src="hero.png" alt="">
<main>
<h1>Query Constellations<small>What do analysts actually type into a threat-intelligence search box? K-means on {REAL['n_queries']:,} searches, rebuilt so it can be shared.</small></h1>
<p class="lede">A search box with no guide rails. {REAL['n_users']} analysts at {REAL['n_orgs']} organisations typed about fifty thousand searches into a B2B threat-intelligence platform: bare “*”, lists of a hundred company names, strings of file hashes, credential look-ups for one domain at a time, queries in four scripts. Nobody had read them all. This project clusters them and asks what the groups say about the people typing.</p>
<div class="notice"><span class="tag real">original log</span> The private log cannot be shared, so it is not here. <b>Everything you can explore below runs on a synthetic log</b>: invented queries, invented organisations (<span class="mono">org-001</span>) and invented analysts (<span class="mono">analyst-001</span>), generated from generic templates and calibrated to aggregate statistics measured on the original. Charts are tagged <span class="tag">synthetic</span> when they use generated data and <span class="tag real">original aggregate</span> when they plot a number measured on the real log (no names, no query text).</div>
<div class="stats">{stat_cards()}</div>

<h2>The shape of a search</h2>
<p>Before clustering, the basics: how long are searches, which operators do they use, and what comes back?</p>
{S['length']}
{S['operators']}
{S['response']}
{S['empty']}

<h2>Who is typing</h2>
<p>Traffic is lopsided. A handful of heavy users and a long tail of people who searched a few times set the scale for everything that follows.</p>
{S['lorenz']}

<h2>Clustering</h2>
<p>Each search becomes a vector of TF-IDF weights, and K-means groups the vectors. Two details matter: <b>the recipe</b> and <b>the entities</b>. The original notebook passed raw strings to a vectorizer with <code>tokenizer=lambda x: x</code>, which silently treats every <i>character</i> as a feature (it printed 1,016 features for {REAL['n_queries']:,} searches). It still found sensible groups, because characters carry syntax: <code>*</code>, digits, Arabic script. The word recipe used here keeps operators such as <code>site:</code> as single tokens and turns one-off names into “a one-off name”.</p>
{S['elbow']}
{S['map']}
{S['sizes']}
{S['terms']}

<h2>Teams and analysts</h2>
<p>The original study found that organisations and individual analysts search consistently. In the original character-level K=50 run, an analyst's biggest cluster held a median of {100 * REAL['user_cluster50_purity_median']:.0f}% of their searches (weighted by volume, {100 * REAL['user_cluster50_purity_weighted']:.0f}%). The synthetic log is built to have this kind of habit, so the charts below show the method rather than a discovery.</p>
{S['orgtype']}
{S['wildcard']}
{S['archetypes']}
{S['archetype-profile']}

<h2>Cleaning the text first</h2>
<p>Searches contain countries, numbers, e-mail addresses and domains: the very things that make each query unique, and the very things a privacy review cares about. Replacing them with placeholders (<span class="mono">COUNTRY_NAME</span>, <span class="mono">SOME_NUMBER</span>, <span class="mono">EMAIL_NAME</span>, <span class="mono">DOMAIN_NAME</span>, plus <span class="mono">IP_ADDRESS</span>, which is new here) serves both goals: clusters form around the <i>shape</i> of a search, and one log line becomes harder to trace back to anyone. The original deck framed it as anticipating leakage: users may paste personal information into the box.</p>
{S['entities']}
{S['recipes']}
<p>Because the generator knows each query's true family, these scores are a genuine test, on synthetic data: raw text keeps top-level domains and one-off codes that can pull a family apart. The gaps are modest (a few hundredths of NMI, one random seed), so read them as a direction, not a verdict. On the original log there is no ground truth, so the same comparison would have to rest on reading clusters.</p>

<h2 id="hierarchical-method">A second method: hierarchical clustering</h2>
<p>{h_intro}</p>
<div class="wide">{h_table}</div>
<p class="cap">{h_caption}</p>
{S['hierarchical']}
{S['hierarchical-sizes']}
{S['dendrogram']}
<p>{h_finding}</p>

<h2>How faithful is the synthetic log?</h2>
<p>The generator was calibrated to the statistics in the first block of this table (up to the top-10 analyst share, where it is a little flatter). The last block compares what the same clustering recipe does on the original and on the synthetic log: the habit strength of organisations and analysts was tuned by hand until the purity rows were of the same order, and the cluster-size row is an unadjusted check.</p>
{calibration_table()}
{S['sizes-compare']}

<h2>Limits</h2>
<ul>
<li><b>Synthetic text is simpler than real text.</b> Real queries have typos, mixed languages inside one query and sessions of refinements. The generator has fixed templates, so clusters are cleaner than the real ones and scores such as NMI would be lower on real data.</li>
<li><b>Cluster themes are partly circular.</b> The synthetic log has {len(pd.read_csv(RES / 'family_stats.csv'))} hidden query families, and each cluster is named after the family that dominates it. Purity values are shown in the hover text.</li>
<li><b>Behaviour findings are assumptions here.</b> Which organisation type prefers which family is a setting of the generator, not a measurement. Only the numbers tagged “original” were measured on real searches.</li>
<li><b>Not reproduced:</b> the original notebook also looked at sessions (re-runs, small edits, filters). On the original log, re-running the same query with a changed filter gave {100 * REAL['rerun_same_query_different_size']['more_results']:.1f}% more and {100 * REAL['rerun_same_query_different_size']['fewer_results']:.1f}% fewer results. Sessions need timestamps in realistic bursts, so they are left out.</li>
</ul>
</main>
<footer>Code, generator and numbers: <a href="https://github.com/eforus-overseer/Query-Constellations">github.com/eforus-overseer/Query-Constellations</a>. Plotly.js is bundled in this folder (MIT). Header photo: “Wooden Card Catalog Furniture” by Mark Buckawicki, CC0, <a href="https://commons.wikimedia.org/wiki/File:Wooden_Card_Catalog_Furniture.jpg">Wikimedia Commons</a>, pixelized.</footer>
</body></html>"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print("wrote docs/index.html")


def main() -> None:
    import plotly

    shutil.copyfile(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", DOCS / "plotly.min.js")
    figs = [
        ("length", chart_length(), f'<span class="tag">synthetic</span>Median {RUN["length"]["median"]:.0f} characters, mean {RUN["length"]["mean"]:.0f}: pasted lists of up to {RUN["length"]["max"]:,} characters pull the mean far above the middle. The original log had a median of {REAL["query_length_chars"]["median"]} and a mean of {REAL["query_length_chars"]["mean"]:.0f}.'),
        ("operators", chart_operators(), '<span class="tag">synthetic</span>Free text dominates. The original log: site: 14%, credentials: 8%, actor: 5%, tags: 1%, free text 73%.'),
        ("response", chart_response(), '<span class="tag">synthetic</span> <span class="tag real">original aggregate</span>Near-empty responses (under 50 bytes) are treated as “no results”, as in the original notebook. Response size barely depends on query length (correlation 0.04 in the original).'),
        ("empty", chart_empty_by_theme(), '<span class="tag">synthetic</span>Per-cluster empty-result rate, from the generator&#39;s settings: a demonstration of the analysis, not a measured effect.'),
        ("lorenz", chart_lorenz(), '<span class="tag real">original aggregate</span><span class="tag">synthetic</span>The curves lie almost on top of each other because concentration was a calibration target.'),
        ("elbow", chart_elbow(), '<span class="tag real">original aggregate</span><span class="tag">synthetic</span>The original curve (orange) is the inertia the notebook measured for K=2..59. The original has no corner. The synthetic word curve steps down near K=17–19, where the generator\'s 19 hidden query families are separated: a tidy count that real logs do not offer.'),
        ("map", chart_map(), '<span class="tag">synthetic</span>Islands are families of query. Mixed regions are where families share vocabulary, for instance exact lookups of a brand and of a non-English word.'),
        ("sizes", chart_cluster_sizes(), '<span class="tag">synthetic</span>The biggest groups are lookups of one thing. Very long pasted lists are rare but each is enormous, so they are far more common in the volume of text than in the count of searches.'),
        ("terms", chart_terms(), '<span class="tag">synthetic</span>Terms like “a one-off name” stand for any private entity (a brand or handle used by fewer than five analysts). “3 words” is the number of tokens in the search.'),
        ("orgtype", chart_orgtype(), '<span class="tag">synthetic</span>Organisation types are generic descriptions. Their preferences are generator settings that illustrate the analysis.'),
        ("wildcard", chart_wildcard(), '<span class="tag">synthetic</span>Organisations are anonymous ids. The original deck suggested that analysts who start from “*” may need autocomplete or suggestions in the search bar.'),
        ("archetypes", chart_archetypes(), '<span class="tag">synthetic</span>Eight groups from a second K-means on each analyst&#39;s profile. Names come from the biggest cluster in the group.'),
        ("archetype-profile", chart_archetype_profile(), '<span class="tag">synthetic</span>Every personality still spends a big share of searches on single-entity lookups: the personalities differ in the rest.'),
        ("entities", chart_entities(), '<span class="tag">synthetic</span>Counts of searches touched by each replacement rule.'),
        ("recipes", chart_recipes(), '<span class="tag">synthetic</span>The orange bar is the word recipe with entities replaced. NMI compares clusters to the generator&#39;s hidden families.'),
        ("hierarchical", chart_hierarchical(), '<span class="tag">synthetic</span>Blue is K-means, orange is agglomerative clustering. The character runs are the original notebook&#39;s recipe. K=50 is the finer cut the original study also reported.'),
        ("hierarchical-sizes", chart_hierarchical_sizes(), '<span class="tag">synthetic</span>Sizes on the shared sample, for the headline model only. The full list of sizes is in <span class="mono">results/hierarchical_sizes.csv</span>.'),
        ("dendrogram", chart_dendrogram(), '<span class="tag">synthetic</span>Leaf labels are how many of the sample searches sit in that branch. Branches below the dashed line have not yet merged into the 20 groups; branches above it have.'),
        ("sizes-compare", chart_sizes_compare(), '<span class="tag real">original aggregate</span><span class="tag">synthetic</span>Not a target of the calibration, so differences are informative.'),
    ]
    PNG.mkdir(parents=True, exist_ok=True)
    readme_pngs = {"length", "response", "lorenz", "map", "sizes", "recipes", "hierarchical", "hierarchical-sizes", "dendrogram"}
    sections = []
    for name, fig, cap in figs:
        h = {"map": 640, "sizes": 700, "orgtype": 700, "archetype-profile": 700, "empty": 640, "archetypes": 600, "dendrogram": 680, "hierarchical": 520}.get(name, 520)
        if name in readme_pngs:
            try:
                fig.write_image(str(PNG / f"{name}.png"), width=960, height=h, scale=2)
                print(f"png assets/charts/{name}.png")
            except Exception as exc:
                print(f"skipped png for {name}: {exc}")
        sections.append((name, name, fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False, "responsive": True}), cap))
    write_page(sections)


if __name__ == "__main__":
    main()

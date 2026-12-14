"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Baumbilder: Tiefe senkrecht (Wurzel oben, X1 = Knoten 0), Blätter gleichmäßig nebeneinander; ein Wald (mehrere Teilbäume) steht nebeneinander."""

import plotly.graph_objects as go

import chl_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


# ------------------------------------------------------------------------------------------------ Bäume
def baum_layout(kanten, knoten) -> dict:
    """Position (x, y) je Knoten: y = -Tiefe, x: Blätter fortlaufend, ein innerer Knoten über dem Mittel seiner Kinder; Teilbäume (Wald) nebeneinander, Wurzel = kleinster Knoten."""
    nachbarn = {v: [] for v in knoten}
    for a, b in kanten:
        nachbarn[a].append(b)
        nachbarn[b].append(a)
    pos, besucht, naechstes = {}, set(), [0.0]

    def platziere(v, tiefe, vater):
        besucht.add(v)
        kinder = [w for w in sorted(nachbarn[v]) if w != vater and w not in besucht]
        if not kinder:
            x = naechstes[0]
            naechstes[0] += 1.0
        else:
            xs = [platziere(w, tiefe + 1, v) for w in kinder]
            x = (xs[0] + xs[-1]) / 2.0
        pos[v] = (x, -float(tiefe))
        return x

    for v in sorted(knoten):
        if v not in besucht:
            platziere(v, 0, None)
            naechstes[0] += 0.5
    return pos


def build_baum(kanten_gruppen, knoten, namen, layout_kanten, hervor_knoten=(), height=300):
    """`kanten_gruppen`: Liste (Name, Kanten, Farbe, Breite, Strich); `layout_kanten` = Kanten des Baums, nach dem die Knoten angeordnet werden (Wurzel = kleinster Knoten)."""
    pos = baum_layout(set(layout_kanten), knoten)
    fig = go.Figure()
    for name, ks, farbe, breite, strich in kanten_gruppen:
        if not ks:
            continue
        xs, ys = [], []
        for a, b in sorted(ks):
            xs += [pos[a][0], pos[b][0], None]
            ys += [pos[a][1], pos[b][1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=farbe, width=breite, dash=strich), name=name, hoverinfo="skip"))
    vs = sorted(knoten)
    fig.add_trace(go.Scatter(
        x=[pos[v][0] for v in vs], y=[pos[v][1] for v in vs], mode="markers+text", text=[namen[v] for v in vs], textposition="middle center", showlegend=False,
        textfont=dict(color="white", size=12),
        marker=dict(size=34, color=[C.COLOR_FALSCH if v in hervor_knoten else C.COLOR_KNOTEN for v in vs], line=dict(color="white", width=1)),
        hovertemplate="%{text}<extra></extra>"))
    xs_all = [p[0] for p in pos.values()]
    ys_all = [p[1] for p in pos.values()]
    fig.update_xaxes(visible=False, range=[min(xs_all) - 0.7, max(xs_all) + 0.7])
    fig.update_yaxes(visible=False, range=[min(ys_all) - 0.6, max(ys_all) + 0.6])
    return _base(fig, height)


def gruppen_lernen(gelernt, wahr, mit_fehlenden=True):
    """Kantengruppen für das Bild des gelernten Baums: richtige Kanten, falsche Kanten (gelernt, nicht wahr), fehlende wahre Kanten (gestrichelt)."""
    richtig = set(gelernt) & set(wahr)
    falsch = set(gelernt) - set(wahr)
    gruppen = [("richtig gelernt", richtig, C.COLOR_RICHTIG, 4, "solid"), ("falsche Kante", falsch, C.COLOR_FALSCH, 4, "solid")]
    if mit_fehlenden:
        gruppen.append(("wahre Kante fehlt", set(wahr) - set(gelernt), C.COLOR_FEHLT, 3, "dash"))
    return gruppen


def gruppen_wahrheit(wahr, gelernt):
    """Kantengruppen für das Bild der Wahrheit: gefundene wahre Kanten, nicht gefundene wahre Kanten."""
    return [("wahre Kante, gefunden", set(wahr) & set(gelernt), C.COLOR_RICHTIG, 4, "solid"), ("wahre Kante, nicht gefunden", set(wahr) - set(gelernt), C.COLOR_FEHLT, 4, "solid")]


def gruppen_filter(gelernt, ueberlebt):
    """Kantengruppen für Experiment 3: Kanten, die den Filter bestehen (dick), und Kanten, die ihn nicht bestehen (dünn, gestrichelt)."""
    return [("besteht den Filter", set(ueberlebt), C.COLOR_FALSCH, 4, "solid"), ("besteht ihn nicht", set(gelernt) - set(ueberlebt), "#9aa5b1", 2, "dash")]


# ------------------------------------------------------------------------------------------------ MI-Tabelle
def build_mi_heatmap(MI, namen, height=380):
    d = len(namen)
    z = [[None if i == j else float(MI[i][j]) for j in range(d)] for i in range(d)]
    fig = go.Figure(go.Heatmap(z=z, x=namen, y=namen, colorscale="Blues", zmin=0, texttemplate="%{z:.3f}", hovertemplate="%{y}, %{x}: %{z:.4f} nat<extra></extra>",
                               colorbar=dict(title="MI (nat)")))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(type="category")
    return _base(fig, height)


# ------------------------------------------------------------------------------------------------ Linien und Balken
def build_linien(xs, reihen, xtitel, ytitel, ymax=1.02, markiere=None, height=340):
    """`reihen`: Liste von Wörterbüchern {name, y, farbe, breite, se (optional), strich (optional)}; x kategorial (die Raster sind ungleichmäßig); `markiere` = Wert aus xs, der gelb hinterlegt wird."""
    fig = go.Figure()
    xs = [str(x) for x in xs]
    for r in reihen:
        if r.get("se") is not None:
            oben = [min(ymax, y + 2 * s) for y, s in zip(r["y"], r["se"])]
            unten = [max(0.0, y - 2 * s) for y, s in zip(r["y"], r["se"])]
            fig.add_trace(go.Scatter(x=xs + xs[::-1], y=oben + unten[::-1], fill="toself", fillcolor="rgba(76,120,168,0.18)", line=dict(width=0), hoverinfo="skip",
                                     showlegend=False))
        fig.add_trace(go.Scatter(x=xs, y=r["y"], mode="lines+markers", name=r["name"], line=dict(color=r["farbe"], width=r.get("breite", 3), dash=r.get("strich", "solid")),
                                 hovertemplate=f"{r['name']}, {xtitel} = %{{x}}: %{{y:.3f}}<extra></extra>"))
    if markiere is not None and str(markiere) in xs:
        fig.add_vline(x=xs.index(str(markiere)), line=dict(color="#e0b000", width=2, dash="dot"))
    fig.update_xaxes(title_text=xtitel, type="category")
    fig.update_yaxes(title_text=ytitel, range=[0, ymax])
    return _base(fig)


def build_balken(xs, ys, farben, ytitel, ymax, hover=None, height=320):
    fig = go.Figure(go.Bar(x=[str(x) for x in xs], y=ys, marker_color=farben, text=[f"{y:.2f}".replace(".", ",") for y in ys], textposition="outside",
                           hovertext=hover, hovertemplate="%{hovertext}<extra></extra>" if hover else "%{x}: %{y:.3f}<extra></extra>"))
    fig.update_yaxes(title_text=ytitel, range=[0, ymax])
    fig.update_xaxes(type="category")
    return _base(fig, height)


def build_lambda_bild(zeilen, markiere=None):
    """Anteil richtig bei N = 100 (Linie, linke Achse) und Abstand M (Balken, rechte Achse) je Stärke λ."""
    xs = [str(z["lam"]).replace(".", ",") for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=xs, y=[z["m"] for z in zeilen], name="Abstand M (nat, rechts)", marker_color="rgba(76,120,168,0.35)", yaxis="y2",
                         hovertemplate="λ = %{x}: M = %{y:.4f} nat<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[z["anteil_100"] for z in zeilen], mode="lines+markers", name="Anteil richtig bei N = 100 (links)",
                             line=dict(color=C.COLOR_RICHTIG, width=3), hovertemplate="λ = %{x}: %{y:.3f}<extra></extra>"))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 0.2], title="Abstand M (nat)", fixedrange=True, showgrid=False))
    fig.update_xaxes(title_text="Stärke λ der Kanten", type="category")
    fig.update_yaxes(title_text="Anteil richtig", range=[0, 1.02])
    return _base(fig)

"""Chow–Liu-Baum: einen Baum aus Daten schätzen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Aus einer Tabelle diskreter Variablen wird der Baum der stärksten Abhängigkeiten geschätzt: gegenseitige Information (MI) je Paar, dann der Spannbaum mit der größten MI-Summe.
Die Demo misst in erfundenen Welten (8 Variablen), wie oft der wahre Baum gefunden wird, welche Kante entscheidet, was bei reinem Rauschen herauskommt, was bei einer Wahrheit
ohne Baumform und was bei einem anderen Gewicht als der MI.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)  # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import chl_constants as C
import chl_evaluation as EV
import chl_messung as M
import chl_tabellen as T
import chl_visualization as V
from chl_layout import dunkles_design, kopf_css
from chl_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)  # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Chow–Liu-Baum – Sebastian Hanisch", layout="wide")

NAMEN = [EV.xname(i) for i in range(C.D)]


def komma(x) -> str:
    return str(x).replace(".", ",")


@st.cache_data(show_spinner=False)
def _live_e1(form, lam, n, seed):
    return EV.live_e1(EV.Settings(form=form, lam=lam, n=n, seed=seed))


@st.cache_data(show_spinner=False)
def _live_e2(welt, n, seed):
    return EV.live_e2(EV.Settings(e2=welt, e2n=n, seed=seed))


@st.cache_data(show_spinner=False)
def _live_e3(welt, n, korr, seed):
    return EV.live_e3(EV.Settings(e3=welt, e3n=n, e3k=korr, seed=seed))


@st.cache_data(show_spinner=False)
def _e4(welt, seed):
    return EV.e4_analyse(welt, seed)


@st.cache_data(show_spinner=False)
def _e4_haeufig(welt, n, seed):
    return EV.e4_haeufigkeit(EV.e4_analyse(welt, seed), n, seed)


@st.cache_data(show_spinner=False)
def _live_e5(welt, n, seed):
    return EV.live_e5(EV.Settings(e5=welt, e5n=n, seed=seed))


def zeige(kind, text):
    getattr(st, kind)(text)


def zwei_baeume(links, rechts, spalte_titel=("Gelernter Baum", "Wahrer Baum")):
    """Zwei Baumbilder nebeneinander; `links`/`rechts` = (Gruppen, Knoten, Namen, Layout-Kanten, Schlüssel)."""
    c1, c2 = st.columns(2)
    for col, (gruppen, knoten, namen, layout, key), titel in ((c1, links, spalte_titel[0]), (c2, rechts, spalte_titel[1])):
        with col:
            st.markdown(f"**{titel}**")
            st.plotly_chart(V.build_baum(gruppen, knoten, namen, layout), width="stretch", key=key)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in chl_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌳 Chow–Liu-Baum: einen Baum aus Daten schätzen")
st.markdown(
    """
Aus einer Tabelle mit **Ja/Nein-Werten** (oder wenigen Zuständen) soll ein **Baum der Abhängigkeiten** werden: Variablen sind Knoten, eine Kante heißt „hängt stark von ihr ab“.
Der **Chow–Liu-Baum** misst für jedes Paar die **gegenseitige Information** (MI, englisch mutual information) und wählt den **Spannbaum mit der größten MI-Summe**; er ist unter allen Baummodellen
das mit der größten Likelihood. Die Demo fragt, wann das den **wahren Baum** findet und wann nicht: **wie viele Zeilen** nötig sind, **welche Kante** zuerst verloren geht, was bei **reinem Rauschen**
herauskommt, was bei einer Wahrheit **ohne Baumform** und was bei einem **anderen Gewicht** als der MI.

Anwendungsbeispiel: acht erfundene Merkmale eines Fertigungsloses (je gut/schlecht), von denen man wissen will, welche Merkmale unmittelbar zusammenhängen. Alle Daten sind erfunden,
die Demo gibt keine Beratung. Sie ist ein Stück der Linie „Bäume zählen“; die Zählweise der Bäume ist immer genannt: **beschriftete Bäume über den Variablen X1 bis X8**.

Eine Kurzfassung ohne Formeln öffnet „💬 In einfachen Worten“. Weiter unten: vier weitere Abschnitte mit Messungen (**🔬 Experiment 2 bis 5**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/chow-liu-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die Demo beginnt mit einer Tabelle aus Ja-Nein-Werten, etwa zu mehreren Merkmalen eines Fertigungsloses. Gesucht ist ein Baum: Jedes Merkmal ist ein Punkt, und eine Verbindung zeichnet man nur zwischen Merkmalen, die unmittelbar zusammenhängen. Ein Zusammenhang über einen Umweg bekommt keine eigene Verbindung. Der **Chow–Liu-Baum** misst dafür zuerst, wie stark jedes Paar von Merkmalen zusammenhängt (die **gegenseitige Information**), und nimmt dann die stärksten Verbindungen, die keinen Kreis schließen.

Weil die Demo mit erfundenen Welten arbeitet, kennt sie den wahren Baum und kann nachsehen, ob das Verfahren ihn zurückholt. Das hängt von der Zahl der Zeilen ab, und stärkere Zusammenhänge sind nicht automatisch leichter zu finden. Die Demo zeigt, welche Verbindung bei einem Fehler zuerst fehlt. Das Verfahren zeichnet außerdem einen Baum, auch wenn nichts zusammenhängt: Ob eine Verbindung echt ist, sagt erst ein Test. Ist die wahre Abhängigkeit kein Baum, erfasst der beste Baum nur einen Teil davon.

Alle Daten sind erfunden. Die Aussagen gelten für diese Welten, nicht für echte Tabellen, und sie sagen nichts über Ursachen: Die Verbindungen haben keine Richtung.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/chow-liu-erklaert.html)
        """
    )
# erklaerseite:einfach:end

hb = EV.handbeispiel()
with st.expander("So funktioniert der Chow–Liu-Baum", expanded=True):
    st.markdown(
        """
1. **Zählen:** Für jedes Paar von Variablen die Häufigkeiten der Wertepaare auszählen und daraus die **gegenseitige Information** (MI) bestimmen: 0, wenn die Spalten unabhängig aussehen, größer, je stärker sie zusammenhängen.
2. **Auswählen:** Die Paare nach MI absteigend durchgehen und jede Kante aufnehmen, die **keinen Kreis** schließt (Kruskal). Nach d−1 Kanten steht der Baum.
3. **Warum das funktioniert:** Die Log-Likelihood eines Baummodells ist N·(Summe der MI seiner Kanten − Summe der Einzel-Entropien). Die Entropien hängen nicht vom Baum ab, also ist der Baum mit der größten MI-Summe der mit der größten Likelihood.
        """
    )
    st.markdown("**Ein Beispiel von Hand** (3 erfundene Spalten, 8 Zeilen):")
    st.dataframe(
        [{"Zeile": r + 1, "X1": hb["spalten"][0][r], "X2": hb["spalten"][1][r], "X3": hb["spalten"][2][r]} for r in range(8)], hide_index=True, height=250, width="stretch"
    )
    zeilen = [{"Rang": i + 1, "Kante": f"{EV.xname(a)}–{EV.xname(b)}", "MI (nat)": f"{m:.5f}".replace(".", ","), "Entscheidung": "aufgenommen" if ok else "verworfen (schließt einen Kreis)"}
              for i, ((a, b), m, ok) in enumerate(hb["protokoll"])]
    st.dataframe(zeilen, hide_index=True, width="stretch")
    ll_text = "; ".join(f"{EV.kantentext(t)}: {EV.de(v, 4)}" for t, v in hb["loglik"].items())
    st.caption(f"Gegenprobe ohne MI: die maximale Log-Likelihood der drei möglichen Bäume (nat) ist {ll_text}. Der Baum {EV.kantentext(hb['bester_ll'])} hat die größte, und das ist der Baum aus der Tabelle oben.")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**1 · Wie viele Zeilen?**")
    form = st.selectbox("Form des wahren Baums", C.FORMEN, key="form_select", help="Zufällig: jeder der 8^6 = 262.144 beschrifteten Bäume gleich wahrscheinlich; Pfad und Stern sind die beiden Extreme.")
    lam = st.select_slider("Stärke λ der Kanten", C.LAMS, key="lam_slider", format_func=komma,
                           help="Jede Kante ist ein symmetrischer Kanal: λ = 0 unabhängig, λ = 1 zwei gleiche Spalten. Bis 0,99: sehr starke Kanten sind der Gegenfall.")
    n = st.select_slider("Zeilen N", C.NS, key="n_slider", help="Zeilen des Datensatzes. Die Tabellen reichen bis N = 3200.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt den gezeigten Datensatz und die Wiederholungen; die eingefrorenen Tabellen haben eigene feste Zufalls-Seeds.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)
    st.markdown("**2 · Welche Kante entscheidet?**")
    e2 = st.selectbox("Kantenstärken", C.E2_WELTEN, key="e2_select", help="Alle Kanten 0,8 mit einem schwächeren Strang, oder zufällige Stärken je Kante.")
    e2n = st.select_slider("Zeilen N (Abschnitt 2)", C.E2_NS, key="e2n_slider", help="Zeilen des Datensatzes in Abschnitt 2.")
    st.markdown("**3 · Kanten nach Rauschen**")
    e3 = st.selectbox("Welt (Abschnitt 3)", C.E3_WELT_SCHLUESSEL, key="e3_select", format_func=lambda k: M.E3_WELTEN[k]["text"], help="Unabhängige Variablen (kein wahrer Zusammenhang) oder Welten mit wahrem Baum.")
    e3n = st.select_slider("Zeilen N (Abschnitt 3)", C.E3_NS, key="e3n_slider", help="Zeilen des Datensatzes in Abschnitt 3.")
    e3k = st.selectbox("Filter für die Kanten", C.E3_KORREKTUREN, key="e3k_select", help="Welche der 7 Kanten des Baums behalten werden: keiner, Miller–Madow-Abzug (vereinfacht, mit den nominellen Zustandszahlen), G-Test ohne oder mit Bonferroni-Korrektur.")
    st.markdown("**4 · Die Wahrheit ist kein Baum**")
    e4 = st.selectbox("Welt (Abschnitt 4)", C.E4_WELTEN, key="e4_select", help="Exakt gerechnet: Baum zum Vergleich, XOR, oder ein Ring aus 4, 6 oder 8 Bits (Kopplung J).")
    e4n = st.select_slider("Zeilen N (Abschnitt 4)", C.E4_NS, key="e4n_slider", help="Zeilen der Datensätze für die Häufigkeit der gewählten Bäume.")
    st.markdown("**5 · Welches Gewicht?**")
    e5 = st.selectbox("Welt (Abschnitt 5)", C.E5_WELTEN, key="e5_select", help="Zwei binäre Welten und eine konstruierte nichtlineare Welt (Y = X²).")
    e5n = st.select_slider("Zeilen N (Abschnitt 5)", C.E5_NS, key="e5n_slider", help="Zeilen des Datensatzes in Abschnitt 5.")

sync_query_params({"form_select": form, "lam_slider": lam, "n_slider": int(n), "seed_input": int(seed), "e2_select": e2, "e2n_slider": int(e2n), "e3_select": e3,
                   "e3n_slider": int(e3n), "e3k_select": e3k, "e4_select": e4, "e4n_slider": int(e4n), "e5_select": e5, "e5n_slider": int(e5n)})

s = EV.Settings(form=form, lam=lam, n=int(n), seed=int(seed), e2=e2, e2n=int(e2n), e3=e3, e3n=int(e3n), e3k=e3k, e4=e4, e4n=int(e4n), e5=e5, e5n=int(e5n))

# ====================================================================================================================== 1 Ein Datensatz, ein Baum

st.markdown("## 🎯 Ergebnis: ein Datensatz, ein Baum")
a1 = _live_e1(s.form, s.lam, s.n, s.seed)
m1, m2, m3 = st.columns(3)
m1.metric("Gelernter Baum gleich der Wahrheit?", "ja" if a1["richtig"] else "nein", delta=f"{len(a1['falsch'])} falsche, {len(a1['fehlt'])} fehlende Kanten", delta_color="off")
m2.metric("Größte MI eines Paars", f"{EV.de(float(a1['MI'].max()), 3)} nat", delta=f"MI einer wahren Kante bei λ = {komma(s.lam)}: {EV.de(EV.mi_der_kante(s.lam), 3)} nat", delta_color="off")
m3.metric("Zeilen", f"{s.n}", delta=f"{C.D} Variablen, {C.D * (C.D - 1) // 2} Paare", delta_color="off")
zwei_baeume(
    (V.gruppen_lernen(a1["gelernt"], a1["wahr"]), range(C.D), NAMEN, a1["gelernt"], "baum_gelernt"),
    (V.gruppen_wahrheit(a1["wahr"], a1["gelernt"]), range(C.D), NAMEN, a1["wahr"], "baum_wahr"),
)
st.caption("X1 steht als Wurzel oben (nur für die Zeichnung; ein Baum hat keine Wurzel). Grün: richtig gefunden, rot: falsche Kante, orange: wahre Kante fehlt (gestrichelt im linken Bild).")
with st.expander("Die MI aller 28 Paare und der Kruskal-Lauf dieses Datensatzes"):
    st.plotly_chart(V.build_mi_heatmap(a1["MI"], NAMEN), width="stretch", key="mi_heat")
    st.dataframe([{"Rang": i + 1, "Kante": f"{EV.xname(x)}–{EV.xname(y)}", "MI (nat)": f"{m:.4f}".replace(".", ","), "Entscheidung": "aufgenommen" if ok else "verworfen (Kreis)",
                   "wahre Kante": "ja" if (x, y) in a1["wahr"] else "nein"} for i, ((x, y), m, ok) in enumerate(a1["protokoll"])], hide_index=True, width="stretch")

anzahl_weitere = st.slider("Zahl der weiteren Datensätze", 20, 400, 100, step=20, key="weitere_n",
                           help="Wie viele neue Datensätze derselben Welt und Zeilenzahl gezogen werden (je ein neuer wahrer Baum); gezählt wird der Anteil mit genau dem wahren Baum.")
key_weitere = (s.form, s.lam, s.n, s.seed, int(anzahl_weitere))
if st.button(f"{anzahl_weitere} weitere Datensätze ziehen", key="weitere_btn", help="Die Rechenzeit wächst mit der Zahl der Datensätze und mit N."):
    with st.spinner(f"Ziehe {anzahl_weitere} Datensätze mit N = {s.n} und lerne je einen Baum ..."):
        st.session_state["weitere"] = (key_weitere, EV.weitere_e1(s, int(anzahl_weitere)))
if st.session_state.get("weitere", (None, None))[0] == key_weitere:
    w = st.session_state["weitere"][1]
    st.info(f"Von {w['R']} weiteren Datensätzen (Form {s.form}, λ = {komma(s.lam)}, N = {s.n}) ergaben **{w['richtig']}** genau den wahren Baum "
            f"({EV.prozent(w['richtig'] / w['R'], 0)}; Standardfehler bei dieser Anzahl bis zu {EV.prozent(0.5 / w['R'] ** 0.5, 0)}).")

st.markdown("---")

# ====================================================================================================================== Kernfrage

st.markdown("## ❓ Kernfrage: Wie viele Zeilen braucht der Baum?")
kurve = T.e1_kurve(s.form, s.lam)
zeige(*EV.verdict_e1(s.form, s.lam, s.n, kurve))
reihen = [{"name": f"λ = {komma(l2)}", "y": [z["richtig"] / z["R"] for z in T.e1_kurve(s.form, l2)], "farbe": "#c4cbd3", "breite": 1.5} for l2 in C.LAMS if l2 != s.lam]
reihen.append({"name": f"λ = {komma(s.lam)} (gewählt)", "y": [z["richtig"] / z["R"] for z in kurve], "farbe": C.COLOR_RICHTIG, "breite": 4, "se": [T.se(z["richtig"], z["R"]) for z in kurve]})
st.plotly_chart(V.build_linien([z["N"] for z in kurve], reihen, "Zeilen N", "Anteil richtig (Versuche)", markiere=s.n), width="stretch", key="e1_kurve")
st.caption(f"Anteil der Versuche mit genau dem wahren Baum (Einheit: Versuche, je {kurve[0]['R']} neue Datensätze mit neuem wahren Baum, Form {s.form}; Band: ± 2 Standardfehler). Eingefroren: erzeugt von `tools/chl_make_tables.py`.")

st.markdown("**Sehr starke Kanten: der Gegenfall.** Mehr Stärke heißt nicht leichter. Der Konkurrent einer Baumkante ist die Nicht-Kante, die über zwei Kanten läuft (Stärke λ·λ).")
st.plotly_chart(V.build_lambda_bild(EV.abstand_tabelle()), width="stretch", key="lam_bild")
st.caption("Zufälliger Baum, N = 100. Abstand M = MI(λ) − MI(λ²) (nat): wie weit eine Baumkante vor der Nicht-Kante liegt, die sie ersetzen könnte; er ist im Raster bei λ = 0,8 am größten und wird bei stärkeren Kanten wieder kleiner. Rechnung aus der exakten Verteilung.")

st.markdown("---")

# ====================================================================================================================== 2 Welche Kante entscheidet

st.subheader("🔬 Experiment 2: Welche Kante geht verloren?")
st.caption("Welt: zufälliger Baum aus 8 Variablen, binär. Entweder alle Kanten 0,8 und ein Strang schwächer, oder jede Kante zufällig in [0,3; 0,9].")
a2 = _live_e2(s.e2, s.e2n, s.seed)
st.markdown(f"**Ein Datensatz (N = {s.e2n}):** gelernt: {EV.kantentext(a2['gelernt'])}. " + ("Genau der wahre Baum." if a2["richtig"] else f"Falsch: {EV.kantentext(a2['falsch'])}; es fehlt: {EV.kantentext(a2['fehlt'])}."))
st.dataframe([{"Kante": f"{EV.xname(x)}–{EV.xname(y)}", "Stärke λ": EV.de(l2, 2), "MI der Kante (nat)": EV.de(EV.mi_der_kante(l2), 4), "im gelernten Baum": "ja" if (x, y) in a2["gelernt"] else "nein"}
              for (x, y), l2 in sorted(a2["lam"].items(), key=lambda t: t[1])], hide_index=True, width="stretch")
st.caption(f"Abstand M dieses wahren Baums: {EV.de(a2['m'], 4)} nat; knappste Kante (kleinster Abstand): {EV.kantentext([a2['engste']]) if a2['engste'] else 'keine'}.")
if EV.e2_ist_zufall(s.e2):
    z2 = T.e2_gemischt_zelle(s.e2n if s.e2n in C.E2_GEMISCHT_NS else 200)
    zeige(*EV.verdict_e2_gemischt(z2["N"], z2))
    zs = [T.e2_gemischt_zelle(n_) for n_ in C.E2_GEMISCHT_NS]
    st.plotly_chart(V.build_linien([z["N"] for z in zs], [
        {"name": "AUC der schwächsten Stärke", "y": [z["auc_lam_min"] for z in zs], "farbe": "#9aa5b1", "se": None},
        {"name": "AUC des Abstands M", "y": [z["auc_abstand"] for z in zs], "farbe": C.COLOR_RICHTIG},
        {"name": "Anteil richtig", "y": [z["richtig"] / z["R"] for z in zs], "farbe": C.COLOR_KNOTEN, "strich": "dot"}], "Zeilen N", "AUC bzw. Anteil richtig", markiere=z2["N"]),
        width="stretch", key="e2_auc")
    st.caption("AUC: Wahrscheinlichkeit, dass ein zufälliger Erfolg den größeren Wert hat als ein zufälliger Fehlschlag (0,5 = Raten). Einheit: Versuche (je 3000 neue Datensätze mit neuer Welt).")
else:
    lw = C.E2_LAM_DER_WELT[s.e2]
    z2 = T.e2_strang_zelle(lw, s.e2n)
    zeige(*EV.verdict_e2_strang(lw, s.e2n, z2))
    st.plotly_chart(V.build_linien(C.E2_NS, [
        {"name": f"Strang λ = {komma(l2)}", "y": [T.e2_strang_zelle(l2, n_)["richtig"] / T.e2_strang_zelle(l2, n_)["R"] for n_ in C.E2_NS],
         "farbe": C.COLOR_RICHTIG if l2 == lw else "#c4cbd3", "breite": 4 if l2 == lw else 1.5} for l2 in C.E2_LAM_W], "Zeilen N", "Anteil richtig (Versuche)", markiere=s.e2n),
        width="stretch", key="e2_strang")
    st.caption(f"Anteil der Versuche mit genau dem wahren Baum (Einheit: Versuche, je {C.R_E2_STRANG} neue Datensätze mit neuem zufälligem Baum; alle Kanten 0,8, eine zufällige Kante schwächer).")

st.markdown("---")

# ====================================================================================================================== 3 Kanten nach Rauschen

st.subheader("🔬 Experiment 3: Kanten nach Rauschen")
st.caption("Der Baum hat immer d−1 = 7 Kanten, auch wenn nichts zusammenhängt. Wie viele davon bestehen einen Filter? Einheit: Versuche (je 2000 neue Datensätze).")
a3 = _live_e3(s.e3, s.e3n, s.e3k, s.seed)
spec3 = M.E3_WELTEN[s.e3]
z3 = T.e3_zelle(s.e3, s.e3n)
zeige(*EV.verdict_e3(s.e3, s.e3n, s.e3k, z3))
st.markdown(f"**Ein Datensatz** ({spec3['text']}, N = {s.e3n}): {len(a3['ueberlebt'])} der {len(a3['gelernt'])} Kanten bestehen den Filter „{EV.e3_filtername(s.e3k)}“; Grad der Variablen im Baum: "
            + ", ".join(f"{EV.xname(v)}: {int(g)}" for v, g in enumerate(a3["grad"])) + ".")
zwei_baeume(
    (V.gruppen_filter(a3["gelernt"], a3["ueberlebt"]), range(C.D), NAMEN, a3["gelernt"], "baum_e3"),
    (V.gruppen_wahrheit(a3["wahr"], a3["gelernt"]) if a3["wahr"] else [("wahre Kante", set(), C.COLOR_RICHTIG, 4, "solid")], range(C.D), NAMEN, a3["wahr"] or {(0, 1)}, "baum_e3_wahr"),
    spalte_titel=("Gelernter Baum, Kanten nach dem Filter", "Wahre Kanten" if a3["wahr"] else "Wahre Kanten: keine (alle Variablen unabhängig)"),
)
filter_namen = [f for f in C.E3_KORREKTUREN]
mittel = [EV.e3_kennzahl(z3, f)["mittel"] for f in filter_namen]
st.plotly_chart(V.build_balken([f.replace("Bonferroni über", "Bonf.") for f in filter_namen], mittel, [C.COLOR_FALSCH if f == s.e3k else "#9aa5b1" for f in filter_namen],
                               "Kanten, die den Filter bestehen (Mittel je Versuch)", 7.8), width="stretch", key="e3_balken")
st.caption("Von den 7 Kanten des Baums im Mittel bestehende Kanten je Filter, in der gewählten Welt und bei der gewählten Zeilenzahl. Rot: der gewählte Filter.")
vz = EV.e3_verzerrung(T.e3_zelle("unabh2", s.e3n))
st.caption(f"Warum auch Unabhängige MI > 0 haben: bei N = {s.e3n} Zeilen ist die mittlere MI zweier unabhängiger Bits das {EV.de(vz['2x2'], 2)}-Fache von (r−1)(c−1)/(2N) = {EV.de(1 / (2 * s.e3n), 4)} nat "
           "(Messung; bei sehr kleinem N ist die Näherung zu klein).")

st.markdown("---")

# ====================================================================================================================== 4 Die Wahrheit ist kein Baum

st.subheader("🔬 Experiment 4: Wenn die Wahrheit kein Baum ist")
st.caption("Exakt gerechnet aus der Verteilung (alle 2^n Zustände), nicht aus Datensätzen; die Häufigkeit gewählter Bäume aus 100 gezogenen Datensätzen.")
a4 = _e4(s.e4, s.seed)
zeige(*EV.verdict_e4(a4, s.e4))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Multi-Information (nat)", EV.de(a4["itot"], 4), delta="Abhängigkeit insgesamt", delta_color="off")
m2.metric("Vom besten Baum erfasst", EV.prozent(a4["erfasst"]) if a4["erfasst"] == a4["erfasst"] else "–", delta="1 − KL / Multi-Information", delta_color="off")
m3.metric("KL des besten Baums (nat)", EV.de(a4["kl"], 4), delta="was der Baum nicht erklärt", delta_color="off")
m4.metric("Gleich gute Bäume", f"{a4['anzahl_beste']}", delta="Maximum-Spannbäume", delta_color="off")
if a4["ring"] is not None or a4["wahr"] is not None:
    ref = a4["ring"] if a4["ring"] is not None else a4["wahr"]
    zwei_baeume(
        (V.gruppen_lernen(a4["best"], ref, mit_fehlenden=True), range(a4["d"]), a4["namen"], a4["best"], "baum_e4"),
        ([("wahre Kante", ref, C.COLOR_KNOTEN, 4, "solid")], range(a4["d"]), a4["namen"], ref if a4["wahr"] is not None else a4["best"], "baum_e4_wahr"),
        spalte_titel=("Bester Baum (ein Vertreter der gleich guten)", "Wahre Abhängigkeitsstruktur (Ring)" if a4["ring"] is not None else "Wahrer Baum"),
    )
h4 = _e4_haeufig(s.e4, s.e4n, s.seed)
st.markdown(f"**{h4['R']} Datensätze mit N = {s.e4n} Zeilen** aus dieser Welt: {h4['verschieden']} verschiedene Bäume gewählt, davon {h4['gleich_gut']} Mal einer der exakt gleich guten Bäume. Häufigste:")
st.plotly_chart(V.build_balken([f"Baum {i + 1}" for i in range(len(h4["haeufigste"]))], [c / h4["R"] for _t, c in h4["haeufigste"]], [C.COLOR_KNOTEN] * len(h4["haeufigste"]), "Anteil der Datensätze", 1.1,
                               hover=[f"{EV.kantentext(t)}: {c} von {h4['R']}" for t, c in h4["haeufigste"]]), width="stretch", key="e4_haeufig")
st.caption("Bei gleich guten Bäumen entscheidet der Zufall der Stichprobe, welcher gewählt wird; der Chow–Liu-Baum ist dann nicht eindeutig. Mit der Maus über die Balken: die Kanten.")

st.markdown("---")

# ====================================================================================================================== 5 Welches Gewicht

st.subheader("🔬 Experiment 5: Welches Gewicht für die Kanten?")
st.caption("Dasselbe Verfahren (größter Spannbaum), aber mit dem Betrag der Korrelation statt der MI als Gewicht. Einheit: Versuche (1000 bzw. 2000 neue Datensätze).")
a5 = _live_e5(s.e5, s.e5n, s.seed)
z5 = EV.e5_zelle(s.e5, s.e5n)
zeige(*EV.verdict_e5(s.e5, s.e5n, z5))
st.markdown(f"**Ein Datensatz (N = {s.e5n}):** Baum nach MI: {EV.kantentext(a5['mi_baum'])}; Baum nach |Korrelation|: {EV.kantentext(a5['korr_baum'])}; wahr: {EV.kantentext(a5['wahr'])}.")
sp = [z for z in (T.lade()["e5_nichtlinear"] if s.e5 == C.E5_NICHTLINEAR else [z for z in T.lade()["e5_binaer"] if z["lam"] == (0.4 if "0,4" in s.e5 else 0.8)])]
st.plotly_chart(V.build_linien([z["N"] for z in sp], [
    {"name": "Gewicht MI", "y": [z["richtig_mi"] / z["R"] for z in sp], "farbe": C.COLOR_RICHTIG},
    {"name": "Gewicht |Korrelation|", "y": [z["richtig_korr"] / z["R"] for z in sp], "farbe": C.COLOR_FALSCH, "strich": "dash"}], "Zeilen N", "Anteil richtig (Versuche)", markiere=s.e5n),
    width="stretch", key="e5_kurve")

st.markdown("---")

# ====================================================================================================================== Grenzen

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(EV.grenzen_tabelle())

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/chow-liu-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist eine Tabelle mit $N$ Zeilen und $d$ diskreten Variablen. Gesucht ist ein Baum über den Variablen, der ihre Abhängigkeiten am besten beschreibt: der Spannbaum mit der größten Summe der gegenseitigen Information.

| Symbol | Bedeutung |
|---|---|
| $X_1,\dots,X_d$ | die Variablen (Spalten der Tabelle), $d$ ist ihre Zahl |
| $N$ | Zahl der Zeilen der Tabelle |
| $p$, $\hat p$ | gemeinsame Verteilung der Variablen bzw. ihre Häufigkeiten in den $N$ Zeilen |
| $\ln$, nat | natürlicher Logarithmus; die Einheit der Information heißt nat |
| $T$ | ein Baum über den Variablen: eine Menge von $d-1$ Kanten ohne Kreis |
| $I(X_i;X_j)$, $\hat I$ | gegenseitige Information (mutual information) eines Paares; mit Dach: aus den Häufigkeiten geschätzt |
| $H(X_i)$, $\hat H$ | Entropie einer Variablen; mit Dach: aus den Häufigkeiten geschätzt |
| $I_{\text{ges}}$ | Multi-Information: $\sum_i H(X_i)-H(X)$, die Abhängigkeit insgesamt |
| $p_T$ | die Verteilung des Baummodells zu $T$ |
| $\mathrm{KL}(p\,\|\,p_T)$ | Kullback–Leibler-Divergenz: was der Baum von der Wahrheit nicht erklärt |
| $\ell(T)$ | Log-Likelihood des Baums |
| $r$, $c$ | Zahl der Zustände zweier Variablen |
| $G$, $\chi^2$ | Prüfgröße des G-Tests und ihre Näherungsverteilung bei Unabhängigkeit |
| $\alpha$, $m$ | Niveau eines Tests und Zahl der Tests (Bonferroni-Korrektur) |
| $\lambda$ | Stärke einer Kante der erfundenen Welt (0: unabhängig, 1: zwei gleiche Spalten) |
| $M$, $W_T(f)$, $f$, $e$ | Abstand $M$; $f$ eine Nicht-Kante, $W_T(f)$ ihr Weg im Baum, $e$ eine Kante auf diesem Weg |
| $H_b$ | binäre Entropie (in nat) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/chow-liu-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegenseitige Information** (mutual information) eines Paares:
$$I(X_i;X_j)=\sum_{a,b}p_{ij}(a,b)\,\ln\frac{p_{ij}(a,b)}{p_i(a)\,p_j(b)}\ \ge 0 .$$

**Baummodell.** Zu einem Baum $T$ gehört die Verteilung
$$p_T(x)=\prod_{i} p_i(x_i)\prod_{(i,j)\in T}\frac{p_{ij}(x_i,x_j)}{p_i(x_i)\,p_j(x_j)} .$$

**Abstand zur Wahrheit.** Mit $I_{\text{ges}}=\sum_i H(X_i)-H(X)$ (Multi-Information) gilt
$$\mathrm{KL}(p\,\|\,p_T)=I_{\text{ges}}-\sum_{(i,j)\in T}I(X_i;X_j) .$$
Der Baum mit der größten MI-Summe minimiert also die KL-Divergenz. Aus Daten ersetzt man $p$ durch $\hat p$; dann ist die Log-Likelihood
$$\ell(T)=N\Big(\sum_{(i,j)\in T}\hat I(X_i;X_j)-\sum_i\hat H(X_i)\Big),$$
und der größte Spannbaum auf den Gewichten $\hat I$ (Kruskal) ist der Maximum-Likelihood-Baum.

**Verzerrung.** Bei Unabhängigkeit ist $\hat I>0$ im Mittel:
$$\mathbb E[\hat I]\approx\frac{(r-1)(c-1)}{2N}\qquad\text{(Näherung; exakt wird in Experiment 3 gerechnet).}$$
Der Abzug, den die Demo „Miller–Madow“ nennt, zieht diesen Näherungswert ab. Er geht auf eine Korrektur der geschätzten Entropie um (Zahl der besetzten Fächer $-\,1)/(2N)$ zurück (Miller 1955, zitiert nach Paninski); die Demo setzt dafür die nominellen Zustandszahlen $r$ und $c$ ein, nicht die besetzten Fächer. Die Prüfgröße $G=2N\hat I$ ist bei Unabhängigkeit näherungsweise $\chi^2_{(r-1)(c-1)}$-verteilt; die Bonferroni-Korrektur teilt das Niveau $\alpha$ durch die Zahl der Tests $m$ (7 Kanten oder 28 Paare):
$$\alpha_{\text{je Test}}=\alpha/m .$$

**Abstand $M$** (nur binäre, symmetrische Kanäle). Zu einer Nicht-Kante $f$ gehört der Weg $W_T(f)$ im Baum, die Stärke von $f$ ist das Produkt der Stärken auf dem Weg:
$$M=\min_{f\notin T}\Big(\min_{e\in W_T(f)}I(e)-I(f)\Big)\ ,\qquad M(\lambda)=I(\lambda)-I(\lambda^2)\ \text{ bei gleichen Stärken},\quad I(\lambda)=\ln 2-H_b\!\Big(\frac{1-\lambda}{2}\Big).$$
Je kleiner $M$, desto knapper ist die Entscheidung zwischen einer Baumkante und ihrer stärksten Konkurrentin.

**Zufallsrate.** Fällt in Experiment 2 eine Kante aus, ohne dass eine bestimmte Kante gefährdet ist, trifft es jede der 7 Kanten mit Wahrscheinlichkeit $1/7\approx 14\,\%$.

**Literatur.** Gelesen (in den Teilen zum Verfahren bzw. zur Verzerrung): V. Y. F. Tan, A. Anandkumar und A. S. Willsky, *Learning High-Dimensional Markov Forest Distributions: Analysis of Error Rates*, Journal of Machine Learning Research 12 (2011); L. Paninski, *Estimation of Entropy and Mutual Information*, Neural Computation 15 (2003).
Nach diesen Arbeiten zitiert, nicht im Original gelesen: Chow und Liu (1968) zum Baumverfahren und Kruskal (1956) zum Spannbaum (nach Tan u. a.), Miller (1955) zur Verzerrung (nach Paninski).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

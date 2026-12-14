"""Verdikte (reine Funktionen) an handgesetzten Zeilen: Art (success/info/warning), Schwellen und jede Zahl im Text; mindestens ein Fall ohne Effekt je Experiment."""

import math

import pytest

import chl_constants as C
import chl_evaluation as EV
import chl_tabellen as T


def _kurve(*paare, R=100):
    return [{"N": n, "R": R, "richtig": k} for n, k in paare]


# ---------------------------------------------------------------------------------------------------------------------- Experiment 1

def test_e1_schwellen_und_zahlen_im_text():
    kurve = _kurve((25, 10), (50, 60), (100, 95), (200, 100))
    kind, text = EV.verdict_e1("zufällig", 0.6, 100, kurve)
    assert kind == "success" and "**95,0 %**" in text and "von 100 Versuchen" in text and f"Standardfehler {EV.prozent(math.sqrt(0.95 * 0.05 / 100))}" in text
    assert "erstmals bei N = 100 erreicht (bei N = 50 waren es 60,0 %)" in text
    assert EV.verdict_e1("zufällig", 0.6, 50, kurve)[0] == "info" and EV.verdict_e1("zufällig", 0.6, 25, kurve)[0] == "warning"
    assert EV.verdict_e1("zufällig", 0.6, 90, _kurve((90, 90)))[0] == "success"       # 0,9 genau gehört noch zu „success“
    assert EV.verdict_e1("zufällig", 0.6, 90, _kurve((90, 89)))[0] == "info"


def test_e1_ohne_effekt_null_treffer_und_nie_90_prozent():
    kurve = _kurve((25, 0), (50, 0), (100, 0), R=500)
    kind, text = EV.verdict_e1("zufällig", 0.2, 50, kurve)
    assert kind == "info" and "In keinem Versuch richtig" in text and "Verzerrung 1/(2N) = 0,0100 nat" in text and "werden 90 % nicht erreicht" in text
    assert f"{EV.de(EV.W.mi_binaer(0.2), 4)} nat" in text


def test_e1_starke_kanten_nennen_den_abstand_m():
    z = T.e1_kurve("zufällig", 0.95)
    kind, text = EV.verdict_e1("zufällig", 0.95, 100, z)
    assert "Sehr starke Kanten machen es hier schwerer" in text and "0,0779 nat" in text and "0,1463" in text and "λ = 0,95" in text
    assert "Sehr starke Kanten" not in EV.verdict_e1("zufällig", 0.6, 100, T.e1_kurve("zufällig", 0.6))[1]


def test_e1_gegenfall_in_der_messung_staerker_ist_nicht_leichter():
    p = {lam: T.e1_zelle("zufällig", lam, 100)["richtig"] / C.R_E1 for lam in C.LAMS}
    assert p[0.8] > p[0.9] > p[0.95] > p[0.99] and p[0.6] > p[0.4] > p[0.2]
    assert [round(p[x], 2) for x in (0.4, 0.8, 0.9, 0.95, 0.99)] == [0.74, 0.96, 0.85, 0.53, 0.01]


# ---------------------------------------------------------------------------------------------------------------------- Experiment 2

def test_e2_strang_faelle():
    z = {"R": 1500, "richtig": 1000, "fehl": 500, "fehlt_schwache": 480}
    kind, text = EV.verdict_e2_strang(0.3, 100, z)
    assert kind == "warning" and "**480 von 500**" in text and "14,3 %" in text and "66,7 %" in text
    assert EV.verdict_e2_strang(0.3, 100, {**z, "fehlt_schwache": 300})[0] == "info"
    assert EV.verdict_e2_strang(0.3, 400, {**z, "richtig": 1500, "fehl": 0, "fehlt_schwache": 0})[0] == "success"
    kind, text = EV.verdict_e2_strang(0.8, 50, {"R": 1500, "richtig": 900, "fehl": 600, "fehlt_schwache": 90})
    assert kind == "info" and "in 90 davon fehlte die zufällig gewählte Kante" in text and "14,3 %" in text


def test_e2_gemischt_text_und_auc_regel():
    z = {"N": 200, "R": 3000, "richtig": 2652, "fehl": 348, "fehlt_schwaechste": 209, "fehlt_engste": 223, "ein_kante": 329,
         "auc_lam_min": 0.646, "auc_abstand": 0.704, "se_a": 0.016, "se_b": 0.015, "se_diff": 0.015}
    kind, text = EV.verdict_e2_gemischt(200, z)
    assert kind == "info" and "88,4 %" in text and "60 %" in text and "64 %" in text and "1/7 = 14 %" in text and "0,646" in text and "0,704" in text
    assert "besser voraus" in text                                                         # Unterschied 0,058 ≥ 2 · 0,015
    assert "Zwei oder mehr falsche Kanten haben 5 % der Fehlfälle, genau eine 95 %" in text           # 19 von 348 beziehungsweise 329 von 348
    assert "Kein sicherer Unterschied" in EV.auc_unterschied_text(0.6, 0.62, 0.02) and "besser voraus" in EV.auc_unterschied_text(0.6, 0.65, 0.02)
    assert EV.verdict_e2_gemischt(800, {**z, "fehl": 0, "richtig": 3000})[0] == "success"


# ---------------------------------------------------------------------------------------------------------------------- Experiment 3

def test_e3_unabhaengig_zahlen_und_arten():
    z = T.e3_zelle("unabh2", 200)
    R = z["R"]
    kind, text = EV.verdict_e3("unabh2", 200, "p = 0,05", z)
    mittel = z["p = 0,05"]["summe"] / R
    assert kind == "warning" and f"**{EV.de(mittel, 2)}**" in text and f"**{EV.prozent(z['p = 0,05']['mind1'] / R)}**" in text and "0,35" in text and "Keine einzige ist wahr" in text
    assert "Symmetrie: 2 · 7 / 8 = 1,75" in text
    kind, text = EV.verdict_e3("unabh2", 200, "keine", z)
    assert kind == "info" and "immer 7 Kanten" in text and "keine davon ist wahr" in text
    kind, text = EV.verdict_e3("unabh2", 200, "Bonferroni über 28 Paare", z)
    assert kind == "info" and "Nominal wären es höchstens 5 %" in text
    assert "kein Test" in EV.verdict_e3("unabh2", 200, "Miller–Madow", z)[1]


def test_e3_hub_falle_nennt_die_grade_beider_zustandszahlen():
    z = T.e3_zelle("unabhmix", 200)
    text = EV.verdict_e3("unabhmix", 200, "p = 0,05", z)[1]
    g4, g4mm, g2 = EV.e3_grad(z, "4"), EV.e3_grad(z, "4", True), EV.e3_grad(z, "2")
    assert f"mit 4 Zuständen {EV.de(g4, 2)}" in text and f"Miller–Madow-Abzug {EV.de(g4mm, 2)}" in text and f"mit 2 Zuständen {EV.de(g2, 2)}" in text and "1,75" in text
    assert g4 > 3.0 and g4mm < g4


def test_e3_welten_mit_struktur():
    z = T.e3_zelle("baum2_06", 200)
    kind, text = EV.verdict_e3("baum2_06", 200, "p = 0,05", z)
    assert kind == "success" and "100,0 %" in text and "7,00" in text
    kind, text = EV.verdict_e3("baum2_04", 50, "keine", T.e3_zelle("baum2_04", 50))
    assert kind == "info" and "%" in text
    zw = T.e3_zelle("wald", 200)
    text = EV.verdict_e3("wald", 200, "Bonferroni über 7 Kanten", zw)[1]
    assert "6 Kanten" in text and EV.prozent(zw["wald_genau"]["Bonferroni über 7 Kanten"] / zw["R"]) in text
    assert "Zum Abschneiden braucht es einen Test" in EV.verdict_e3("wald", 200, "Miller–Madow", zw)[1]


def test_e3_kennzahl_keine_und_filterreihenfolge():
    z = T.e3_zelle("unabh2", 100)
    assert EV.e3_kennzahl(z, "keine") == {"mittel": 7.0, "mind1": 1.0}
    m = [EV.e3_kennzahl(z, f)["mittel"] for f in ("p = 0,05", "Bonferroni über 7 Kanten", "Bonferroni über 28 Paare")]
    assert m[0] > m[1] > m[2]
    assert set(EV.e3_filtername(k) for k in C.E3_KORREKTUREN) and all(EV.e3_filtername(k) for k in C.E3_KORREKTUREN)


# ---------------------------------------------------------------------------------------------------------------------- Experiment 4

def test_e4_xor_baum_ring():
    a = EV.e4_analyse(C.E4_XOR, 1)
    kind, text = EV.verdict_e4(a, C.E4_XOR)
    assert kind == "warning" and a["anzahl_beste"] == 3 and a["erfasst"] == pytest.approx(0.0, abs=1e-9) and "ln 2 = 0,693 nat" in text and "3 möglichen Bäume" in text
    b = EV.e4_analyse(C.E4_BAUM, 1)
    kind, text = EV.verdict_e4(b, C.E4_BAUM)
    assert kind == "success" and b["erfasst"] == pytest.approx(1.0, abs=1e-9) and b["kl"] == pytest.approx(0.0, abs=1e-9) and b["anzahl_beste"] == 1 and len(b["wahr"]) == 7
    r = EV.e4_analyse(C.e4_text_ring(4, 0.5), 1)
    kind, text = EV.verdict_e4(r, C.e4_text_ring(4, 0.5))
    assert kind == "info" and r["anzahl_beste"] == 4 and 0.5 < r["erfasst"] < 1.0 and EV.prozent(r["erfasst"]) in text and "4 Bäume sind gleich gut" in text


def test_e4_ring_alle_groessen_gegen_die_werte_der_handrechnung():
    erwartet = {(4, 0.3): 0.782, (6, 0.3): 0.835, (8, 0.3): 0.875, (4, 0.6): 0.857, (6, 0.6): 0.857, (8, 0.6): 0.880, (4, 1.0): 0.942, (6, 1.0): 0.921, (8, 1.0): 0.916}
    for n, J in C.E4_RINGE:
        a = EV.e4_analyse(C.e4_text_ring(n, J), 1)
        assert a["anzahl_beste"] == n and a["d"] == n and a["kl"] > 0 and 0 < a["erfasst"] < 1
        if (n, J) in erwartet:
            assert a["erfasst"] == pytest.approx(erwartet[(n, J)], abs=6e-4), (n, J)
    r4 = EV.e4_analyse(C.e4_text_ring(4, 0.5), 1)
    assert r4["kl"] == pytest.approx(0.09262, abs=5e-6) and r4["itot"] == pytest.approx(0.5476, abs=5e-5) and r4["erfasst"] == pytest.approx(0.8309, abs=5e-5)
    assert EV.e4_analyse(C.e4_text_ring(6, 0.6), 1)["erfasst"] == pytest.approx(EV.e4_analyse(C.e4_text_ring(4, 0.6), 1)["erfasst"], abs=1e-3)   # nicht monoton in der Ringlänge


def test_e4_haeufigkeit_ring_waehlt_nur_gleich_gute_baeume_und_xor_alle_drei():
    a = EV.e4_analyse(C.e4_text_ring(4, 0.5), 1)
    h = EV.e4_haeufigkeit(a, 800, 1)
    assert h["R"] == C.E4_REPLIKEN and h["gleich_gut"] >= 0.8 * h["R"] and sum(c for _t, c in h["haeufigste"]) <= h["R"]
    hx = EV.e4_haeufigkeit(EV.e4_analyse(C.E4_XOR, 1), 400, 1)
    assert hx["verschieden"] == 3 and all(abs(c / hx["R"] - 1 / 3) < 4 * math.sqrt(2 / 9 / hx["R"]) for _t, c in hx["haeufigste"])


# ---------------------------------------------------------------------------------------------------------------------- Experiment 5

def test_e5_nichtlinear_und_binaer():
    z = T.e5_nichtlinear_zelle(300)
    kind, text = EV.verdict_e5(C.E5_NICHTLINEAR, 300, z)
    assert kind == "info" and EV.prozent(z["richtig_mi"] / z["R"]) in text and EV.prozent(z["richtig_korr"] / z["R"]) in text and "50 %" in text and "gebaut" in text
    zb = T.e5_binaer_zelle(0.8, 200)
    kind, text = EV.verdict_e5(C.E5_WELTEN[1], 200, zb)
    assert kind == "success" and f"{zb['R'] - zb['verschieden']} von {zb['R']}" in text
    zk = T.e5_binaer_zelle(0.4, 25)
    assert EV.verdict_e5(C.E5_WELTEN[0], 25, zk)[0] == "info"        # bei 25 Zeilen sind die Bäume in mehr als 1 % der Datensätze verschieden


# ---------------------------------------------------------------------------------------------------------------------- Grenzen, Handbeispiel

def test_grenzen_tabelle_hat_zahlen_aus_der_messung():
    t = EV.grenzen_tabelle()
    zr = T.e3_zelle("unabh2", 200)
    assert f"{EV.de(zr['p = 0,05']['summe'] / zr['R'], 2)} Kanten" in t and "Wahrheit ist ein Baum" in t and "Der Baum sagt etwas über Ursachen" in t
    assert t.count("\n|") >= 11


def test_handbeispiel_der_app():
    hb = EV.handbeispiel()
    assert hb["baum"] == frozenset({(0, 1), (0, 2)}) == hb["bester_ll"]
    assert [ok for _e, _w, ok in hb["protokoll"]] == [True, True, False]


def test_formatierung():
    assert EV.de(0.5) == "0,5" and EV.prozent(0.1234) == "12,3 %" and EV.xname(0) == "X1" and EV.kantentext({(1, 3), (0, 1)}) == "X1–X2, X2–X4" and EV.kantentext(set()) == "keine"

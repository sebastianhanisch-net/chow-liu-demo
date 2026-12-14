"""Jede Zahl aus README, App-Text und Preset-Hilfen, nachgerechnet (DEMO-PLAYBOOK §4): aus der eingefrorenen Datei, den exakten Rechnungen und den Auswertungsfunktionen der App.

Zähleinheit überall: Versuche (ein Versuch = ein neuer Datensatz mit neuem wahren Baum); Ausnahme Experiment 4: exakte Rechnung aus der Verteilung."""

import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

import chl_constants as C
import chl_evaluation as ev
import chl_tabellen as T
import chl_world as W

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TAB = T.lade()


def pz(k, n, stellen=1):
    return ev.prozent(k / n, stellen)


def e1(form, lam, n):
    z = T.e1_zelle(form, lam, n)
    return pz(z["richtig"], z["R"])


def _in_readme(text):
    assert text in README, text


# ---------------------------------------------------------------------------------------------------------------------- Experiment 1

def test_e1_kernbotschaft_und_tabellenzeile():
    assert C.R_E1 == 2000 and "2.000 Versuche je Zelle" in README
    z = T.e1_zelle("zufällig", 0.6, 100)
    assert z["R"] == 2000 and f"{ev.de(100 * T.se(z['richtig'], z['R']), 1)} %" == "0,4 %"
    for text in (f"N = 100 Zeilen findet das Verfahren den Baum in {e1('zufällig', 0.6, 100)} der Versuche (Standardfehler 0,4 %), bei N = 50 in {e1('zufällig', 0.6, 50)}",
                 f"λ = 0,6: N = 25 {e1('zufällig', 0.6, 25)}, N = 50 {e1('zufällig', 0.6, 50)}, N = 100 {e1('zufällig', 0.6, 100)}, N = 200 {e1('zufällig', 0.6, 200)}",
                 f"λ = 0,4: N = 100 {e1('zufällig', 0.4, 100)}, N = 200 {e1('zufällig', 0.4, 200)}",
                 f"λ = 0,2: N = 400 {e1('zufällig', 0.2, 400)}, N = 800 {e1('zufällig', 0.2, 800)}"):
        _in_readme(text)


def test_e1_formen_bei_n_100():
    _in_readme(f"Pfad {e1('Pfad', 0.6, 100)}, zufälliger Baum {e1('zufällig', 0.6, 100)}, Stern {e1('Stern', 0.6, 100)} (je 2.000 Versuche)")
    assert T.e1_zelle("Pfad", 0.6, 100)["R"] == T.e1_zelle("Stern", 0.6, 100)["R"] == 2000


def test_e1_sehr_starke_kanten_und_abstand_m():
    _in_readme(f"λ = 0,8 {e1('zufällig', 0.8, 100)}, λ = 0,9 {e1('zufällig', 0.9, 100)}, λ = 0,95 {e1('zufällig', 0.95, 100)}, λ = 0,99 {e1('zufällig', 0.99, 100)}")
    _in_readme(f"bei N = 100 sind es {e1('zufällig', 0.8, 100)} (λ = 0,8), {e1('zufällig', 0.9, 100)} (λ = 0,9), {e1('zufällig', 0.95, 100)} (λ = 0,95) und {e1('zufällig', 0.99, 100)} (λ = 0,99)")
    m = {lam: W.abstand_m(lam) for lam in (0.8, 0.9, 0.95, 0.99)}
    _in_readme(f"0,1463 bei λ = 0,8, danach {ev.de(m[0.9], 4)}, {ev.de(m[0.95], 4)}, {ev.de(m[0.99], 4)}")
    assert [ev.de(m[x], 4) for x in (0.8, 0.9, 0.95, 0.99)] == ["0,1463", "0,1154", "0,0779", "0,0243"]
    tab = ev.abstand_tabelle()
    assert [z["lam"] for z in tab] == list(C.LAMS) and max(tab, key=lambda z: z["m"])["lam"] == 0.8
    assert all(0 <= z["anteil_100"] <= 1 for z in tab)


def test_e1_kurve_monoton_in_n_ab_dem_ersten_treffer():
    for lam in C.LAMS:
        werte = [z["richtig"] / z["R"] for z in T.e1_kurve("zufällig", lam)]
        assert all(b >= a - 0.02 for a, b in zip(werte, werte[1:])), lam           # innerhalb von etwa 2 Standardfehlern monoton
        assert werte[-1] >= 0.99


def test_e1_ein_kanten_fehler_nur_ab_n_100_ueberwiegend():
    z50, z100, z200 = (T.e1_zelle("zufällig", 0.4, n) for n in (50, 100, 200))
    assert z50["ein_kante"] / z50["fehl"] < 0.6 < 0.9 < z100["ein_kante"] / z100["fehl"] and z200["ein_kante"] == z200["fehl"]


# ---------------------------------------------------------------------------------------------------------------------- Experiment 2

def test_e2_strang_zeile():
    z = T.e2_strang_zelle(0.3, 200)
    assert z["R"] == 1500 == C.R_E2_STRANG
    _in_readme(f"N = 200 (1.500 Versuche): {pz(z['richtig'], z['R'])} richtig; in allen {z['fehl']} Fehlfällen dieser Stichprobe fehlt die schwache Kante (in einer unabhängigen Nachrechnung mit 24.000 Versuchen in 99,85 %), jeweils mit genau einer falschen Kante")
    assert z["fehlt_schwache"] == z["fehl"] == z["ein_kante"] == 344


def test_e2_gemischt_zeilen():
    z = {n: T.e2_gemischt_zelle(n) for n in C.E2_GEMISCHT_NS}
    assert all(v["R"] == 3000 == C.R_E2_GEMISCHT for v in z.values())
    _in_readme(f"fehlt die schwächste Kante in {pz(z[200]['fehlt_schwaechste'], z[200]['fehl'])} der Fehlfälle (bei zufälliger Wahl unter den 7 Kanten wären es 1/7 ≈ {ev.prozent(1 / 7)})")
    f = lambda key, ns=(50, 100, 200, 400): " / ".join(ev.de(z[n][key], 3) for n in ns)   # noqa: E731
    _in_readme(f"schwächste Stärke {f('auc_lam_min')}, Abstand M {f('auc_abstand')} bei N = 50 / 100 / 200 / 400; Bootstrap-Standardfehler des Unterschieds {f('se_diff')}")
    diffs = " / ".join(ev.de(z[n]["auc_abstand"] - z[n]["auc_lam_min"], 3) for n in (50, 100, 200, 400))
    _in_readme(f"Unterschied {diffs}")
    assert [z[n]["auc_abstand"] - z[n]["auc_lam_min"] > 2 * z[n]["se_diff"] for n in (50, 100, 200, 400)] == [True, False, True, True]
    vielfache = " / ".join(ev.de((z[n]["auc_abstand"] - z[n]["auc_lam_min"]) / z[n]["se_diff"], 1) for n in (50, 100, 200, 400))
    _in_readme(f"({vielfache} Standardfehler): bei N = 50 und N = 100 grenzwertig, ab N = 200 deutlich")      # N = 50: 2,1 Standardfehler, N = 100: 1,9
    assert z[200]["fehl"] == 348                                                                              # nur 348 Fehlfälle: Standardfehler der Anteile rund 3 Punkte
    _in_readme("das sind nur 348 Fehlfälle (Standardfehler rund 3 Punkte)")
    zwei = lambda n: pz(z[n]["fehl"] - z[n]["ein_kante"], z[n]["fehl"])   # noqa: E731
    _in_readme(f"mit zwei oder mehr falschen Kanten {zwei(50)} der Fehlfälle bei N = 50, {zwei(100)} bei N = 100, {zwei(200)} bei N = 200")


def test_zufallsrate_ein_siebtel():
    assert ev.prozent(1 / 7) == "14,3 %" and "1/7 ≈ 14,3 %" in README and "1/7 = 14 %" in ev.verdict_e2_gemischt(200, T.e2_gemischt_zelle(200))[1]


# ---------------------------------------------------------------------------------------------------------------------- Experiment 3

def test_e3_rauschen_zeile():
    z = T.e3_zelle("unabh2", 200)
    R = z["R"]
    assert R == 2000 == C.R_E3
    m = lambda f: ev.de(z[f]["summe"] / R, 2)   # noqa: E731
    mind = lambda f: pz(z[f]["mind1"], R)       # noqa: E731
    _in_readme(f"im Mittel bestehen {m('p = 0,05')} (p = 0,05 je Kante), {m('Bonferroni über 7 Kanten')} (Bonferroni über 7) und {m('Bonferroni über 28 Paare')} (Bonferroni über 28 Paare) den G-Test; "
               f"mindestens eine Kante in {mind('p = 0,05')}, {mind('Bonferroni über 7 Kanten')} und {mind('Bonferroni über 28 Paare')} der Versuche")
    _in_readme(f"bestehen im Mittel {m('p = 0,05')} Kanten einen G-Test ohne Korrektur, und in {mind('p = 0,05')} der Versuche mindestens eine")
    bon = {n: pz(T.e3_zelle("unabh2", n)["Bonferroni über 28 Paare"]["mind1"], R) for n in C.E3_NS}
    _in_readme(f"Bei Bonferroni über 28 Paare: N = 25 {bon[25]}, N = 50 {bon[50]}, N = 100 {bon[100]}, N = 400 {bon[400]}")
    _in_readme("Nur bei N = 25 liegt der Wert mehr als 3 Standardfehler über 5 %")
    abw = {n: (T.e3_zelle("unabh2", n)["Bonferroni über 28 Paare"]["mind1"] / R - 0.05) / math.sqrt(0.05 * 0.95 / R) for n in C.E3_NS}
    assert abw[25] > 3 and all(abs(abw[n]) <= 2 for n in (50, 100, 200, 400))
    assert z["grad"]["2"]["summe"] == 14 * R                              # der Baum hat immer 7 Kanten


def test_e3_miller_madow_ist_kein_test():
    z = T.e3_zelle("unabh2", 200)
    _in_readme(f"{ev.de(z['Miller–Madow']['summe'] / z['R'], 2)} von 7 Kanten bestehen ihn bei N = 200")
    assert z["Miller–Madow"]["summe"] / z["R"] > 6.0


def test_e3_hub_falle():
    z = T.e3_zelle("unabhmix", 200)
    _in_readme(f"mittlerer Grad der 4-Zustands-Variablen {ev.de(ev.e3_grad(z, '4'), 2)} (bei gleicher Zustandszahl 1,75), mit Miller–Madow-Abzug {ev.de(ev.e3_grad(z, '4', True), 2)}")
    assert 2 * 7 / 8 == 1.75 and "Symmetrie: 2 · 7 / 8 = 1,75" in ev.verdict_e3("unabh2", 200, "p = 0,05", T.e3_zelle("unabh2", 200))[1]
    # Zählweise des Grades: Summe der Grade der Variablen dieser Zustandszahl ÷ Zahl dieser Variablen ÷ Versuche
    g = z["grad"]
    assert g["4"]["variablen"] == 2 and g["2"]["variablen"] == 6 and g["4"]["summe"] + g["2"]["summe"] == 14 * z["R"]


def test_e3_verzerrung_exakt():
    b = TAB["exakt"]["bias_2x2"]
    _in_readme(f"exakt {ev.de(b['10'], 3)} bei N = 10, {ev.de(b['25'], 3)} bei N = 25, {ev.de(b['50'], 3)} bei N = 50, {ev.de(b['100'], 3)} bei N = 100")
    _in_readme(f"bei N = 12: {ev.de(TAB['exakt']['verhaeltnis_2x4_zu_2x2_N12'], 3)} gegen 2×2")
    # Simulation (Tabelle) gegen die Exaktwerte
    for n, ex in ((25, b["25"]), (50, b["50"]), (100, b["100"])):
        assert ev.e3_verzerrung(T.e3_zelle("unabh2", n))["2x2"] == pytest.approx(ex, abs=0.02)     # Stichprobe von 2.000 Versuchen × 28 Paaren gegen die exakte Erwartung


def test_e3_wald_und_baeume():
    z = T.e3_zelle("wald", 200)
    R = z["R"]
    gen = {f: pz(z["wald_genau"][f], R) for f in C.E3_KORREKTUREN[2:]}
    tausend = lambda x: f"{x:,}".replace(",", ".")   # noqa: E731
    _in_readme(f"alle 6 stehen im gelernten Baum in {tausend(z['alle_wahren_im_baum'])} von {tausend(R)} Versuchen")
    _in_readme(f"{gen['p = 0,05']} (p = 0,05), {gen['Bonferroni über 7 Kanten']} (Bonferroni über 7) und {gen['Bonferroni über 28 Paare']} (Bonferroni über 28)")
    assert z["wahr_kanten"] == 6 and T.e3_zelle("baum2_06", 200)["richtig"] == R


# ---------------------------------------------------------------------------------------------------------------------- Experiment 4

def test_e4_xor_und_ringe():
    x = ev.e4_analyse(C.E4_XOR, 1)
    assert x["kl"] == pytest.approx(math.log(2), abs=1e-12) and ev.de(math.log(2), 3) == "0,693" and x["anzahl_beste"] == 3
    r4 = ev.e4_analyse(C.e4_text_ring(4, 0.5), 1)
    _in_readme(f"4 Bäume gleich gut, KL {ev.de(r4['kl'], 4)} nat von {ev.de(r4['itot'], 4)} nat, der beste Baum erfasst {ev.prozent(r4['erfasst'])}")
    assert r4["anzahl_beste"] == 4
    r6 = ev.e4_analyse(C.e4_text_ring(6, 0.6), 1)
    _in_readme(f"Ring aus 6 Bits, J = 0,6: 6 Bäume gleich gut, {ev.prozent(r6['erfasst'])} erfasst")
    assert r6["anzahl_beste"] == 6


# ---------------------------------------------------------------------------------------------------------------------- Experiment 5

def test_e5_zeilen():
    b = T.e5_binaer_zelle(0.8, 100)
    tausend = f"{b['R']:,}".replace(",", ".")
    _in_readme(f"MI und der Betrag der Korrelation geben bei λ = 0,8 in {b['verschieden']} von {tausend} Datensätzen verschiedene Bäume (je {pz(b['richtig_mi'], b['R'])} richtig)")
    assert b["richtig_mi"] == b["richtig_korr"]
    v = {(lam, nn): T.e5_binaer_zelle(lam, nn)["verschieden"] for lam in (0.4, 0.8) for nn in (25, 50, 100)}
    _in_readme(f"bei λ = 0,8 sind es {v[(0.8, 25)]} von 1.000 Datensätzen bei N = 25 und {v[(0.8, 50)]} von 1.000 bei N = 50")
    _in_readme(f"in {min(v[(0.4, 25)], v[(0.8, 25)])} bis {max(v[(0.4, 25)], v[(0.8, 25)])} von 1.000 Datensätzen")
    assert v[(0.8, 100)] == 0 and v[(0.4, 100)] <= 2 and all(0.43 <= T.e5_nichtlinear_zelle(nn)["richtig_korr"] / 2000 <= 0.46 for nn in C.E5_NS)
    n = T.e5_nichtlinear_zelle(300)
    punkt = lambda k: f"{k:,}".replace(",", ".")   # noqa: E731
    _in_readme(f"MI {pz(n['richtig_mi'], n['R'])} ({punkt(n['richtig_mi'])} von {punkt(n['R'])}), Betrag der Korrelation {pz(n['richtig_korr'], n['R'])} ({punkt(n['richtig_korr'])} von {punkt(n['R'])}) richtig")
    assert n["richtig_mi"] == n["R"] == 2000 and n["richtig_korr"] == 884
    assert n["R"] == 2000 and abs(n["richtig_korr"] / n["R"] - 0.457) < 1.5 * T.se(n["richtig_korr"], n["R"])      # Plan: 45,7 %, innerhalb von 1,5 Standardfehlern


def test_wald_bonferroni_7_gegen_plan():
    z = T.e3_zelle("wald", 200)
    assert abs(z["wald_genau"]["Bonferroni über 7 Kanten"] / z["R"] - 0.94) < 2.5 * T.se(z["wald_genau"]["Bonferroni über 7 Kanten"], z["R"])


# ---------------------------------------------------------------------------------------------------------------------- Aufbau von README und App

def test_readme_zaehlt_die_zufalls_und_konstanten_richtig():
    assert 8 ** 6 == 262144 and "8^6 = 262.144" in README
    assert C.D == 8 and C.NS == (25, 50, 100, 200, 400, 800, 1600, 3200) and max(C.LAMS) == 0.99
    assert "Messreihe 200412" in README
    from importlib import import_module

    sys.path.insert(0, str(ROOT / "tools"))
    assert import_module("chl_make_tables").REIHE == 200412 == TAB["meta"]["reihe"]
    assert "github.com/sebastianhanisch-net/chow-liu-demo" in README and "https://sebastianhanisch-chow-liu-demo.streamlit.app/" in README
    assert "erste Demo des Portfolios" not in README          # Neuheitsaussage entfernt („Im Portfolio kein Treffer“ ist keine Neuheitsaussage)


def test_app_nennt_die_versuchszahlen_der_tabellen():
    assert f"je {C.R_E3} neue Datensätze" in APP or f"(je {C.R_E3}" in APP
    assert f"je {C.R_E2_GEMISCHT} neue Datensätze" in APP and "C.R_E2_STRANG" in APP
    assert f"{C.R_E5_BINAER} bzw. {C.R_E5_NICHTLINEAR}" in APP and C.R_E3 == 2000 and C.R_E5_BINAER == 1000 and C.R_E5_NICHTLINEAR == 2000
    assert all(r["R"] == C.R_E1 for r in TAB["e1"]) and all(r["R"] == C.R_E3 for r in TAB["e3"])
    assert all(r["R"] == C.R_E5_BINAER for r in TAB["e5_binaer"]) and all(r["R"] == C.R_E5_NICHTLINEAR for r in TAB["e5_nichtlinear"])


def test_readme_testzahl_stimmt_mit_der_suite_ueberein():
    res = subprocess.run([sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")], capture_output=True, text=True, encoding="utf-8",
                         cwd=ROOT, timeout=170, stdin=subprocess.DEVNULL)
    m = re.search(r"(\d+) tests? collected", res.stdout)
    assert m, res.stdout[-500:] + res.stderr[-500:]
    assert f"Die Suite hat **{m.group(1)} Tests**" in README, m.group(1)


def test_readme_hat_keine_platzhalter_und_kein_rand_als_eigenes_wort():
    assert "TODO" not in README and "TESTZAHL" not in README
    ohne_erklaerung = README.replace("Das Wort „Rand“ ist durch", "")
    assert not re.search(r"\bRand\b|\bRänder\b|\bträgt\b|\btragen\b|Schwanz|Gestalt|geplant", ohne_erklaerung)


def test_presethilfen_nennen_nur_gemessene_zusammenhaenge():
    h = C.PRESET_HELP
    assert "Sehr starke Kanten" in h["Fast deterministische Kanten"] and "schwerer" in h["Fast deterministische Kanten"]
    assert "xor" in h["XOR"] and "vier Bäume" in h["Ring"]
    assert 8 == sum(1 for _ in C.PRESETS)

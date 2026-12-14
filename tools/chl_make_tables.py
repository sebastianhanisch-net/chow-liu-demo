"""Erzeugt die eingefrorenen Messtabellen `chl_eingefroren.json` neu; mit `--check` rechnet es die kleinen Zellen neu und vergleicht.

Aufruf (aus dem Demo-Ordner; Python des Test-venv, jeder Aufruf mit `< /dev/null`, `OMP_NUM_THREADS=1`):
  python tools/chl_make_tables.py            # alles rechnen (einige Minuten), schreibt chl_eingefroren.json und gibt GESAMT aus
  python tools/chl_make_tables.py --check    # nur die kleinen Zellen (N <= CHECK_N) neu rechnen und mit der Datei vergleichen (Sekunden)

ENTSCHEIDUNGSREGELN UND ERWARTUNGEN VOR DEM LAUF (Messreihe REIHE = 200412; je Tabelle und Zelle ein eigener Zufalls-Seed `seeds_der_zelle(REIHE, Tabelle, ...)`; getrennte Ströme für
Wahrheit, Stärken, Daten und Gleichstände; nichts wird abgestimmt, es gibt keine freien Parameter des Verfahrens):
* Zähleinheit: Versuche (ein Versuch = ein neuer Datensatz mit eigener Wahrheit). Anteil richtig = Versuche mit genau der wahren Kantenmenge ÷ Versuche. Standardfehler sqrt(p(1-p)/R).
* Erwartungen aus dem Plan (Vormessung V3, eigene Nachbauten), im Bau neu gemessen; jede Abweichung steht in der README unter „Befunde und Korrekturen“:
  H1 zufälliger Baum, binär: bei λ = 0,6 und 0,8, N = 100 liegt der Anteil richtig bei 0,95 bis 0,97, bei N = 200 über 0,99; bei λ = 0,4, N = 200 etwa 0,98; bei λ = 0,2, N = 400 etwa 0,83.
  H2 Starke Kanten: bei N = 100 ist der Anteil bei λ = 0,9 kleiner als bei λ = 0,8, bei 0,95 kleiner als bei 0,9, bei 0,99 kleiner als bei 0,95 (Gegenlesen: 0,85 / 0,50 / 0,01).
  H3 Strang (alle Kanten 0,8, eine λ_w): bei λ_w <= 0,3 fehlt in mehr als 95 % der Fehlfälle die schwache Kante; bei λ_w = 0,8 (keine schwächere Kante) in weniger als 25 %.
  H4 Gemischte Stärken in [0,3; 0,9]: die AUC des Abstands M ist bei N = 200 und 400 größer als die von λ_min; bei N = 50 liegen beide innerhalb von 0,03.
  H5 Rauschen, 8 unabhängige Bits, N = 200: Mittel überlebender Kanten (p = 0,05, ohne Korrektur) zwischen 1,2 und 1,7; mit Bonferroni über 28 Paare hat 3 bis 8 % der Läufe mindestens eine Kante.
  H6 Hub-Falle (6 binär, 2 mit 4 Zuständen, unabhängig, N = 200): mittlerer Grad der 4-Zustands-Variablen zwischen 3,0 und 3,4 (bei gleicher Zustandszahl wären es 1,75); mit Miller–Madow zwischen 1,9 und 2,3.
  H7 Nichtlineare Welt, N = 300: Anteil richtig nach MI über 0,99; nach |Korrelation| zwischen 0,3 und 0,6.
  H8 Binär, λ = 0,8, N = 100: der Anteil verschiedener Bäume (MI gegen |Korrelation|) liegt unter 0,01.
* Prüfungen (zählen als Prüfungen, jede Verletzung ist ein Fehler): 0 <= Zählungen <= Versuche; Ein-Kanten-Fehler <= Fehlfälle; Prim-Stapel = Kruskal auf denselben Gewichten (je Welt 10 Versuche);
  stapelweise MI = Einzelrechnung aus den Zählungen (je Welt 3 Versuche); exakte Verzerrung der MI bei Unabhängigkeit gegen die plumpe Aufzählung (N = 10)."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chl_constants as C  # noqa: E402
import chl_core as K  # noqa: E402
import chl_exakt as X  # noqa: E402
import chl_messung as M  # noqa: E402
import chl_world as W  # noqa: E402
from chl_block import BlockSplitMix64  # noqa: E402

DATEI = Path(__file__).resolve().parent.parent / "chl_eingefroren.json"
REIHE = 200412
CHECK_N = 100
TOL_ZAEHLUNG = 2          # --check: ganze Zahlen dürfen um bis zu 2 abweichen (Plattform: np.log in der letzten Binärstelle, nur bei Beinahe-Gleichständen)
TAB = {"e1": 1, "e2s": 2, "e2g": 3, "e3": 4, "e5b": 5, "e5n": 6}


class Zaehler:
    def __init__(self):
        self.n = 0
        self.fehler = 0
        self.meldungen = []

    def pruefe(self, ok, text):
        self.n += 1
        if not ok:
            self.fehler += 1
            if len(self.meldungen) < 30:
                self.meldungen.append(text)


def schluessel_lam(lam: float) -> int:
    return int(round(lam * 100))


def zellen_e1(z, check):
    out = []
    for fi, form in enumerate(C.FORMEN):
        for lam in C.LAMS:
            for n in C.NS:
                if check and n > CHECK_N:
                    continue
                s = M.seeds_der_zelle(REIHE, TAB["e1"], fi, schluessel_lam(lam), n)
                r = M.zelle_gleich(form, lam, n, C.R_E1, s)
                z.pruefe(0 <= r["ein_kante"] <= r["fehl"] <= r["R"] and r["richtig"] + r["fehl"] == r["R"], f"E1 {form} {lam} {n}")
                out.append({"form": form, "lam": lam, "N": n, **r})
    return out


def zellen_e2s(z, check):
    out = []
    for lam_w in C.E2_LAM_W:
        for n in C.E2_NS:
            if check and n > CHECK_N:
                continue
            s = M.seeds_der_zelle(REIHE, TAB["e2s"], schluessel_lam(lam_w), n)
            r = M.zelle_strang(lam_w, C.E2_REST, n, C.R_E2_STRANG, s)
            z.pruefe(r["richtig"] + r["fehl"] == r["R"] and 0 <= r["fehlt_schwache"] <= r["fehl"] and 0 <= r["ein_kante"] <= r["fehl"], f"E2s {lam_w} {n}")
            out.append({"lam_w": lam_w, "N": n, **r})
    return out


def zellen_e2g(z, check):
    out = []
    for n in C.E2_GEMISCHT_NS:
        if check and n > CHECK_N:
            continue
        s = M.seeds_der_zelle(REIHE, TAB["e2g"], n)
        r = M.zelle_gemischt(n, C.R_E2_GEMISCHT, s, *C.E2_GEMISCHT_BEREICH)
        z.pruefe(r["richtig"] + r["fehl"] == r["R"] and 0 <= r["fehlt_schwaechste"] <= r["fehl"] and 0 <= r["fehlt_engste"] <= r["fehl"], f"E2g {n}")
        out.append({"N": n, **r})
    return out


def zellen_e3(z, check):
    out = []
    for wi, welt in enumerate(C.E3_WELT_SCHLUESSEL):
        for n in C.E3_NS:
            if check and n > CHECK_N:
                continue
            s = M.seeds_der_zelle(REIHE, TAB["e3"], wi, n)
            r = M.zelle_rauschen(welt, n, C.R_E3, s)
            for f in (*M.E3_FILTER, "Miller–Madow"):
                z.pruefe(0 <= r[f]["mind1"] <= r["R"] and r[f]["mind1"] <= r[f]["summe"] <= 7 * r["R"], f"E3 {welt} {n} {f}")
            out.append(r)
    return out


def zellen_e5(z, check):
    b, nl = [], []
    for lam in C.E5_BINAER_LAMS:
        for n in C.E5_NS:
            if check and n > CHECK_N:
                continue
            s = M.seeds_der_zelle(REIHE, TAB["e5b"], schluessel_lam(lam), n)
            r = M.zelle_gewicht("binär", lam, n, C.R_E5_BINAER, s)
            z.pruefe(0 <= r["verschieden"] <= r["R"] and 0 <= r["richtig_mi"] <= r["R"] and 0 <= r["richtig_korr"] <= r["R"], f"E5b {lam} {n}")
            b.append({"lam": lam, "N": n, **r})
    for n in C.E5_NS:
        if check and n > CHECK_N:
            continue
        s = M.seeds_der_zelle(REIHE, TAB["e5n"], n)
        r = M.zelle_gewicht("nichtlinear", 0.0, n, C.R_E5_NICHTLINEAR, s)
        z.pruefe(0 <= r["verschieden"] <= r["R"] and 0 <= r["richtig_mi"] <= r["R"] and 0 <= r["richtig_korr"] <= r["R"], f"E5n {n}")
        nl.append({"N": n, **r})
    return b, nl


def exakte_werte(z):
    """Exakte Erwartungen (Aufzählung aller Zähltafeln) der Verzerrung der MI bei Unabhängigkeit."""
    bias = {str(n): X.verzerrung_verhaeltnis_2x2(n) for n in (10, 25, 50, 100)}
    z.pruefe(abs(X.erwartete_mi_2x2(10) - X.erwartete_mi_2x2_aufzaehlung(10)) < 1e-12, "exakte Verzerrung 2x2, N = 10: zwei Wege")
    z.pruefe(all(v > 1 for v in bias.values()) and bias["10"] > bias["25"] > bias["50"] > bias["100"], "Verzerrungsverhältnis > 1 und fallend")
    v24 = X.erwartete_mi_2x4(12) / X.erwartete_mi_2x2(12)
    return {"bias_2x2": bias, "verhaeltnis_2x4_zu_2x2_N12": v24}


def vorpruefungen(z):
    """Prim-Stapel gegen Kruskal und stapelweise MI gegen die Einzelrechnung, je Welt an wenigen Versuchen."""
    for welt in ("zufällig", "Pfad", "Stern"):
        s = M.seeds_der_zelle(REIHE, 99, len(welt))
        baeume = W.baumfolge(welt, 8, 10, s["wahrheit"])
        o, v = W.baum_arrays(baeume, 8)
        L = W.staerken_gleich(10, 8, 0.5)
        Xd = W.ziehe_baumdaten(o, v, L, 2, 150, BlockSplitMix64(s["daten"]))
        MI = K.paar_mi(Xd, (2,) * 8)
        rau = K.gleichstand_rauschen(10, 8, BlockSplitMix64(s["gleichstand"]))
        A = K.chow_liu_stapel(MI, rau)
        for r in range(10):
            z.pruefe(K.kanten_aus_adjazenz(A[r]) == K.kruskal_max(K.gewichte_dict(MI[r] + rau[r]), 8), f"Prim = Kruskal ({welt}, Versuch {r})")
        for r in range(3):
            cols = [tuple(Xd[r, :, i].tolist()) for i in range(8)]
            ref = K.mi_matrix_spalten(cols)
            z.pruefe(all(abs(MI[r, i, j] - w) < 1e-12 for (i, j), w in ref.items()), f"MI stapelweise = Einzelrechnung ({welt}, Versuch {r})")


def rechne(check):
    z = Zaehler()
    t0 = time.time()
    tab = {"meta": {}}
    vorpruefungen(z)
    for name, fn in (("e1", zellen_e1), ("e2_strang", zellen_e2s), ("e2_gemischt", zellen_e2g), ("e3", zellen_e3)):
        print(f"{name} ...", flush=True)
        tab[name] = fn(z, check)
        print(f"  {time.time() - t0:.0f} s", flush=True)
    print("e5 ...", flush=True)
    tab["e5_binaer"], tab["e5_nichtlinear"] = zellen_e5(z, check)
    print(f"  {time.time() - t0:.0f} s; exakte Werte ...", flush=True)
    tab["exakt"] = exakte_werte(z)
    tab["meta"] = {"reihe": REIHE, "pruefungen": z.n, "fehler": z.fehler, "check_n": CHECK_N, "tol_zaehlung": TOL_ZAEHLUNG}
    print(f"  {time.time() - t0:.0f} s", flush=True)
    return tab, z


def gleich(a, b, pfad=""):
    """Vergleicht rekursiv; ganze Zahlen mit Toleranz TOL_ZAEHLUNG, Gleitkommazahlen mit relativer Toleranz 1e-6. Gibt die Liste der Abweichungen zurück."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out.append(f"{pfad}/{k}: nur in einer Seite")
            else:
                out += gleich(a[k], b[k], f"{pfad}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{pfad}: Länge {len(a)} gegen {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += gleich(x, y, f"{pfad}[{i}]")
        return out
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, float) and math.isnan(a) and isinstance(b, float) and math.isnan(b):
            return []
        return [] if math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) else [f"{pfad}: {a} gegen {b}"]
    if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool):
        return [] if abs(a - b) <= TOL_ZAEHLUNG else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a} gegen {b}"]


def zellenschluessel(name, x):
    if name == "e1":
        return (x["form"], x["lam"], x["N"])
    if name in ("e2_strang",):
        return (x["lam_w"], x["N"])
    if name == "e3":
        return (x["welt"], x["N"])
    if name == "e5_binaer":
        return (x["lam"], x["N"])
    return (x["N"],)


def teilmenge(alt, neu):
    """Aus der vollen Datei nur die Zellen, die der Check-Lauf neu gerechnet hat."""
    out = {}
    for name in ("e1", "e2_strang", "e2_gemischt", "e3", "e5_binaer", "e5_nichtlinear"):
        keys = {zellenschluessel(name, x) for x in neu[name]}
        out[name] = [x for x in alt[name] if zellenschluessel(name, x) in keys]
    out["exakt"] = alt["exakt"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="kleine Zellen neu rechnen und mit der Datei vergleichen")
    args = ap.parse_args()
    tab, z = rechne(args.check)
    if args.check:
        alt = json.loads(DATEI.read_text(encoding="utf-8"))
        neu = {k: v for k, v in tab.items() if k != "meta"}
        diffs = gleich(teilmenge(alt, neu), neu)
        print(f"GESAMT: {z.n} Prüfungen, {z.fehler} Fehler (davon {len(diffs)} abweichende Zeilen gegen die Datei)")
        for d in diffs[:20] + z.meldungen[:20]:
            print("  ", d)
        sys.exit(1 if z.fehler or diffs else 0)
    DATEI.write_text(json.dumps(tab, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"GESAMT: {z.n} Prüfungen, {z.fehler} Fehler")
    for m in z.meldungen:
        print("  ", m)
    sys.exit(1 if z.fehler else 0)


if __name__ == "__main__":
    main()

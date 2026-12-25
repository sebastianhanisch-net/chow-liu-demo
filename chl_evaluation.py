"""Auswertung: Einstellungen, Live-Ziehungen je Experiment (ein Datensatz, exakte Verteilungen) und die Verdikte als reine Funktionen.

Jedes Verdikt ist `verdict_*(...) -> (Art, Text)` und bekommt Zeilen der eingefrorenen Tabellen (oder exakte Werte), nie einen Zufalls-Seed; `tests/test_verdicts.py` prüft Schwellen und
jede Zahl im Text an handgesetzten Zeilen. Zahlen im Text kommen aus den Zeilen oder aus Formeln, nie aus dem Gedächtnis. Alle Welten sind erfunden."""

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

import chl_constants as C
import chl_core as K
import chl_messung as M
import chl_tabellen as T
import chl_world as W
from chl_block import BlockSplitMix64, mix_seed
from chl_pruefer import kante, zufallsbaum
from chl_rng import SplitMix64

D = C.D
LN2 = math.log(2.0)


def de(x: float, n: int = 1) -> str:
    """Zahl mit deutschem Dezimalkomma."""
    return f"{x:.{n}f}".replace(".", ",")


def prozent(x: float, n: int = 1) -> str:
    return de(100.0 * x, n) + " %"


def xname(i: int) -> str:
    return f"X{i + 1}"


def kantentext(kanten) -> str:
    return ", ".join(f"{xname(a)}–{xname(b)}" for a, b in sorted(kanten)) if kanten else "keine"


@dataclass(frozen=True)
class Settings:
    form: str = C.DEFAULTS["form"]
    lam: float = C.DEFAULTS["lam"]
    n: int = C.DEFAULTS["n"]
    seed: int = C.DEFAULTS["seed"]
    e2: str = C.DEFAULTS["e2"]
    e2n: int = C.DEFAULTS["e2n"]
    e3: str = C.DEFAULTS["e3"]
    e3n: int = C.DEFAULTS["e3n"]
    e3k: str = C.DEFAULTS["e3k"]
    e4: str = C.DEFAULTS["e4"]
    e4n: int = C.DEFAULTS["e4n"]
    e5: str = C.DEFAULTS["e5"]
    e5n: int = C.DEFAULTS["e5n"]


# ============================================================================================ „So funktioniert“: Handbeispiel d = 3, N = 8
HAND_SPALTEN = ((0, 0, 0, 0, 1, 1, 1, 1), (0, 0, 0, 1, 1, 1, 1, 0), (0, 0, 0, 0, 0, 1, 1, 1))


def handbeispiel() -> dict:
    """Drei erfundene Spalten mit 8 Zeilen: MI der drei Paare, Kruskal-Protokoll, alle drei möglichen Bäume mit ihrer maximalen Log-Likelihood (Gegenprobe ohne MI)."""
    from chl_pruefer import alle_baeume

    spalten = [tuple(c) for c in HAND_SPALTEN]
    mi = K.mi_matrix_spalten(spalten)
    protokoll = K.kruskal_protokoll(mi, 3)
    baeume = sorted(alle_baeume(3), key=lambda t: sorted(t))
    ll = {t: K.baum_loglik(spalten, t) for t in baeume}
    return {"spalten": spalten, "mi": mi, "protokoll": protokoll, "baum": K.kruskal_max(mi, 3), "loglik": ll, "bester_ll": max(ll, key=ll.get)}


# ============================================================================================ Experiment 1: Wie viele Zeilen?
def live_e1(s: Settings) -> dict:
    """Ein Datensatz: wahrer Baum der gewählten Form, Daten, MI aller 28 Paare, Kruskal-Protokoll, gelernter Baum."""
    ls = M.seeds_der_zelle(s.seed, 1)
    baeume = W.baumfolge(s.form, D, 1, ls["wahrheit"])
    ordnung, vater = W.baum_arrays(baeume, D)
    L = W.staerken_gleich(1, D, s.lam)
    X = W.ziehe_baumdaten(ordnung, vater, L, 2, s.n, BlockSplitMix64(ls["daten"]))
    MI = K.paar_mi(X, (2,) * D)[0]
    rau = K.gleichstand_rauschen(1, D, BlockSplitMix64(ls["gleichstand"]))[0]
    w = K.gewichte_dict(MI + rau)
    protokoll = [(e, float(MI[e]), ok) for e, _g, ok in K.kruskal_protokoll(w, D)]
    gelernt = K.kruskal_max(w, D)
    return {"wahr": baeume[0], "gelernt": gelernt, "MI": MI, "protokoll": protokoll, "richtig": gelernt == baeume[0],
            "falsch": sorted(gelernt - baeume[0]), "fehlt": sorted(baeume[0] - gelernt)}


def weitere_e1(s: Settings, anzahl: int = 100) -> dict:
    """`anzahl` weitere Datensätze derselben Welt (eigener Strom aus dem Zufalls-Seed der Seite): Zählung wie in der eingefrorenen Tabelle."""
    r = M.zelle_gleich(s.form, s.lam, s.n, anzahl, M.seeds_der_zelle(s.seed, 2))
    return {"R": r["R"], "richtig": r["richtig"], "fehl": r["fehl"]}


def mi_der_kante(lam: float) -> float:
    return W.mi_binaer(lam)


def abstand_tabelle() -> list:
    """Je Stärke λ des Rasters: MI einer Kante, Abstand M = MI(λ) - MI(λ²) (Rechnung aus der exakten Verteilung) und der Anteil richtig bei N = 100 (zufälliger Baum, eingefroren)."""
    out = []
    for lam in C.LAMS:
        z = T.e1_zelle("zufällig", lam, 100)
        out.append({"lam": lam, "mi": W.mi_binaer(lam), "m": W.abstand_m(lam), "anteil_100": z["richtig"] / z["R"]})
    return out


def verdict_e1(form: str, lam: float, n: int, kurve: list) -> tuple:
    """Verdikt zu Experiment 1 aus der eingefrorenen Kurve (Zellen derselben Form und Stärke, nach N sortiert)."""
    z = next(c for c in kurve if c["N"] == n)
    R, k = z["R"], z["richtig"]
    p = k / R
    se = math.sqrt(p * (1 - p) / R)
    kopf = (f"Form {form}, λ = {de(lam, 2 if lam in (0.95, 0.99) else 1)}, N = {n}: der Chow–Liu-Baum hat in **{prozent(p)}** von {R} Versuchen genau die wahre Kantenmenge "
            f"(Standardfehler {prozent(se)}; Zählweise: beschriftete Bäume über 8 Variablen).")
    erst = next((c for c in kurve if c["richtig"] / c["R"] >= 0.9), None)
    if erst is None:
        ab = f" Im Raster bis N = {kurve[-1]['N']} werden 90 % nicht erreicht."
    else:
        vor = [c for c in kurve if c["N"] < erst["N"]]
        ab = f" 90 % werden im Raster erstmals bei N = {erst['N']} erreicht"
        ab += f" (bei N = {vor[-1]['N']} waren es {prozent(vor[-1]['richtig'] / vor[-1]['R'])})." if vor else "."
    if k == 0:
        mi, bias = W.mi_binaer(lam), 1.0 / (2 * n)
        return "info", (kopf + f" In keinem Versuch richtig: die MI einer Kante ({de(mi, 4)} nat) ist {de(mi / bias, 1)}-mal so groß wie die Verzerrung 1/(2N) = {de(bias, 4)} nat, "
                        "die schon unabhängige Variablen zeigen (Deutung, nicht gemessen)." + ab)
    kind = "success" if p >= 0.9 else ("info" if p >= 0.5 else "warning")
    text = kopf + ab
    if lam >= 0.9:
        text += (f" Sehr starke Kanten machen es hier schwerer: der Abstand M zwischen einer Baumkante und der Nicht-Kante, die sie ersetzen könnte, ist {de(W.abstand_m(lam), 4)} nat "
                 f"(bei λ = 0,8: {de(W.abstand_m(0.8), 4)}; Rechnung aus der exakten Verteilung).")
    return kind, text


# ============================================================================================ Experiment 2: Welche Kante entscheidet?
def e2_ist_zufall(welt: str) -> bool:
    return welt == C.E2_ZUFALL


def live_e2(s: Settings) -> dict:
    """Ein Datensatz zu Experiment 2: zufälliger Baum mit Strang oder zufälligen Stärken; wahre Stärken je Kante, gelernter Baum, Abstand M."""
    ls = M.seeds_der_zelle(s.seed, 3)
    baeume = W.baumfolge("zufällig", D, 1, ls["wahrheit"])
    ordnung, vater = W.baum_arrays(baeume, D)
    if e2_ist_zufall(s.e2):
        L = W.staerken_gemischt(1, D, *C.E2_GEMISCHT_BEREICH, ls["staerken"])
    else:
        L, _ = W.staerken_strang(1, D, C.E2_REST, C.E2_LAM_DER_WELT[s.e2], ls["staerken"])
    X = W.ziehe_baumdaten(ordnung, vater, L, 2, s.e2n, BlockSplitMix64(ls["daten"]))
    MI = K.paar_mi(X, (2,) * D)[0]
    rau = K.gleichstand_rauschen(1, D, BlockSplitMix64(ls["gleichstand"]))[0]
    gelernt = K.kruskal_max(K.gewichte_dict(MI + rau), D)
    lam = {kante(int(ordnung[0, p]), int(vater[0, p])): float(L[0, p]) for p in range(1, D)}
    m, eng = W.abstand_m_baum(baeume[0], lam)
    schwach = min(lam, key=lam.get)
    return {"wahr": baeume[0], "gelernt": gelernt, "lam": lam, "m": m, "engste": eng, "schwaechste": schwach, "richtig": gelernt == baeume[0],
            "falsch": sorted(gelernt - baeume[0]), "fehlt": sorted(baeume[0] - gelernt)}


def verdict_e2_strang(lam_w: float, n: int, z: dict) -> tuple:
    R, k, fehl, fs = z["R"], z["richtig"], z["fehl"], z["fehlt_schwache"]
    p = k / R
    kopf = f"Alle Kanten 0,8, eine zufällige Kante {de(lam_w, 1)}, N = {n}: richtig in **{prozent(p)}** von {R} Versuchen (zufälliger Baum, beschriftet)."
    if fehl == 0:
        return "success", kopf + " Es gab keinen Fehlfall."
    if lam_w >= C.E2_REST:
        return "info", (kopf + f" Fehlfälle: {fehl}; in {fs} davon fehlte die zufällig gewählte Kante. Ohne schwächere Kante ist keine Kante besonders gefährdet "
                        f"(bei sieben gleich gefährdeten wären es {prozent(1 / 7)} der Fehlfälle).")
    return "warning" if fs >= 0.9 * fehl else "info", (kopf + f" In **{fs} von {fehl}** Fehlfällen fehlte die schwache Kante (bei zufälliger Wahl unter den 7 Kanten wären es {prozent(1 / 7)}).")


def auc_unterschied_text(a: float, b: float, se_diff: float) -> str:
    d = b - a
    if d >= 2 * se_diff:
        return f"Der Abstand M sagt den Erfolg besser voraus (Unterschied {de(d, 3)}, Bootstrap-Standardfehler {de(se_diff, 3)})."
    return f"Kein sicherer Unterschied (Unterschied {de(d, 3)}, Bootstrap-Standardfehler {de(se_diff, 3)}: weniger als zwei Standardfehler)."


def verdict_e2_gemischt(n: int, z: dict) -> tuple:
    R, k, fehl = z["R"], z["richtig"], z["fehl"]
    kopf = f"Stärken je Kante zufällig in [0,3; 0,9], N = {n}: richtig in **{prozent(k / R)}** von {R} Versuchen."
    if fehl == 0:
        return "success", kopf + " Es gab keinen Fehlfall."
    return "info", (kopf + f" In den {fehl} Fehlfällen fehlt die schwächste Kante in {prozent(z['fehlt_schwaechste'] / fehl, 0)} (bei zufälliger Wahl wären es 1/7 = {prozent(1 / 7, 0)}) "
                    f"und die engste Kante (kleinster Abstand M) in {prozent(z['fehlt_engste'] / fehl, 0)}. "
                    f"Zwei oder mehr falsche Kanten haben {prozent((fehl - z['ein_kante']) / fehl, 0)} der Fehlfälle, genau eine {prozent(z['ein_kante'] / fehl, 0)}. "
                    f"AUC (Wahrscheinlichkeit, dass ein zufälliger Erfolg den größeren Wert hat als ein zufälliger Fehlschlag; 0,5 = Raten): schwächste Stärke {de(z['auc_lam_min'], 3)} "
                    f"± {de(z['se_a'], 3)}, Abstand M {de(z['auc_abstand'], 3)} ± {de(z['se_b'], 3)}; beides nur mäßig. "
                    + auc_unterschied_text(z["auc_lam_min"], z["auc_abstand"], z["se_diff"]))


# ============================================================================================ Experiment 3: Kanten nach Rauschen
def e3_filtername(korr: str) -> str:
    return {"keine": "kein Filter (alle 7 Kanten)", "Miller–Madow": "MI nach Miller–Madow-Abzug größer 0", "p = 0,05": "G-Test, p = 0,05 je Kante",
            "Bonferroni über 7 Kanten": "G-Test, Bonferroni über 7 Kanten", "Bonferroni über 28 Paare": "G-Test, Bonferroni über 28 Paare"}[korr]


def e3_kennzahl(z: dict, korr: str) -> dict:
    """Mittel überlebender Kanten und Anteil der Versuche mit mindestens einer, aus einer Zelle der Tabelle."""
    R = z["R"]
    if korr == "keine":
        return {"mittel": 7.0, "mind1": 1.0}
    f = z[korr]
    return {"mittel": f["summe"] / R, "mind1": f["mind1"] / R}


def e3_grad(z: dict, kk: str, mm: bool = False) -> float:
    g = z["grad"][kk]
    return (g["summe_mm"] if mm else g["summe"]) / g["variablen"] / z["R"]


def e3_verzerrung(z: dict) -> dict:
    """Mittlere MI über alle Paare eines Typs ÷ (r-1)(c-1)/(2N), aus der Tabelle (nur für unabhängige Welten gedacht)."""
    N, R = z["N"], z["R"]
    return {t: (v["summe_mi"] / v["paare"] / R) / (v["nenner"] / v["paare"] / (2 * N)) for t, v in z["verzerrung"].items()}


def verdict_e3(welt: str, n: int, korr: str, z: dict) -> tuple:
    spec = M.E3_WELTEN[welt]
    R = z["R"]
    kopf = f"{spec['text']}, N = {n}, {R} Versuche."
    kz = e3_kennzahl(z, korr)
    if spec["art"] == "unabhängig":
        if korr == "keine":
            satz = " Der Chow–Liu-Baum hat immer 7 Kanten, auch hier; keine davon ist wahr."
        else:
            satz = (f" Von den 7 Kanten des Baums bestehen den Filter „{e3_filtername(korr)}“ im Mittel **{de(kz['mittel'], 2)}**; in **{prozent(kz['mind1'])}** der Versuche mindestens eine. "
                    "Keine einzige ist wahr.")
        if korr == "p = 0,05":
            satz += (" Ohne Auswahleffekt wären es 7 · 0,05 = 0,35; die 7 Kanten sind aber die größten von 28 Paaren, und 28 · 0,05 = 1,4 Paare liegen im Mittel über der Schwelle. "
                     f"Rund {de(kz['mind1'] * 5, 1)} von 5 Versuchen behalten mindestens eine Scheinkante.")
        if korr == "Bonferroni über 28 Paare":
            satz += " Nominal wären es höchstens 5 % der Versuche."
        if korr == "Miller–Madow":
            satz += (" Der Miller–Madow-Abzug gleicht die Verzerrung der MI im Mittel in erster Näherung aus, er ist kein Test: die 7 größten von 28 Paar-MI liegen in etwa neun von zehn Fällen über dem Mittel der Verzerrung "
                     "(Deutung der Messung).")
        gruppen = sorted(z["grad"], key=int)
        if len(gruppen) > 1:
            g_hi, g_lo = gruppen[-1], gruppen[0]
            satz += (f" Mittlerer Grad im gelernten Baum: Variablen mit {g_hi} Zuständen {de(e3_grad(z, g_hi), 2)}, mit Miller–Madow-Abzug {de(e3_grad(z, g_hi, True), 2)}; "
                     f"Variablen mit {g_lo} Zuständen {de(e3_grad(z, g_lo), 2)} (bei gleicher Zustandszahl hätte jede Variable im Mittel {de(2 * 7 / 8, 2)}).")
        else:
            satz += f" Gegenfall: bei gleicher Zustandszahl hat jede Variable im Mittel den Grad {de(e3_grad(z, gruppen[0]), 2)} (Symmetrie: 2 · 7 / 8 = {de(2 * 7 / 8, 2)})."
        art = "warning" if (korr not in ("keine",) and kz["mind1"] >= 0.2) else "info"
        return art, kopf + satz
    # Welten mit Struktur
    satz = f" Gelernter Baum gleich der Wahrheit in **{prozent(z['richtig'] / R)}** der Versuche."
    if spec["art"] == "wald":
        satz = (f" Alle 6 wahren Kanten stehen im gelernten Baum in {prozent(z['alle_wahren_im_baum'] / R)} der Versuche; der Baum hat 7 Kanten, also mindestens eine falsche.")
        if korr in z["wald_genau"]:
            satz += f" Der Filter „{e3_filtername(korr)}“ liefert genau den wahren Wald (6 Kanten) in {prozent(z['wald_genau'][korr] / R)} der Versuche."
        else:
            satz += " Zum Abschneiden braucht es einen Test („p = 0,05“ oder Bonferroni); der Miller–Madow-Abzug schneidet fast nichts ab."
        return "info", kopf + satz
    if korr not in ("keine",):
        satz += f" Von den 7 wahren Kanten bestehen den Filter „{e3_filtername(korr)}“ im Mittel {de(kz['mittel'], 2)}."
    return ("success" if z["richtig"] / R >= 0.9 else "info"), kopf + satz


# ============================================================================================ Experiment 3: Live-Datensatz
def live_e3(s: Settings) -> dict:
    """Ein Datensatz der gewählten Welt von Experiment 3: MI, gelernter Baum (aus MI und aus Miller–Madow-Gewichten), überlebende Kanten, Grade."""
    ls = M.seeds_der_zelle(s.seed, 4)
    spec = M.E3_WELTEN[s.e3]
    ks = spec["ks"]
    blk = BlockSplitMix64(ls["daten"])
    wahr = None
    if spec["art"] == "unabhängig":
        X = W.ziehe_unabhaengig(ks, 1, s.e3n, blk)
        wahr = frozenset()
    else:
        baeume = W.baumfolge("zufällig", D, 1, ls["wahrheit"])
        ordnung, vater = W.baum_arrays(baeume, D)
        L = W.staerken_gleich(1, D, spec["lam"])
        wahr = baeume[0]
        if spec["art"] == "wald":
            p = 1 + int(BlockSplitMix64(ls["staerken"]).abschnitt(0, 1)[0] % np.uint64(D - 1))
            L[0, p] = 0.0
            wahr = wahr - {kante(int(ordnung[0, p]), int(vater[0, p]))}
        X = W.ziehe_baumdaten(ordnung, vater, L, ks[0], s.e3n, blk)
    MI = K.paar_mi(X, ks)
    rau = K.gleichstand_rauschen(1, D, BlockSplitMix64(ls["gleichstand"]))
    A = K.chow_liu_stapel(MI, rau)
    Amm = K.chow_liu_stapel(MI - K.miller_madow_abzug(ks, s.e3n)[None], rau)
    gewaehlt = Amm if s.e3k == "Miller–Madow" else A
    ueb = K.ueberlebende_kanten(gewaehlt, MI, s.e3n, ks, s.e3k)[0]
    kanten = K.kanten_aus_adjazenz(gewaehlt[0])
    uebk = K.kanten_aus_adjazenz(ueb)
    grad = gewaehlt[0].sum(axis=1)
    return {"ks": ks, "MI": MI[0], "gelernt": kanten, "gelernt_plain": K.kanten_aus_adjazenz(A[0]), "gelernt_mm": K.kanten_aus_adjazenz(Amm[0]), "ueberlebt": uebk,
            "wahr": wahr, "grad": grad, "grad_plain": A[0].sum(axis=1), "grad_mm": Amm[0].sum(axis=1), "mittlere_mi": float(MI[0][np.triu_indices(D, 1)].mean())}


# ============================================================================================ Experiment 4: Wenn die Wahrheit kein Baum ist
def e4_welt_bauen(welt: str, seed: int) -> dict:
    """Exakte Verteilung der gewählten Welt: P (Zustände in C-Reihenfolge), Zustandszahlen, Namen, Zahl der Variablen; bei „Baum“ der wahre Baum."""
    if welt == C.E4_XOR:
        return {"P": W.verteilung_xor(), "ks": (2, 2, 2), "d": 3, "namen": ["X1", "X2", "X3"], "ring": None, "wahr": None}
    if welt == C.E4_BAUM:
        t = zufallsbaum(SplitMix64(mix_seed(seed, 5)), D)
        return {"P": W.verteilung_baum(t, 0.6, 2, D), "ks": (2,) * D, "d": D, "namen": [xname(i) for i in range(D)], "ring": None, "wahr": t}
    for n, J in C.E4_RINGE:
        if C.e4_text_ring(n, J) == welt:
            ring = frozenset(kante(i, (i + 1) % n) for i in range(n))
            return {"P": W.verteilung_ring(n, J), "ks": (2,) * n, "d": n, "namen": [xname(i) for i in range(n)], "ring": ring, "wahr": None, "J": J}
    raise KeyError(welt)


def e4_analyse(welt: str, seed: int) -> dict:
    """Exakt: MI aller Paare aus der Verteilung, bester Baum, wie viele Bäume gleich gut sind, Multi-Information, KL und Anteil erfasst des besten Baums (direkt aus dem Baummodell)."""
    w = e4_welt_bauen(welt, seed)
    P, ks, d = w["P"], w["ks"], w["d"]
    MI = W.paar_mi_exakt(P, ks)
    wd = {e: round(v, 10) for e, v in K.gewichte_dict(MI).items()}
    best = K.kruskal_max(wd, d)
    itot = W.multi_information(P, ks)
    kl = W.kl_baummodell(P, ks, best)
    anzahl = K.anzahl_max_baeume(wd, d)
    summe = sum(MI[a, b] for a, b in best)
    return {**w, "MI": MI, "best": best, "itot": itot, "kl": kl, "erfasst": (1.0 - kl / itot) if itot > 1e-12 else float("nan"), "anzahl_beste": anzahl,
            "summe_mi": float(summe), "max_mi": float(np.abs(MI).max())}


def e4_haeufigkeit(a: dict, n: int, seed: int, anzahl: int = C.E4_REPLIKEN) -> dict:
    """Aus der exakten Verteilung `anzahl` Datensätze mit n Zeilen ziehen, je Datensatz den Chow–Liu-Baum; Häufigkeit der gewählten Bäume und Anteil unter den gleich guten."""
    P, ks, d = a["P"], a["ks"], a["d"]
    ls = M.seeds_der_zelle(seed, 6, d, n)
    X = W.ziehe_aus_verteilung(P, ks, anzahl, n, BlockSplitMix64(ls["daten"]))
    MI = K.paar_mi(X, ks)
    rau = K.gleichstand_rauschen(anzahl, d, BlockSplitMix64(ls["gleichstand"]))
    A = K.chow_liu_stapel(MI, rau)
    zaehler = Counter(K.kanten_aus_adjazenz(A[r]) for r in range(anzahl))
    best_sum = a["summe_mi"]
    MIex = a["MI"]
    gleich_gut = sum(c for t, c in zaehler.items() if sum(MIex[x, y] for x, y in t) >= best_sum - 1e-9)
    return {"R": anzahl, "verschieden": len(zaehler), "haeufigste": zaehler.most_common(6), "gleich_gut": gleich_gut}


def verdict_e4(a: dict, welt: str) -> tuple:
    if welt == C.E4_XOR:
        return "warning", (f"XOR (X3 = X1 xor X2): alle paarweisen MI sind 0 (größte: {a['max_mi']:.1e} nat), jeder der {a['anzahl_beste']} möglichen Bäume hat KL = ln 2 = {de(LN2, 3)} nat. "
                           "Der Chow–Liu-Baum sieht nichts: die Abhängigkeit liegt nur im Dreierzusammenhang.")
    if welt == C.E4_BAUM:
        return "success", (f"Die Wahrheit ist ein Baum (acht Variablen, λ = 0,6): der Chow–Liu-Baum erfasst {de(a['erfasst'], 3)} der Multi-Information (KL = {de(a['kl'], 4)} nat), "
                           f"{a['anzahl_beste']} bester Baum.")
    art = "info"
    return art, (f"{welt}: der beste Baum erfasst **{prozent(a['erfasst'])}** der Multi-Information (KL = {de(a['kl'], 4)} nat von insgesamt {de(a['itot'], 4)} nat); "
                 f"{a['anzahl_beste']} Bäume sind gleich gut. Die Wahrheit ist hier kein Baum: der Chow–Liu-Baum ist nur der beste Baum.")


# ============================================================================================ Experiment 5: Welches Gewicht?
def live_e5(s: Settings) -> dict:
    """Ein Datensatz der gewählten Welt von Experiment 5: Bäume nach MI und nach |Korrelation|, beide Gewichtsfelder."""
    ls = M.seeds_der_zelle(s.seed, 7)
    rau_blk = BlockSplitMix64(ls["gleichstand"])
    if s.e5 == C.E5_NICHTLINEAR:
        X = W.ziehe_nichtlinear(1, s.e5n, BlockSplitMix64(ls["daten"]))
        ks, d = W.NICHTLINEAR_KS, 3
        zahlen = W.werte_nichtlinear(X)
        wahr = frozenset({(0, 1), (0, 2)})
        namen = ["X", "Y = X²", "Z"]
    else:
        lam = 0.4 if "0,4" in s.e5 else 0.8
        baeume = W.baumfolge("zufällig", D, 1, ls["wahrheit"])
        ordnung, vater = W.baum_arrays(baeume, D)
        X = W.ziehe_baumdaten(ordnung, vater, W.staerken_gleich(1, D, lam), 2, s.e5n, BlockSplitMix64(ls["daten"]))
        ks, d = (2,) * D, D
        zahlen = X.astype(np.float64)
        wahr = baeume[0]
        namen = [xname(i) for i in range(D)]
    MI = K.paar_mi(X, ks)
    R_ = K.pearson_betrag(zahlen)
    rau = K.gleichstand_rauschen(1, d, rau_blk)
    a_mi = K.kanten_aus_adjazenz(K.chow_liu_stapel(MI, rau)[0])
    a_r = K.kanten_aus_adjazenz(K.chow_liu_stapel(R_, rau)[0])
    return {"MI": MI[0], "R": R_[0], "mi_baum": a_mi, "korr_baum": a_r, "wahr": wahr, "namen": namen, "d": d}


def e5_zelle(welt: str, n: int) -> dict:
    if welt == C.E5_NICHTLINEAR:
        return T.e5_nichtlinear_zelle(n)
    return T.e5_binaer_zelle(0.4 if "0,4" in welt else 0.8, n)


def verdict_e5(welt: str, n: int, z: dict) -> tuple:
    R = z["R"]
    pm, pk = z["richtig_mi"] / R, z["richtig_korr"] / R
    if welt == C.E5_NICHTLINEAR:
        return "info", (f"In dieser konstruierten Welt (Y = X², die Korrelation von X und Y und von Y und Z ist exakt 0), N = {n}: MI findet den Baum in **{prozent(pm)}** von {R} Versuchen, "
                        f"|Korrelation| nur in **{prozent(pk)}** (ein Münzwurf zwischen den zwei Kandidaten für die zweite Kante ergäbe 50 %; die Korrelation liegt in allen gemessenen N darunter). Die Bäume unterscheiden sich in {prozent(z['verschieden'] / R)} der Versuche. "
                        "Die Welt ist für diesen Zweck gebaut; sie sagt nichts über echte Daten.")
    lam = 0.4 if "0,4" in welt else 0.8
    return ("success" if z["verschieden"] / R < 0.01 else "info"), (
        f"Binär, λ = {de(lam, 1)}, N = {n}: die Bäume nach MI und nach |Korrelation| sind in {R - z['verschieden']} von {R} Datensätzen gleich "
        f"(richtig: MI {de(pm, 3)}, |Korrelation| {de(pk, 3)}). Bei symmetrischen binären Kanälen liefert die Korrelation ab etwa N = 100 praktisch denselben Baum; bei kleinerem N unterscheiden sich die Bäume in einzelnen Datensätzen.")


# ============================================================================================ „Wo die Annahmen enden“
def grenzen_tabelle() -> str:
    """Markdown-Tabelle der Annahmen mit den gemessenen Zahlen (aus den eingefrorenen Tabellen und aus exakten Rechnungen)."""
    z100 = {lam: T.e1_zelle("zufällig", lam, 100) for lam in (0.8, 0.9, 0.95, 0.99)}
    p = {lam: prozent(z["richtig"] / z["R"], 1) for lam, z in z100.items()}
    zr = T.e3_zelle("unabh2", 200)
    zh = T.e3_zelle("unabhmix", 200)
    zn = T.e5_nichtlinear_zelle(300)
    a4 = e4_analyse(C.e4_text_ring(4, 0.5), C.DEFAULTS["seed"])
    z02 = T.e1_kurve("zufällig", 0.2)
    erst02 = next(c["N"] for c in z02 if c["richtig"] / c["R"] > 0.8)
    s03 = T.e2_strang_zelle(0.3, 200)
    return f"""
| Annahme | Was passiert, wenn sie verletzt ist (erfundene Welten, Voraussetzungen im Satz) | Wo es im Experiment steht |
|---|---|---|
| **Die Wahrheit ist ein Baum.** | Bei einem Ring aus 4 Bits (J = 0,5) erfasst der beste Baum {prozent(a4['erfasst'])} der Multi-Information, {a4['anzahl_beste']} Bäume sind gleich gut; bei XOR erfasst er nichts (KL = ln 2). | Experiment 4 |
| **Die Kanten sind nicht fast deterministisch.** | Bei 8 binären Variablen, zufälligem Baum, N = 100 ist der Anteil richtig {p[0.8]} (λ = 0,8), {p[0.9]} (0,9), {p[0.95]} (0,95), {p[0.99]} (0,99). | Experiment 1 |
| **Es gibt genug Zeilen.** | Bei λ = 0,2 findet das Verfahren den Baum erst ab N = {erst02} in über 80 % der Versuche (bei N = 100: {prozent(T.e1_zelle('zufällig', 0.2, 100)['richtig'] / C.R_E1)}). | Experiment 1 |
| **Keine Kante ist klar schwächer als die übrigen.** | Bei einem Strang mit λ = 0,3 (Rest 0,8) fehlt bei N = 200 in {s03['fehlt_schwache']} von {s03['fehl']} Fehlfällen die schwache Kante. | Experiment 2 |
| **Der Baum hat so viele Kanten, wie es wahre Zusammenhänge gibt.** | Das Verfahren liefert immer 7 Kanten; aus 8 unabhängigen Bits bestehen bei N = 200 im Mittel {de(zr['p = 0,05']['summe'] / zr['R'], 2)} Kanten den G-Test ohne Korrektur, in {prozent(zr['p = 0,05']['mind1'] / zr['R'], 0)} der Versuche mindestens eine. | Experiment 3 |
| **Alle Variablen haben gleich viele Zustände.** | Bei 6 binären und 2 Variablen mit 4 Zuständen (unabhängig, N = 200) haben die beiden letzten im Mittel Grad {de(e3_grad(zh, '4'), 2)} statt {de(1.75, 2)}. | Experiment 3 |
| **Zusammenhang ist auf Paaren sichtbar.** | Bei XOR ist jede Paar-MI 0. Zusammenhänge dritter Ordnung kann der Baum nicht zeigen. | Experiment 4 |
| **Die Kanten sind binär und symmetrisch.** | Die konstruierte Welt mit Y = X² (N = 300): MI findet den Baum in {prozent(zn['richtig_mi'] / zn['R'], 1)}, |Korrelation| in {prozent(zn['richtig_korr'] / zn['R'], 1)}. | Experiment 5 |
| **Der Baum sagt etwas über Ursachen.** | Nein: die Kanten sind ungerichtet und zeigen Abhängigkeit, keine Richtung und keine Ursache. | – |
| **Die Messungen gelten für echte Daten.** | Nein: erfundene Welten mit d = 8 (Experiment 4 mit bis zu 8 Bits), nur diskrete Variablen, nur die gemessenen Zellen. | – |
"""

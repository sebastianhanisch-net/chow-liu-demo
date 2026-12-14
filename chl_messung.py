"""Messzellen: viele Versuche (je Versuch ein neuer Datensatz) einer Welt, Chow–Liu-Baum je Versuch, Zählungen daraus.

Eine Zelle = (Welt, Zeilenzahl N, Versuchszahl R, Zufalls-Seed der Zelle). Der Seed einer Zelle teilt sich in getrennte Ströme: Wahrheit (Bäume), Stärken, Daten, Gleichstände.
Ein Versuch liest immer dieselben Folgenplätze; die Pakete, in die die Versuche zerlegt werden, ändern also nichts am Ergebnis.
Zähleinheit überall: Versuche (ein Versuch = ein neuer Datensatz). „Anteil richtig“ = Versuche, in denen die gelernte Kantenmenge genau die wahre ist, geteilt durch alle Versuche."""

import math

import numpy as np

from chl_block import BlockSplitMix64, mix_seed
from chl_core import (
    chow_liu_stapel,
    gleichstand_rauschen,
    miller_madow_abzug,
    paar_mi,
    pearson_betrag,
    ueberlebende_kanten,
)
from chl_pruefer import kante
from chl_world import (
    abstand_m_baum,
    adjazenz,
    baum_arrays,
    baumfolge,
    staerken_gemischt,
    staerken_gleich,
    staerken_strang,
    ziehe_baumdaten,
    ziehe_nichtlinear,
    ziehe_unabhaengig,
    werte_nichtlinear,
)

D = 8                                  # Zahl der Variablen in allen Zellen
MAX_ELEMENTE = 2_000_000               # so viele Zufallszahlen je Paket (Speicher)


def seeds_der_zelle(*schluessel) -> dict:
    """Getrennte Zufalls-Seeds für Wahrheit, Stärken, Daten und Gleichstände einer Zelle."""
    z = mix_seed(*schluessel)
    return {"wahrheit": mix_seed(z, 1), "staerken": mix_seed(z, 2), "daten": mix_seed(z, 3), "gleichstand": mix_seed(z, 4)}


def pakete(R: int, N: int, d: int):
    gross = max(1, min(R, MAX_ELEMENTE // max(1, N * d)))
    for a in range(0, R, gross):
        yield a, min(R, a + gross)


def lerne(R: int, N: int, d: int, ks, daten, seeds: dict, mm: bool = False, nach=None) -> dict:
    """Je Paket: Daten ziehen, MI aller Paare, Chow–Liu-Baum (mit Gleichstandsrauschen). `daten(a, b)` liefert (b-a, N, d)-Daten der Versuche a .. b-1.

    Rückgabe: `MI` (R, d, d), `A` (R, d, d) bool = gelernter Baum; mit mm=True auch `A_mm` = Baum aus den Miller–Madow-korrigierten Gewichten; `extra` = Liste der Werte von `nach(X, MI)`."""
    tie = BlockSplitMix64(seeds["gleichstand"])
    MI_all = np.empty((R, d, d))
    A_all = np.empty((R, d, d), dtype=bool)
    Amm_all = np.empty((R, d, d), dtype=bool) if mm else None
    extra = []
    abzug = miller_madow_abzug(ks, N)
    for a, b in pakete(R, N, d):
        X = daten(a, b)
        MI = paar_mi(X, ks)
        rau = gleichstand_rauschen(b - a, d, tie, start=a * d * d)
        MI_all[a:b] = MI
        A_all[a:b] = chow_liu_stapel(MI, rau)
        if mm:
            Amm_all[a:b] = chow_liu_stapel(MI - abzug[None, :, :], rau)
        if nach is not None:
            extra.append(nach(X, MI))
    out = {"MI": MI_all, "A": A_all}
    if mm:
        out["A_mm"] = Amm_all
    if nach is not None:
        out["extra"] = np.concatenate(extra, axis=0)
    return out


def fehlerzaehlung(A: np.ndarray, wahr: np.ndarray) -> dict:
    """Zählungen je Versuch: richtig (gelernte Menge = wahre Menge), falsche Kanten (gelernt, nicht wahr), fehlende wahre Kanten."""
    falsch = (A & ~wahr).sum(axis=(1, 2)) // 2
    fehlt = (wahr & ~A).sum(axis=(1, 2)) // 2
    return {"richtig": (falsch == 0) & (fehlt == 0), "falsch": falsch, "fehlt": fehlt}


# ------------------------------------------------------------------------------------------------ E1: gleich starke Kanten
def zelle_gleich(form: str, lam: float, N: int, R: int, seeds: dict, d: int = D, k: int = 2) -> dict:
    """Welt „Baum der Form `form`, alle Kanten gleich stark λ, k Zustände“: Anteil richtig und Ein-Kanten-Fehler (unter den Fehlfällen genau eine falsche Kante)."""
    baeume = baumfolge(form, d, R, seeds["wahrheit"])
    ordnung, vater = baum_arrays(baeume, d)
    L = staerken_gleich(R, d, lam)
    blk = BlockSplitMix64(seeds["daten"])
    res = lerne(R, N, d, (k,) * d, lambda a, b: ziehe_baumdaten(ordnung[a:b], vater[a:b], L[a:b], k, N, blk, a * N * d), seeds)
    z = fehlerzaehlung(res["A"], adjazenz(baeume, d))
    fehl = ~z["richtig"]
    return {"R": R, "richtig": int(z["richtig"].sum()), "fehl": int(fehl.sum()), "ein_kante": int((fehl & (z["falsch"] == 1)).sum())}


# ------------------------------------------------------------------------------------------------ E2: schwacher Strang, zufällige Stärken
def _abstaende(baeume, ordnung, vater, L, d):
    """Abstand M (aus der exakten Verteilung) und die engste Kante je Versuch; L (R, d) Stärken je Platz."""
    R = len(baeume)
    M = np.empty(R)
    eng = []
    for r in range(R):
        lam = {kante(int(ordnung[r, p]), int(vater[r, p])): float(L[r, p]) for p in range(1, d)}
        m, e = abstand_m_baum(baeume[r], lam)
        M[r] = m
        eng.append(e)
    return M, eng


def zelle_strang(lam_schwach: float, lam_rest: float, N: int, R: int, seeds: dict, d: int = D) -> dict:
    """Welt „zufälliger Baum, alle Kanten lam_rest, eine zufällige Kante lam_schwach“. Gezählt: richtig, Fehlfälle, davon die mit fehlender schwacher Kante, Ein-Kanten-Fehler,
    Summe des Abstands M (nat) über die Versuche."""
    baeume = baumfolge("zufällig", d, R, seeds["wahrheit"])
    ordnung, vater = baum_arrays(baeume, d)
    L, plaetze = staerken_strang(R, d, lam_rest, lam_schwach, seeds["staerken"])
    blk = BlockSplitMix64(seeds["daten"])
    res = lerne(R, N, d, (2,) * d, lambda a, b: ziehe_baumdaten(ordnung[a:b], vater[a:b], L[a:b], 2, N, blk, a * N * d), seeds)
    z = fehlerzaehlung(res["A"], adjazenz(baeume, d))
    fehl = ~z["richtig"]
    schwach_fehlt = np.array([not res["A"][r, ordnung[r, plaetze[r]], vater[r, plaetze[r]]] for r in range(R)])
    M, _ = _abstaende(baeume, ordnung, vater, L, d)
    return {"R": R, "richtig": int(z["richtig"].sum()), "fehl": int(fehl.sum()), "fehlt_schwache": int((fehl & schwach_fehlt).sum()),
            "ein_kante": int((fehl & (z["falsch"] == 1)).sum()), "m_summe": float(M.sum())}


def auc(erfolg: np.ndarray, wert: np.ndarray) -> float:
    """Wahrscheinlichkeit, dass ein zufälliger Erfolg den größeren Wert hat als ein zufälliger Fehlschlag (Gleichstand zählt halb); 0,5 = Raten. Mann-Whitney über die Ränge."""
    erfolg = np.asarray(erfolg, dtype=bool)
    n1, n0 = int(erfolg.sum()), int((~erfolg).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ordnung = np.argsort(wert, kind="mergesort")
    sortiert = np.asarray(wert)[ordnung]
    raenge = np.empty(len(wert))
    i = 0
    while i < len(wert):
        j = i
        while j + 1 < len(wert) and sortiert[j + 1] == sortiert[i]:
            j += 1
        raenge[ordnung[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((raenge[erfolg].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def bootstrap_auc(erfolg, wert_a, wert_b, wiederholungen: int, seed: int) -> dict:
    """Bootstrap-Standardfehler der AUC beider Maße und ihres Unterschieds (gepaart: dieselben gezogenen Versuche)."""
    erfolg = np.asarray(erfolg, dtype=bool)
    n = len(erfolg)
    blk = BlockSplitMix64(seed)
    a_liste, b_liste = [], []
    for w in range(wiederholungen):
        idx = (blk.abschnitt(w * n, n) % np.uint64(n)).astype(np.int64)
        if erfolg[idx].all() or (~erfolg[idx]).all():
            continue
        a_liste.append(auc(erfolg[idx], wert_a[idx]))
        b_liste.append(auc(erfolg[idx], wert_b[idx]))
    a_liste, b_liste = np.array(a_liste), np.array(b_liste)
    return {"se_a": float(a_liste.std(ddof=1)), "se_b": float(b_liste.std(ddof=1)), "se_diff": float((b_liste - a_liste).std(ddof=1))}


def zelle_gemischt(N: int, R: int, seeds: dict, lo: float = 0.3, hi: float = 0.9, d: int = D, wiederholungen: int = 200) -> dict:
    """Welt „zufälliger Baum, jede Kante unabhängig gleichverteilt in [lo, hi]“. Gezählt: richtig, Fehlfälle, davon die ohne die schwächste Kante, ohne die engste Kante (die
    Kante, deren Ersatz durch eine Nicht-Kante am knappsten ist), Ein-Kanten-Fehler; AUC von λ_min und vom Abstand M als Vorhersage des Erfolgs (mit Bootstrap-Standardfehlern)."""
    baeume = baumfolge("zufällig", d, R, seeds["wahrheit"])
    ordnung, vater = baum_arrays(baeume, d)
    L = staerken_gemischt(R, d, lo, hi, seeds["staerken"])
    blk = BlockSplitMix64(seeds["daten"])
    res = lerne(R, N, d, (2,) * d, lambda a, b: ziehe_baumdaten(ordnung[a:b], vater[a:b], L[a:b], 2, N, blk, a * N * d), seeds)
    z = fehlerzaehlung(res["A"], adjazenz(baeume, d))
    fehl = ~z["richtig"]
    M, eng = _abstaende(baeume, ordnung, vater, L, d)
    lam_min = L[:, 1:].min(axis=1)
    p_min = 1 + L[:, 1:].argmin(axis=1)
    schwaechste_fehlt = np.array([not res["A"][r, ordnung[r, p_min[r]], vater[r, p_min[r]]] for r in range(R)])
    engste_fehlt = np.array([(eng[r] is not None) and (not res["A"][r, eng[r][0], eng[r][1]]) for r in range(R)])
    out = {"R": R, "richtig": int(z["richtig"].sum()), "fehl": int(fehl.sum()), "fehlt_schwaechste": int((fehl & schwaechste_fehlt).sum()),
           "fehlt_engste": int((fehl & engste_fehlt).sum()), "ein_kante": int((fehl & (z["falsch"] == 1)).sum()),
           "auc_lam_min": auc(z["richtig"], lam_min), "auc_abstand": auc(z["richtig"], M)}
    out.update(bootstrap_auc(z["richtig"], lam_min, M, wiederholungen, seeds["staerken"] ^ 0x5555))
    return out


# ------------------------------------------------------------------------------------------------ E3: Kanten nach Rauschen
E3_WELTEN = {
    "unabh2": {"text": "Unabhängig, alle 8 Variablen binär", "ks": (2,) * D, "art": "unabhängig"},
    "unabh3": {"text": "Unabhängig, alle 8 Variablen mit 3 Zuständen", "ks": (3,) * D, "art": "unabhängig"},
    "unabhmix": {"text": "Unabhängig, 6 Variablen binär und 2 mit 4 Zuständen", "ks": (2,) * 6 + (4,) * 2, "art": "unabhängig"},
    "wald": {"text": "Wald: Baum ohne eine zufällige Kante, binär, λ = 0,6", "ks": (2,) * D, "art": "wald", "lam": 0.6},
    "baum2_06": {"text": "Baum, binär, λ = 0,6", "ks": (2,) * D, "art": "baum", "lam": 0.6},
    "baum2_04": {"text": "Baum, binär, λ = 0,4", "ks": (2,) * D, "art": "baum", "lam": 0.4},
    "baum3_04": {"text": "Baum, 3 Zustände, λ = 0,4", "ks": (3,) * D, "art": "baum", "lam": 0.4},
}
E3_FILTER = ("p = 0,05", "Bonferroni über 7 Kanten", "Bonferroni über 28 Paare")


def e3_paartypen(ks) -> dict:
    """Paare nach Zustandszahlen (k_i, k_j) sortiert, z. B. {(2, 2): [(0, 1), ...], (2, 4): [...]}."""
    d = len(ks)
    out = {}
    for i in range(d):
        for j in range(i + 1, d):
            out.setdefault((min(ks[i], ks[j]), max(ks[i], ks[j])), []).append((i, j))
    return out


def zelle_rauschen(welt: str, N: int, R: int, seeds: dict, d: int = D) -> dict:
    """Zelle der Falle „Kanten nach Rauschen“. Gezählt (Versuche): je Filter die Summe der überlebenden Kanten des gelernten Baums und die Versuche mit mindestens einer;
    Summe der MI über alle Paare je Paartyp (zum Vergleich mit der Näherung (r-1)(c-1)/(2N)); Summe der Grade je Zustandszahl im gelernten Baum (ohne und mit Miller–Madow);
    bei Wahrheit Baum oder Wald: richtig (Baum gleich Wahrheit; Miller–Madow-Baum gleich Wahrheit), alle wahren Kanten im Baum, überlebende Menge gleich dem wahren Wald."""
    spec = E3_WELTEN[welt]
    ks = spec["ks"]
    blk = BlockSplitMix64(seeds["daten"])
    wahr = None
    if spec["art"] == "unabhängig":
        daten = lambda a, b: ziehe_unabhaengig(ks, b - a, N, blk, a * N * d)   # noqa: E731
    else:
        baeume = baumfolge("zufällig", d, R, seeds["wahrheit"])
        ordnung, vater = baum_arrays(baeume, d)
        L = staerken_gleich(R, d, spec["lam"])
        wahr_kanten = [set(t) for t in baeume]
        if spec["art"] == "wald":
            entf = BlockSplitMix64(seeds["staerken"]).abschnitt(0, R) % np.uint64(d - 1)
            entf = 1 + entf.astype(np.int64)
            L[np.arange(R), entf] = 0.0
            for r in range(R):
                wahr_kanten[r].discard(kante(int(ordnung[r, entf[r]]), int(vater[r, entf[r]])))
        k = ks[0]
        daten = lambda a, b: ziehe_baumdaten(ordnung[a:b], vater[a:b], L[a:b], k, N, blk, a * N * d)   # noqa: E731
        wahr = np.zeros((R, d, d), dtype=bool)
        for r in range(R):
            for a_, b_ in wahr_kanten[r]:
                wahr[r, a_, b_] = wahr[r, b_, a_] = True
    res = lerne(R, N, d, ks, daten, seeds, mm=True)
    MI, A, Amm = res["MI"], res["A"], res["A_mm"]
    out = {"R": R, "N": N, "welt": welt}
    ueb = {}
    for f in E3_FILTER:
        S = ueberlebende_kanten(A, MI, N, ks, f)
        ueb[f] = S
        n_k = S.sum(axis=(1, 2)) // 2
        out[f] = {"summe": int(n_k.sum()), "mind1": int((n_k > 0).sum())}
    Smm = ueberlebende_kanten(Amm, MI, N, ks, "Miller–Madow")
    n_k = Smm.sum(axis=(1, 2)) // 2
    out["Miller–Madow"] = {"summe": int(n_k.sum()), "mind1": int((n_k > 0).sum())}
    # MI-Summen je Paartyp
    typen = e3_paartypen(ks)
    out["verzerrung"] = {f"{a}x{b}": {"paare": len(ps), "summe_mi": float(sum(MI[:, i, j].sum() for i, j in ps)),
                                      "nenner": float(sum((ks[i] - 1) * (ks[j] - 1) for i, j in ps))} for (a, b), ps in typen.items()}
    # Grade je Zustandszahl
    grad = A.sum(axis=2)
    grad_mm = Amm.sum(axis=2)
    out["grad"] = {}
    for kk in sorted(set(ks)):
        idx = [v for v in range(d) if ks[v] == kk]
        out["grad"][str(kk)] = {"variablen": len(idx), "summe": int(grad[:, idx].sum()), "summe_mm": int(grad_mm[:, idx].sum())}
    if wahr is not None:
        out["wahr_kanten"] = int(wahr[0].sum() // 2)
        out["richtig"] = int(fehlerzaehlung(A, wahr)["richtig"].sum())
        out["richtig_mm"] = int(fehlerzaehlung(Amm, wahr)["richtig"].sum())
        out["alle_wahren_im_baum"] = int(((wahr & ~A).sum(axis=(1, 2)) == 0).sum())
        out["wald_genau"] = {f: int((ueb[f] == wahr).all(axis=(1, 2)).sum()) for f in E3_FILTER}
    return out


# ------------------------------------------------------------------------------------------------ E5: Gewicht MI gegen |Korrelation|
def zelle_gewicht(art: str, lam: float, N: int, R: int, seeds: dict, d: int = D) -> dict:
    """Zelle von Experiment 5: Chow–Liu mit der MI und mit |Korrelation| als Gewicht (dasselbe Gleichstandsrauschen), Anteil richtig je Gewicht, Anteil verschiedener Bäume.
    `art` = „binär“ (zufälliger Baum, alle Kanten λ, 8 Variablen) oder „nichtlinear“ (konstruierte Welt X, Y = X², Z; `lam` und `d` zählen dort nicht)."""
    tie = BlockSplitMix64(seeds["gleichstand"])
    if art == "binär":
        baeume = baumfolge("zufällig", d, R, seeds["wahrheit"])
        ordnung, vater = baum_arrays(baeume, d)
        L = staerken_gleich(R, d, lam)
        blk = BlockSplitMix64(seeds["daten"])
        ks = (2,) * d
        daten = lambda a, b: ziehe_baumdaten(ordnung[a:b], vater[a:b], L[a:b], 2, N, blk, a * N * d)   # noqa: E731
        wahr = adjazenz(baeume, d)
        zahlen = lambda X: X.astype(np.float64)   # noqa: E731
    elif art == "nichtlinear":
        d = 3
        ks = (3, 2, 3)
        blk = BlockSplitMix64(seeds["daten"])
        daten = lambda a, b: ziehe_nichtlinear(b - a, N, blk, a * N * 2)   # noqa: E731
        wahr = np.zeros((R, 3, 3), dtype=bool)
        for a_, b_ in ((0, 1), (0, 2)):
            wahr[:, a_, b_] = wahr[:, b_, a_] = True
        zahlen = werte_nichtlinear
    else:
        raise ValueError(art)
    A_mi = np.empty((R, d, d), dtype=bool)
    A_r = np.empty((R, d, d), dtype=bool)
    for a, b in pakete(R, N, d):
        X = daten(a, b)
        MI = paar_mi(X, ks)
        rau = gleichstand_rauschen(b - a, d, tie, start=a * d * d)
        A_mi[a:b] = chow_liu_stapel(MI, rau)
        A_r[a:b] = chow_liu_stapel(pearson_betrag(zahlen(X)), rau)
    gleich = (A_mi == A_r).all(axis=(1, 2))
    return {"R": R, "richtig_mi": int(fehlerzaehlung(A_mi, wahr)["richtig"].sum()), "richtig_korr": int(fehlerzaehlung(A_r, wahr)["richtig"].sum()),
            "verschieden": int((~gleich).sum())}


def se_anteil(k: int, n: int) -> float:
    """Standardfehler eines Anteils k/n: sqrt(p(1-p)/n)."""
    p = k / n
    return math.sqrt(p * (1 - p) / n)

"""Kern: empirische gegenseitige Information (MI, nat), Chow–Liu-Baum als Maximum-Spannbaum, Gleichstandsregel, G-Test-Schwellen, Miller–Madow-Abzug.

Chow und Liu (1968): unter allen Baummodellen hat der Maximum-Spannbaum über der MI aller Variablenpaare die größte Likelihood (Aufzählung aller Bäume in den Tests).
Einheiten: `paar_mi` und `chow_liu_stapel` rechnen viele Versuche auf einmal (numpy); `kruskal_max` ist die eigene, einzeln lesbare Fassung (Union-Find) für ein Gewichtsfeld.
Gleichstände (z. B. bei N = 1, wo alle MI 0 sind) werden zufällig aufgelöst: zu jedem Gewicht kommt 1e-12 mal eine Zufallszahl aus dem eigenen Gleichstands-Strom."""

import math
from collections import Counter
from functools import lru_cache

import numpy as np

from chl_block import BlockSplitMix64
from chl_pruefer import kante

RAUSCHEN = 1e-12


# ------------------------------------------------------------------------------------------------ empirische MI
def mi_spalten(a, b) -> float:
    """Empirische MI (nat) zweier Spalten beliebiger Werte, aus den Zählungen: Summe n_ab/N · ln(n_ab·N/(n_a·n_b)). Einzelfassung für Handwerte und Tests."""
    N = len(a)
    c = Counter(zip(a, b))
    ca, cb = Counter(a), Counter(b)
    return sum(n / N * math.log(n * N / (ca[x] * cb[y])) for (x, y), n in c.items())


def entropie_spalte(a) -> float:
    N = len(a)
    return -sum(n / N * math.log(n / N) for n in Counter(a).values())


def mi_matrix_spalten(spalten) -> dict:
    """{(i, j): MI} aller Paare i < j aus einer Liste von Spalten."""
    d = len(spalten)
    return {(i, j): mi_spalten(spalten[i], spalten[j]) for i in range(d) for j in range(i + 1, d)}


def paar_mi(X: np.ndarray, ks) -> np.ndarray:
    """Empirische MI (nat) aller Paare für R Datensätze auf einmal: X (R, N, d) mit Werten 0 .. ks[v]-1; Rückgabe (R, d, d), Diagonale 0."""
    R, N, d = X.shape
    kmax = int(max(ks))
    eins = np.zeros((R, N, d * kmax), dtype=np.float32)
    idx = X.astype(np.int64) + kmax * np.arange(d)[None, None, :]
    np.put_along_axis(eins, idx, 1.0, axis=2)
    Z = np.matmul(eins.transpose(0, 2, 1), eins).astype(np.float64).reshape(R, d, kmax, d, kmax)   # Zählungen n_{i=a, j=b}
    m = eins.sum(axis=1, dtype=np.float64).reshape(R, d, kmax)                                       # Zählungen n_{i=a}
    with np.errstate(divide="ignore", invalid="ignore"):
        lz = np.log(Z)
        lm = np.log(m)
        term = Z * (lz + math.log(N) - lm[:, :, :, None, None] - lm[:, None, None, :, :])
    term = np.where(Z > 0, term, 0.0)
    MI = term.sum(axis=(2, 4)) / N
    MI[:, np.arange(d), np.arange(d)] = 0.0
    return MI


def miller_madow_abzug(ks, N: int) -> np.ndarray:
    """(d, d)-Matrix (k_i - 1)(k_j - 1)/(2N): die Verzerrung der MI bei Unabhängigkeit in erster Näherung (nominale Zustandszahlen)."""
    k1 = np.asarray(ks, dtype=np.float64) - 1.0
    return np.outer(k1, k1) / (2.0 * N)


def pearson_betrag(W: np.ndarray) -> np.ndarray:
    """|Pearson-Korrelation| aller Spaltenpaare, (R, N, d) -> (R, d, d); eine konstante Spalte hat Korrelation 0 (kein NaN)."""
    Wc = W - W.mean(axis=1, keepdims=True)
    cov = np.einsum("rni,rnj->rij", Wc, Wc)
    sd = np.sqrt(np.einsum("rii->ri", cov))
    nenner = sd[:, :, None] * sd[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(nenner > 0, cov / nenner, 0.0)
    d = W.shape[2]
    r[:, np.arange(d), np.arange(d)] = 0.0
    return np.abs(r)


# ------------------------------------------------------------------------------------------------ Maximum-Spannbaum
def kruskal_max(w: dict, n: int, reihenfolge=None) -> frozenset:
    """Maximum-Spannbaum nach Kruskal mit eigenem Union-Find. `w[(i, j)]` (i < j) = Gewicht; Gleichstände nach `reihenfolge` (Liste von Kanten) oder nach der Kante selbst."""
    rang = {e: i for i, e in enumerate(reihenfolge)} if reihenfolge else None
    kanten = sorted(w, key=lambda e: (-w[e], rang[e] if rang else e))
    eltern = list(range(n))

    def wurzel(x):
        while eltern[x] != x:
            eltern[x] = eltern[eltern[x]]
            x = eltern[x]
        return x

    baum = []
    for a, b in kanten:
        ra, rb = wurzel(a), wurzel(b)
        if ra != rb:
            eltern[ra] = rb
            baum.append(kante(a, b))
            if len(baum) == n - 1:
                break
    return frozenset(baum)


def kruskal_protokoll(w: dict, n: int, reihenfolge=None) -> list:
    """Kruskal Schritt für Schritt: Liste (Kante, Gewicht, aufgenommen) in der Reihenfolge absteigender Gewichte; 'aufgenommen' = die Kante schließt keinen Kreis.
    Dieselbe Regel und dieselbe Gleichstandsordnung wie `kruskal_max`; die Liste zeigt die Reihenfolge, die der Verfahrensschritt in der App erklärt."""
    rang = {e: i for i, e in enumerate(reihenfolge)} if reihenfolge else None
    kanten = sorted(w, key=lambda e: (-w[e], rang[e] if rang else e))
    eltern = list(range(n))

    def wurzel(x):
        while eltern[x] != x:
            eltern[x] = eltern[eltern[x]]
            x = eltern[x]
        return x

    out = []
    for a, b in kanten:
        ra, rb = wurzel(a), wurzel(b)
        if ra != rb:
            eltern[ra] = rb
        out.append(((a, b), w[(a, b)], ra != rb))
    return out


def gleichstand_rauschen(R: int, d: int, block: BlockSplitMix64, start: int = 0) -> np.ndarray:
    """Symmetrisches Rauschen (R, d, d) der Größe RAUSCHEN für die Gleichstandsregel; Versuch r liest die Folgenplätze start + r·d² bis start + (r+1)·d²."""
    U = block.gleichverteilt(start, R * d * d).reshape(R, d, d)
    oben = np.triu(U, 1)
    return RAUSCHEN * (oben + oben.transpose(0, 2, 1))


def mst_stapel(W: np.ndarray) -> np.ndarray:
    """Maximum-Spannbaum für R Gewichtsmatrizen (R, d, d) auf einmal (Prim); bei lauter verschiedenen Gewichten gleich dem von `kruskal_max`. Rückgabe: Nachbarschaft (R, d, d) bool."""
    R, d, _ = W.shape
    ar = np.arange(R)
    im_baum = np.zeros((R, d), dtype=bool)
    im_baum[:, 0] = True
    beste = W[:, 0, :].copy()
    von = np.zeros((R, d), dtype=np.int64)
    A = np.zeros((R, d, d), dtype=bool)
    for _ in range(d - 1):
        kand = np.where(im_baum, -np.inf, beste)
        v = kand.argmax(axis=1)
        u = von[ar, v]
        A[ar, u, v] = True
        A[ar, v, u] = True
        im_baum[ar, v] = True
        wv = W[ar, v, :]
        besser = (wv > beste) & ~im_baum
        beste = np.where(besser, wv, beste)
        von = np.where(besser, v[:, None], von)
    return A


def chow_liu_stapel(W: np.ndarray, rauschen: np.ndarray) -> np.ndarray:
    """Chow–Liu-Bäume aus Gewichten (R, d, d) mit Gleichstandsrauschen; Rückgabe Nachbarschaft (R, d, d) bool."""
    return mst_stapel(W + rauschen)


def kanten_aus_adjazenz(A: np.ndarray) -> frozenset:
    """Kantenmenge aus einer (d, d)-Nachbarschaftsmatrix."""
    i, j = np.nonzero(np.triu(A, 1))
    return frozenset(zip(i.tolist(), j.tolist()))


def gewichte_dict(M: np.ndarray) -> dict:
    d = M.shape[0]
    return {(i, j): float(M[i, j]) for i in range(d) for j in range(i + 1, d)}


# ------------------------------------------------------------------------------------------------ G-Test
@lru_cache(maxsize=None)
def g_schwelle(freiheitsgrade: int, alpha: float) -> float:
    """Schwelle der Teststatistik G = 2N·MI: Quantil 1 - alpha der Chi-Quadrat-Verteilung (scipy, erst hier importiert)."""
    from scipy.stats import chi2

    return float(chi2.ppf(1.0 - alpha, freiheitsgrade))


def freiheitsgrade(ks) -> np.ndarray:
    k1 = np.asarray(ks, dtype=np.int64) - 1
    return np.outer(k1, k1)


def schwellen_matrix(ks, alpha: float) -> np.ndarray:
    """(d, d) Schwellen für G je Paar (Freiheitsgrade (k_i-1)(k_j-1))."""
    fg = freiheitsgrade(ks)
    d = len(ks)
    S = np.full((d, d), np.inf)
    for i in range(d):
        for j in range(d):
            if i != j and fg[i, j] > 0:
                S[i, j] = g_schwelle(int(fg[i, j]), alpha)
    return S


KORREKTUREN = ("keine", "Miller–Madow", "p = 0,05", "Bonferroni über 7 Kanten", "Bonferroni über 28 Paare")


def alpha_der_korrektur(korrektur: str, d: int):
    """Irrtumswahrscheinlichkeit je Test: 0,05 / 0,05 geteilt durch die Kantenzahl d-1 / geteilt durch die Paarzahl d(d-1)/2; sonst None."""
    if korrektur == "p = 0,05":
        return 0.05
    if korrektur == "Bonferroni über 7 Kanten":
        return 0.05 / (d - 1)
    if korrektur == "Bonferroni über 28 Paare":
        return 0.05 / (d * (d - 1) / 2)
    return None


def ueberlebende_kanten(A: np.ndarray, MI: np.ndarray, N: int, ks, korrektur: str) -> np.ndarray:
    """Von den Kanten des gelernten Baums A (R, d, d) diejenigen, die den Filter bestehen: 'keine' = alle; 'Miller–Madow' = MI nach Abzug > 0; sonst G = 2N·MI über der Schwelle."""
    d = A.shape[1]
    if korrektur == "keine":
        return A.copy()
    if korrektur == "Miller–Madow":
        return A & ((MI - miller_madow_abzug(ks, N)[None, :, :]) > 0)
    alpha = alpha_der_korrektur(korrektur, d)
    S = schwellen_matrix(ks, alpha)
    return A & ((2.0 * N * MI) > S[None, :, :])


# ------------------------------------------------------------------------------------------------ Gütemaße eines Baums aus Daten
def baum_loglik(spalten, kanten) -> float:
    """Maximale Log-Likelihood des Baummodells (Wurzel 0) aus den Zählungen der Datenspalten; rechnet nicht über die MI (Gegenprobe der Likelihood-Eigenschaft)."""
    n, N = len(spalten), len(spalten[0])
    nachbarn = {i: [] for i in range(n)}
    for a, b in kanten:
        nachbarn[a].append(b)
        nachbarn[b].append(a)
    reihe, vater = [0], {0: None}
    for x in reihe:
        for y in nachbarn[x]:
            if y not in vater:
                vater[y] = x
                reihe.append(y)
    ll = sum(c * math.log(c / N) for c in Counter(spalten[0]).values())
    for v in reihe[1:]:
        p = vater[v]
        cpv, cp = Counter(zip(spalten[p], spalten[v])), Counter(spalten[p])
        ll += sum(c * math.log(c / cp[a]) for (a, _b), c in cpv.items())
    return ll


def _det_ganzzahlig(a) -> int:
    """Exakte Determinante einer ganzzahligen Matrix (Bareiss, ohne Brüche und ohne Gleitkomma); die leere Matrix hat Determinante 1."""
    n = len(a)
    if n == 0:
        return 1
    a = [list(z) for z in a]
    vorzeichen, vorher = 1, 1
    for k in range(n - 1):
        if a[k][k] == 0:
            tausch = next((r for r in range(k + 1, n) if a[r][k] != 0), None)
            if tausch is None:
                return 0
            a[k], a[tausch] = a[tausch], a[k]
            vorzeichen = -vorzeichen
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // vorher
        vorher = a[k][k]
    return vorzeichen * a[n - 1][n - 1]


def anzahl_max_baeume(w: dict, n: int, toleranz: float = 1e-9) -> int:
    """Wie viele Maximum-Spannbäume haben die Gewichte `w`? Gewichtsklassen von oben nach unten; je Klasse und Zusammenhangskomponente der zusammengezogenen Kanten der
    Spanning-Tree-Zähler (Determinante der gekürzten Laplace-Matrix, Satz von Kirchhoff); das Produkt über alle ist die Zahl der besten Bäume."""
    kanten = sorted(w, key=lambda e: -w[e])
    eltern = list(range(n))

    def wurzel(x):
        while eltern[x] != x:
            eltern[x] = eltern[eltern[x]]
            x = eltern[x]
        return x

    gesamt = 1
    i = 0
    while i < len(kanten):
        j = i + 1
        while j < len(kanten) and w[kanten[j]] > w[kanten[j - 1]] - toleranz:
            j += 1
        klasse = [(wurzel(a), wurzel(b)) for a, b in kanten[i:j]]
        klasse = [(a, b) for a, b in klasse if a != b]
        if klasse:
            knoten = sorted({x for e in klasse for x in e})
            lokal = {x: t for t, x in enumerate(knoten)}
            gruppe = list(range(len(knoten)))

            def gw(x):
                while gruppe[x] != x:
                    gruppe[x] = gruppe[gruppe[x]]
                    x = gruppe[x]
                return x

            for a, b in klasse:
                gruppe[gw(lokal[a])] = gw(lokal[b])
            teile = {}
            for x in range(len(knoten)):
                teile.setdefault(gw(x), []).append(x)
            for mitglieder in teile.values():
                m = len(mitglieder)
                if m < 2:
                    continue
                pos = {x: t for t, x in enumerate(mitglieder)}
                L = [[0] * m for _ in range(m)]
                for a, b in klasse:
                    la, lb = lokal[a], lokal[b]
                    if la in pos and lb in pos:
                        L[pos[la]][pos[la]] += 1
                        L[pos[lb]][pos[lb]] += 1
                        L[pos[la]][pos[lb]] -= 1
                        L[pos[lb]][pos[la]] -= 1
                gesamt *= _det_ganzzahlig([zeile[1:] for zeile in L[1:]])
            for a, b in klasse:
                ra, rb = wurzel(a), wurzel(b)
                if ra != rb:
                    eltern[ra] = rb
        i = j
    return gesamt

"""Die erfundene Welt: wahre Bäume, Kanäle der Stärke λ, Datensätze und die exakten Verteilungen für Ring, XOR und die konstruierte nichtlineare Welt.

Kanal (symmetrisch, k Zustände, Stärke λ von 0 bis 1): der Kindwert gleicht dem Vaterwert mit Wahrscheinlichkeit (1 + (k-1)·λ)/k, jeder andere Wert hat (1 - λ)/k.
Bei k = 2 ist das die Umkehrwahrscheinlichkeit p = (1 - λ)/2. Die Wurzel (Variable 0) ist gleichverteilt. Alle Daten sind erfunden.

Zufall: nur `chl_block.BlockSplitMix64`; ein Versuch liest immer dieselben Folgenplätze (Versuch r ab r·N·d), egal wie die Versuche zu Paketen zusammengefasst werden."""

import itertools
import math

import numpy as np

from chl_block import BlockSplitMix64
from chl_pruefer import kante, wurzeln, zufallsbaum
from chl_rng import SplitMix64


def haelt_prob(lam: float, k: int) -> float:
    """Wahrscheinlichkeit, dass der Kindwert dem Vaterwert gleicht."""
    return (1.0 + (k - 1) * lam) / k


# ------------------------------------------------------------------------------------------------ wahre Bäume
def pfad_baum(d: int) -> frozenset:
    return frozenset((i, i + 1) for i in range(d - 1))


def stern_baum(d: int) -> frozenset:
    return frozenset((0, i) for i in range(1, d))


def baum_der_form(form: str, d: int, rng: SplitMix64) -> frozenset:
    """Wahrer Baum: „zufällig“ = gleichverteilt über alle d^(d-2) beschrifteten Bäume (Prüfer), „Pfad“ = 0-1-2-…, „Stern“ = Mitte 0."""
    if form == "zufällig":
        return zufallsbaum(rng, d)
    if form == "Pfad":
        return pfad_baum(d)
    if form == "Stern":
        return stern_baum(d)
    raise ValueError(form)


def baumfolge(form: str, d: int, anzahl: int, seed: int) -> list:
    """`anzahl` wahre Bäume einer Form (bei „zufällig“ jeder Versuch ein neuer, aus dem eigenen Strom `seed`)."""
    rng = SplitMix64(seed)
    if form == "zufällig":
        return [zufallsbaum(rng, d) for _ in range(anzahl)]
    t = baum_der_form(form, d, rng)
    return [t] * anzahl


def baum_arrays(baeume, d: int):
    """Wurzel 0, Breitensuche: Reihenfolge der Knoten (R, d) und der Vater je Platz (R, d; Platz 0 hat -1)."""
    R = len(baeume)
    ordnung = np.zeros((R, d), dtype=np.int64)
    vater = np.full((R, d), -1, dtype=np.int64)
    cache = {}
    for r, t in enumerate(baeume):
        z = cache.get(t)
        if z is None:
            reihe, v, _ = wurzeln(t, d)
            z = (reihe, [v[x] for x in reihe[1:]])
            cache[t] = z
        ordnung[r] = z[0]
        vater[r, 1:] = z[1]
    return ordnung, vater


def adjazenz(baeume, d: int) -> np.ndarray:
    """Boolesche Nachbarschaftsmatrizen (R, d, d) der Kantenmengen."""
    A = np.zeros((len(baeume), d, d), dtype=bool)
    for r, t in enumerate(baeume):
        for a, b in t:
            A[r, a, b] = A[r, b, a] = True
    return A


# ------------------------------------------------------------------------------------------------ Stärken je Kante (je Platz der Breitensuche)
def staerken_gleich(R: int, d: int, lam: float) -> np.ndarray:
    """(R, d): Stärke der Kante in den Platz p hinein (Platz 0 ist die Wurzel, ohne Kante: 0)."""
    L = np.full((R, d), float(lam))
    L[:, 0] = 0.0
    return L


def staerken_strang(R: int, d: int, lam_rest: float, lam_schwach: float, seed: int) -> tuple:
    """Alle Kanten `lam_rest`, eine zufällige (je Versuch) `lam_schwach`. Rückgabe: (Stärken, Platz der schwachen Kante je Versuch)."""
    L = staerken_gleich(R, d, lam_rest)
    plaetze = 1 + BlockSplitMix64(seed).abschnitt(0, R) % np.uint64(d - 1)
    plaetze = plaetze.astype(np.int64)
    L[np.arange(R), plaetze] = lam_schwach
    return L, plaetze


def staerken_gemischt(R: int, d: int, lo: float, hi: float, seed: int) -> np.ndarray:
    """Jede Kante unabhängig gleichverteilt in [lo, hi]."""
    u = BlockSplitMix64(seed).gleichverteilt(0, R * d).reshape(R, d)
    L = lo + (hi - lo) * u
    L[:, 0] = 0.0
    return L


# ------------------------------------------------------------------------------------------------ Datensätze
def ziehe_baumdaten(ordnung, vater, lam_platz, k: int, N: int, block: BlockSplitMix64, start: int = 0) -> np.ndarray:
    """Datensätze (R, N, d) aus der Welt „Baum mit symmetrischen Kanälen“; Versuch r liest die Folgenplätze start + r·N·d bis start + (r+1)·N·d."""
    R, d = ordnung.shape
    U = block.gleichverteilt(start, R * N * d).reshape(R, N, d)
    X = np.zeros((R, N, d), dtype=np.int8)
    ar = np.arange(R)[:, None]
    an = np.arange(N)[None, :]
    X[ar, an, ordnung[:, 0][:, None]] = np.minimum((U[:, :, 0] * k).astype(np.int64), k - 1)
    for p in range(1, d):
        knoten = ordnung[:, p][:, None]
        eltern = vater[:, p][:, None]
        xp = X[ar, an, eltern].astype(np.int64)
        ps = haelt_prob(lam_platz[:, p], k)[:, None]
        u = U[:, :, p]
        bleibt = u < ps
        if k > 1:
            nenner = np.where(ps < 1.0, 1.0 - ps, 1.0)
            anders = np.minimum(np.floor((u - ps) / nenner * (k - 1)).astype(np.int64), k - 2)
            anders = np.maximum(anders, 0)
            neu = np.where(bleibt, xp, (xp + 1 + anders) % k)
        else:
            neu = xp
        X[ar, an, knoten] = neu.astype(np.int8)
    return X


def ziehe_unabhaengig(ks, R: int, N: int, block: BlockSplitMix64, start: int = 0) -> np.ndarray:
    """Datensätze (R, N, d) aus unabhängigen Variablen; Variable v hat ks[v] gleich wahrscheinliche Zustände."""
    d = len(ks)
    U = block.gleichverteilt(start, R * N * d).reshape(R, N, d)
    kk = np.asarray(ks, dtype=np.float64)
    return np.minimum((U * kk).astype(np.int64), np.asarray(ks) - 1).astype(np.int8)


def ziehe_aus_verteilung(P, ks, R: int, N: int, block: BlockSplitMix64, start: int = 0) -> np.ndarray:
    """R Datensätze zu je N Zeilen aus einer Verteilung P über alle Zustände (C-Reihenfolge, `zustaende(ks)`)."""
    d = len(ks)
    zus = zustaende(ks)
    cum = np.cumsum(np.asarray(P, dtype=np.float64))
    cum /= cum[-1]
    u = block.gleichverteilt(start, R * N)
    idx = np.minimum(np.searchsorted(cum, u, side="right"), len(cum) - 1)
    return zus[idx].reshape(R, N, d).astype(np.int8)


# ------------------------------------------------------------------------------------------------ exakte Verteilungen
def zustaende(ks) -> np.ndarray:
    """Alle Zustände (S, d) in C-Reihenfolge (die letzte Variable läuft am schnellsten)."""
    return np.indices(tuple(ks)).reshape(len(ks), -1).T.astype(np.int64)


def verteilung_baum(kanten, lams, k: int, d: int) -> np.ndarray:
    """Gemeinsame Verteilung (k^d,) der Welt „Baum“ mit Wurzel 0; `lams[(a, b)]` = Stärke je Kante (oder eine Zahl für alle)."""
    zus = zustaende((k,) * d)
    reihe, vater, _ = wurzeln(kanten, d)
    P = np.full(len(zus), 1.0 / k)
    for v in reihe[1:]:
        lam = lams[kante(v, vater[v])] if isinstance(lams, dict) else lams
        ps = haelt_prob(lam, k)
        gleich = zus[:, v] == zus[:, vater[v]]
        P = P * np.where(gleich, ps, (1.0 - ps) / (k - 1) if k > 1 else 1.0)
    return P


def verteilung_ring(n: int, J: float) -> np.ndarray:
    """Ising-Ring aus n Bits: Gewicht exp(J · (Zahl der gleichen Nachbarpaare - Zahl der verschiedenen)), Nachbarn i und i+1 (zyklisch)."""
    zus = zustaende((2,) * n)
    e = np.zeros(len(zus))
    for i in range(n):
        e += np.where(zus[:, i] == zus[:, (i + 1) % n], 1.0, -1.0)
    w = np.exp(J * e)
    return w / w.sum()


def verteilung_xor() -> np.ndarray:
    """X1, X2 fair und unabhängig, X3 = X1 xor X2: jedes der vier möglichen Tripel hat 1/4."""
    P = np.zeros(8)
    for a, b in itertools.product((0, 1), repeat=2):
        P[a * 4 + b * 2 + (a ^ b)] = 0.25
    return P


NICHTLINEAR_KS = (3, 2, 3)
NICHTLINEAR_P_GLEICH = 0.8        # Z gleicht X mit Wahrscheinlichkeit 0,8, sonst je 0,1 für die beiden anderen Werte


def verteilung_nichtlinear() -> np.ndarray:
    """Konstruiert: X gleichverteilt auf {-1, 0, 1} (Zustand 0, 1, 2), Y = X² (Zustand 0 oder 1), Z = verrauschte Kopie von X (0,8 gleich, sonst je 0,1)."""
    P = np.zeros(NICHTLINEAR_KS)
    for x in range(3):
        for z in range(3):
            P[x, 1 if x != 1 else 0, z] += (1 / 3) * (NICHTLINEAR_P_GLEICH if z == x else (1 - NICHTLINEAR_P_GLEICH) / 2)
    return P.reshape(-1)


def ziehe_nichtlinear(R: int, N: int, block: BlockSplitMix64, start: int = 0) -> np.ndarray:
    """Datensätze der konstruierten Welt (R, N, 3): Spalten X (Zustand 0, 1, 2 = Wert -1, 0, 1), Y (0 oder 1 = X²), Z."""
    U = block.gleichverteilt(start, R * N * 2).reshape(R, N, 2)
    x = np.minimum((U[:, :, 0] * 3).astype(np.int64), 2)
    y = (x != 1).astype(np.int64)
    u = U[:, :, 1]
    bleibt = u < NICHTLINEAR_P_GLEICH
    anders = (u >= NICHTLINEAR_P_GLEICH + 0.5 * (1 - NICHTLINEAR_P_GLEICH)).astype(np.int64)
    z = np.where(bleibt, x, (x + 1 + anders) % 3)
    return np.stack([x, y, z], axis=2).astype(np.int8)


def werte_nichtlinear(X: np.ndarray) -> np.ndarray:
    """Zahlenwerte für die Korrelation: X und Z = Zustand - 1 (-1, 0, 1), Y = 0 oder 1."""
    W = X.astype(np.float64).copy()
    W[:, :, 0] -= 1.0
    W[:, :, 2] -= 1.0
    return W


# ------------------------------------------------------------------------------------------------ Größen aus einer exakten Verteilung
def randverteilungen(P, ks):
    """Einzelverteilungen (Randverteilungen, englisch marginals) jeder Variablen aus P."""
    T = np.asarray(P).reshape(tuple(ks))
    d = len(ks)
    return [T.sum(axis=tuple(a for a in range(d) if a != i)) for i in range(d)]


def entropie(p) -> float:
    p = np.asarray(p, dtype=np.float64).ravel()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def paar_mi_exakt(P, ks) -> np.ndarray:
    """Matrix (d, d) der gegenseitigen Information (MI, nat) aller Variablenpaare aus der exakten Verteilung; Diagonale 0."""
    T = np.asarray(P, dtype=np.float64).reshape(tuple(ks))
    d = len(ks)
    ra = randverteilungen(P, ks)
    M = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            pij = T.sum(axis=tuple(a for a in range(d) if a not in (i, j)))   # Achsen (i, j), da i < j
            erw = np.outer(ra[i], ra[j])
            m = pij > 0
            M[i, j] = M[j, i] = float((pij[m] * np.log(pij[m] / erw[m])).sum())
    return M


def multi_information(P, ks) -> float:
    """I_total = Summe der Einzel-Entropien minus gemeinsame Entropie (nat)."""
    return sum(entropie(p) for p in randverteilungen(P, ks)) - entropie(P)


def kl_baummodell(P, ks, kanten) -> float:
    """KL(P ‖ P_T): P_T = Wurzelverteilung · Produkt der bedingten Verteilungen längs der Kanten, alle aus den Paar-Randverteilungen von P (direkt gebaut, nicht über die MI)."""
    d = len(ks)
    T = np.asarray(P, dtype=np.float64).reshape(tuple(ks))
    ra = randverteilungen(P, ks)
    reihe, vater, _ = wurzeln(kanten, d)
    Q = np.ones(tuple(ks))
    shape = [1] * d
    shape[reihe[0]] = ks[reihe[0]]
    Q = Q * ra[reihe[0]].reshape(shape)
    for v in reihe[1:]:
        u = vater[v]
        pij = T.sum(axis=tuple(a for a in range(d) if a not in (u, v)))
        if u > v:
            pij = pij.T            # Achsen (u, v) in Schreibweise u zuerst
        # pij[a, b] mit a = Zustand von u, b = Zustand von v
        with np.errstate(divide="ignore", invalid="ignore"):
            bed = np.where(ra[u][:, None] > 0, pij / ra[u][:, None], 0.0)
        shape = [1] * d
        shape[u], shape[v] = ks[u], ks[v]
        B = bed if u < v else bed.T            # die Achsen von B müssen in der Reihenfolge der Achsen von Q stehen
        Q = Q * B.reshape(shape)
    m = T > 0
    return float((T[m] * np.log(T[m] / Q[m])).sum())


def bernoulli_entropie(p: float) -> float:
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log(p) + (1 - p) * math.log(1 - p))


def mi_binaer(lam: float) -> float:
    """MI (nat) zweier fairer Bits mit Korrelation λ: ln 2 - Hb((1 - |λ|)/2) (geschlossene Formel)."""
    return math.log(2.0) - bernoulli_entropie((1.0 - abs(lam)) / 2.0)


def mi_kanal(lam: float, k: int) -> float:
    """MI (nat) einer Kante der Stärke λ mit k Zuständen (gleichverteilte Wurzel): ln k + ps·ln ps + (1-ps)·ln((1-λ)/k)."""
    ps = haelt_prob(lam, k)
    if lam >= 1.0:
        return math.log(k)
    return math.log(k) + ps * math.log(ps) + (1.0 - ps) * math.log((1.0 - lam) / k)


def abstand_m_baum(kanten, lam: dict) -> tuple:
    """Abstand M eines Baums mit binären symmetrischen Kanälen: kleinstes Minimum über alle Nicht-Kanten f von [MI der schwächsten Baumkante auf dem Baumweg von f minus MI(f)];
    MI(f) gehört zur Stärke = Produkt der Stärken auf dem Weg. Rückgabe (M, engste Kante = die schwächste Baumkante auf dem Weg der Nicht-Kante mit dem kleinsten Abstand); (inf, None) bei d = 2."""
    kanten = set(kanten)
    knoten = sorted({x for e in kanten for x in e})
    nachbarn = {v: [] for v in knoten}
    for a, b in kanten:
        nachbarn[a].append(b)
        nachbarn[b].append(a)
    bestes, beste_kante = math.inf, None
    for s in knoten:
        produkt, schwach = {s: 1.0}, {s: (math.inf, None)}
        stapel = [s]
        while stapel:
            x = stapel.pop()
            for y in nachbarn[x]:
                if y not in produkt:
                    e = kante(x, y)
                    produkt[y] = produkt[x] * lam[e]
                    schwach[y] = min(schwach[x], (lam[e], e), key=lambda t: t[0])
                    stapel.append(y)
        for v in knoten:
            if v > s and kante(s, v) not in kanten:
                m = mi_binaer(schwach[v][0]) - mi_binaer(produkt[v])
                if m < bestes:
                    bestes, beste_kante = m, schwach[v][1]
    return bestes, beste_kante


def abstand_m(lam: float) -> float:
    """Abstand M zweier gleich starker Kanten hintereinander: MI(λ) - MI(λ²) (nat), binär. Kleinster Abstand zwischen einer Baumkante und der Nicht-Kante, die sie ersetzen könnte."""
    return mi_binaer(lam) - mi_binaer(lam * lam)

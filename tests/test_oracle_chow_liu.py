"""Orakel-Test chow-liu-demo / chow_liu: andere Rechenwege als die der Demo.

1. Maximum-Likelihood-Baum durch Aufzählung ALLER Bäume mit eigener, im Test geschriebener Likelihood (reine Python-Zählung, keine Funktion aus dem Kern), auch mit drei Zuständen.
2. MI gegen scikit-learn (`mutual_info_score`, nat), wenn vorhanden.
3. Exakte Wahrscheinlichkeit, die Kette bei d = 3 zu finden: Aufzählung ALLER Datensätze mit N = 3 und N = 4 Zeilen (2^9 bzw. 2^12), eigene MI, Gleichstandsregel „Anteil 1/Zahl der Gleichstände“.
4. KL-Divergenz des Baummodells: das Modell P_T wird Zustand für Zustand aus den Paar-Randverteilungen gebaut und mit `kl_baummodell` verglichen (Ring aus 4 Bits, alle 16 Bäume).
5. Zähler der gleich guten Bäume gegen Aufzählung aller Bäume (Ring aus 6 Bits: 1296 Bäume).

Die Gleichstandsregel der Demo ist zufällig; hier wird nur dort verglichen, wo es keinen Gleichstand gibt oder der Anteil gerechnet wird."""

import itertools
import math
from collections import Counter

import pytest

import chl_core as K
import chl_exakt as X
import chl_world as W
from chl_pruefer import alle_baeume


def _mi(a, b):
    """MI (nat) aus Zählungen, im Test selbst geschrieben."""
    N = len(a)
    ab, ca, cb = Counter(zip(a, b)), Counter(a), Counter(b)
    return sum(c / N * math.log(c * N / (ca[x] * cb[y])) for (x, y), c in ab.items())


def _loglik(cols, kanten):
    """Maximale Log-Likelihood eines Baummodells: Summe über Knoten und Elternwerte von n(a,b) ln(n(a,b)/n(a)), Wurzel 0 (eigene Breitensuche)."""
    d, N = len(cols), len(cols[0])
    nb = {i: [] for i in range(d)}
    for a, b in kanten:
        nb[a].append(b)
        nb[b].append(a)
    vater, reihe = {0: None}, [0]
    for x in reihe:
        for y in nb[x]:
            if y not in vater:
                vater[y] = x
                reihe.append(y)
    ll = sum(n * math.log(n / N) for n in Counter(cols[0]).values())
    for v in reihe[1:]:
        gemeinsam = Counter(zip(cols[vater[v]], cols[v]))
        eltern = Counter(cols[vater[v]])
        ll += sum(n * math.log(n / eltern[a]) for (a, _b), n in gemeinsam.items())
    return ll


@pytest.mark.parametrize("d,k,N,reps", [(4, 2, 25, 10), (4, 3, 40, 10), (5, 2, 30, 6)])
def test_ml_baum_durch_aufzaehlung_aller_baeume_mit_eigener_likelihood(d, k, N, reps):
    import numpy as np

    rng = np.random.default_rng(100 * d + k)
    baeume = alle_baeume(d)
    eindeutig = 0
    for _ in range(reps):
        Xd = rng.integers(0, k, size=(N, d))
        for j in range(1, d):                                        # Abhängigkeit hineinbringen
            Xd[:, j] = np.where(rng.random(N) < 0.5, Xd[:, j - 1], Xd[:, j])
        cols = [tuple(Xd[:, j].tolist()) for j in range(d)]
        ll = {t: _loglik(cols, t) for t in baeume}
        top = max(ll.values())
        sieger = [t for t, v in ll.items() if v > top - 1e-9]
        w = K.gewichte_dict(K.paar_mi(Xd[None].astype(np.int8), (k,) * d)[0])
        gewaehlt = K.kruskal_max(w, d)
        assert gewaehlt in sieger
        eindeutig += len(sieger) == 1
        # Das Gegenstück: der Baum mit der kleinsten Likelihood wird nicht gewählt (Sabotage-Probe des Orakels)
        assert ll[gewaehlt] >= max(ll.values()) - 1e-9 > min(ll.values()) - 1e-9
    assert eindeutig >= reps - 2


def test_mi_gegen_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    import numpy as np

    rng = np.random.default_rng(4)
    for _ in range(10):
        a = rng.integers(0, 3, 60)
        b = np.where(rng.random(60) < 0.4, a, rng.integers(0, 4, 60))
        mine = K.paar_mi(np.stack([a, b], axis=1)[None].astype(np.int8), (3, 4))[0, 0, 1]
        assert mine == pytest.approx(metrics.mutual_info_score(a, b), abs=1e-9)


def _kette_exakt_durch_alle_datensaetze(N, lam):
    """P(Chow–Liu findet die Kette X1–X2–X3) bei N Zeilen: jeder der 2^(3N) Datensätze mit seiner Wahrscheinlichkeit; die Nicht-Kante (X1, X3) muss die kleinste MI haben, bei k Gleichständen zählt 1/k."""
    pflip = (1 - lam) / 2
    zustaende = list(itertools.product((0, 1), repeat=3))
    pz = [0.5 * (1 - pflip if s[1] == s[0] else pflip) * (1 - pflip if s[2] == s[1] else pflip) for s in zustaende]
    total = 0.0
    for zeilen in itertools.product(range(8), repeat=N):
        p = 1.0
        for z in zeilen:
            p *= pz[z]
        cols = [tuple(zustaende[z][i] for z in zeilen) for i in range(3)]
        w = {(i, j): _mi(cols[i], cols[j]) for i, j in ((0, 1), (1, 2), (0, 2))}
        kleinste = min(w.values())
        gleichstand = [e for e, v in w.items() if v < kleinste + 1e-12]
        if (0, 2) in gleichstand:
            total += p / len(gleichstand)
    return total


@pytest.mark.parametrize("N", [1, 2, 3, 4])
def test_exakte_kettenwahrscheinlichkeit_gegen_aufzaehlung_aller_datensaetze(N):
    assert X.wahrscheinlichkeit_kette_d3(N, 0.6) == pytest.approx(_kette_exakt_durch_alle_datensaetze(N, 0.6), abs=1e-12)


def test_kl_des_baummodells_zustand_fuer_zustand_gebaut():
    n = 4
    P = W.verteilung_ring(n, 0.5)
    ks = (2,) * n
    zus = list(itertools.product((0, 1), repeat=n))
    p = dict(zip(zus, P))

    def rand(vs):
        out = Counter()
        for z, pz in p.items():
            out[tuple(z[v] for v in vs)] += pz
        return out

    p1 = [rand((v,)) for v in range(n)]
    p2 = {(a, b): rand((a, b)) for a in range(n) for b in range(a + 1, n)}
    for baum in alle_baeume(n):
        nb = {i: [] for i in range(n)}
        for a, b in baum:
            nb[a].append(b)
            nb[b].append(a)
        vater, reihe = {0: None}, [0]
        for x in reihe:
            for y in nb[x]:
                if y not in vater:
                    vater[y] = x
                    reihe.append(y)
        kl = 0.0
        for z, pz in p.items():
            q = p1[0][(z[0],)]
            for v in reihe[1:]:
                u = vater[v]
                gem = p2[(min(u, v), max(u, v))][(z[min(u, v)], z[max(u, v)])]
                q *= gem / p1[u][(z[u],)]
            kl += pz * math.log(pz / q)
        assert W.kl_baummodell(P, ks, baum) == pytest.approx(kl, abs=1e-12)


def test_zaehler_gleich_guter_baeume_gegen_aufzaehlung_aller_1296_baeume_beim_ring_aus_6_bits():
    n = 6
    MI = W.paar_mi_exakt(W.verteilung_ring(n, 0.5), (2,) * n)
    w = {(i, j): round(float(MI[i, j]), 10) for i in range(n) for j in range(i + 1, n)}
    summen = {t: sum(w[e] for e in t) for t in alle_baeume(n)}
    top = max(summen.values())
    gleich = [t for t, v in summen.items() if v > top - 1e-9]
    assert len(alle_baeume(n)) == 1296 and len(gleich) == K.anzahl_max_baeume(w, n) == 6

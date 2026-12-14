"""Exakte Rechnungen durch Aufzählung (keine Simulation): Erwartung der empirischen MI bei Unabhängigkeit, Wahrscheinlichkeit, in d = 3 die Kette zu finden.

Die Größen stehen in der App neben den simulierten Werten und dienen den Tests als Wahrheit (jede Zähltafel einzeln aufgezählt, Wahrscheinlichkeit nach Multinomial)."""

import itertools
import math
from collections import Counter
from math import comb, lgamma, log

import numpy as np


def _zerlegungen(k: int, teile: int):
    """Alle Zerlegungen der Zahl k in `teile` nichtnegative Summanden (Reihenfolge zählt)."""
    if teile == 1:
        yield (k,)
        return
    for a in range(k + 1):
        for rest in _zerlegungen(k - a, teile - 1):
            yield (a,) + rest


def erwartete_mi_2x2(N: int) -> float:
    """Exakte Erwartung der empirischen MI (nat) zweier unabhängiger fairer Bits bei N Zeilen: Summe über (n_x, n_y, n_11) der Wahrscheinlichkeit mal MI der Zähltafel."""
    total = 0.0
    logfak = np.array([lgamma(i + 1) for i in range(N + 2)])
    for nx in range(1, N):
        px = comb(N, nx) / 2.0**N
        for ny in range(1, N):
            py = comb(N, ny) / 2.0**N
            n11 = np.arange(max(0, nx + ny - N), min(nx, ny) + 1)
            lph = (logfak[nx] + logfak[N - nx] + logfak[ny] + logfak[N - ny] - logfak[N]
                   - logfak[n11] - logfak[nx - n11] - logfak[ny - n11] - logfak[N - nx - ny + n11])
            ph = np.exp(lph)                                   # hypergeometrische Wahrscheinlichkeit der Zähltafel
            zellen = ((n11, nx, ny), (nx - n11, nx, N - ny), (ny - n11, N - nx, ny), (N - nx - ny + n11, N - nx, N - ny))
            mi = np.zeros(len(n11))
            for c, a, b in zellen:
                c = np.asarray(c, dtype=np.float64)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mi += np.where(c > 0, c / N * np.log(c * N / (a * b)), 0.0)
            total += px * py * float((ph * mi).sum())
    return total


def erwartete_mi_2x2_aufzaehlung(N: int) -> float:
    """Dieselbe Erwartung auf dem plumpen Weg (dreifache Schleife, Zähltafeln einzeln); für kleine N, als Gegenprobe."""
    tot = 0.0
    for nx in range(N + 1):
        px = comb(N, nx) / 2**N
        for ny in range(N + 1):
            py = comb(N, ny) / 2**N
            for n11 in range(max(0, nx + ny - N), min(nx, ny) + 1):
                ph = comb(nx, n11) * comb(N - nx, ny - n11) / comb(N, ny)
                tab = {(1, 1): n11, (1, 0): nx - n11, (0, 1): ny - n11, (0, 0): N - nx - ny + n11}
                m = 0.0
                for (a, b), k in tab.items():
                    if k:
                        na = nx if a else N - nx
                        nb = ny if b else N - ny
                        m += k / N * log(k * N / (na * nb))
                tot += px * py * ph * m
    return tot


def erwartete_mi_2x4(N: int) -> float:
    """Exakte Erwartung der empirischen MI (nat) eines fairen Bits und einer gleichverteilten 4-Zustands-Variable, unabhängig, N Zeilen (N klein: Zerlegungen aufgezählt)."""
    tot = 0.0
    for cy in _zerlegungen(N, 4):
        py = math.factorial(N)
        for k in cy:
            py //= math.factorial(k)
        py = py / 4**N
        for nx in range(N + 1):
            px = comb(N, nx) / 2**N
            for a in _zerlegungen(nx, 4):
                if any(a[j] > cy[j] for j in range(4)):
                    continue
                ph = 1
                for j in range(4):
                    ph *= comb(cy[j], a[j])
                ph /= comb(N, nx)
                m = 0.0
                for j in range(4):
                    for xv, k in ((1, a[j]), (0, cy[j] - a[j])):
                        if k:
                            nxv = nx if xv else N - nx
                            m += k / N * log(k * N / (nxv * cy[j]))
                tot += py * px * ph * m
    return tot


def verzerrung_verhaeltnis_2x2(N: int) -> float:
    """E[MI] ÷ (1/(2N)) bei zwei unabhängigen fairen Bits: die Näherung (r-1)(c-1)/(2N) sagt 1."""
    return erwartete_mi_2x2(N) * 2 * N


def wahrscheinlichkeit_kette_d3(N: int, lam: float) -> float:
    """Exakte Wahrscheinlichkeit, bei d = 3 (Kette X1 - X2 - X3, faire Bits, Stärke λ) mit N Zeilen die Kette zu finden (Chow–Liu, Gleichstände zufällig): über alle Zähltafeln.

    Die Nicht-Kante (X1, X3) muss die kleinste MI haben; bei einem Gleichstand zählt der Anteil 1/(Zahl der Gleichstände)."""
    pflip = (1.0 - lam) / 2.0
    zustaende = list(itertools.product((0, 1), repeat=3))
    pr = [0.5 * (1 - pflip if s[1] == s[0] else pflip) * (1 - pflip if s[2] == s[1] else pflip) for s in zustaende]
    paare = ((0, 1), (1, 2), (0, 2))
    fak = [math.factorial(k) for k in range(N + 1)]
    gesamt = 0.0
    for c in _zerlegungen(N, 8):
        pm = float(fak[N])
        for k, q in zip(c, pr):
            pm = pm / fak[k] * q**k
        if pm == 0:
            continue
        gew = []
        for i, j in paare:
            tab = Counter()
            for k, s in zip(c, zustaende):
                tab[(s[i], s[j])] += k
            ci, cj = Counter(), Counter()
            for (a, b), k in tab.items():
                ci[a] += k
                cj[b] += k
            gew.append(sum(k / N * log(k * N / (ci[a] * cj[b])) for (a, b), k in tab.items() if k))
        mn = min(gew)
        kleinste = [e for e, v in zip(paare, gew) if v < mn + 1e-12]
        if (0, 2) in kleinste:
            gesamt += pm / len(kleinste)
    return gesamt

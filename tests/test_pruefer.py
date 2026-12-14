"""Prüfer-Erzeuger (eigene Kopie, nur für die Zufallsbäume der Welt): Handwerttest gegen H1 aus A1, Aufzählung aller Bäume, Hin und zurück, Gleichverteilung.

Dieser Ordner importiert nichts aus A1; die Kopie ist an den Handwerten von A1 geprüft (Code (3, 3, 4, 4) mit Knoten 1..6 ist hier (2, 2, 3, 3) mit Knoten 0..5)."""

import itertools
from collections import Counter

import pytest
from conftest import H1_CODE, H1_KANTEN, H1_N

from chl_pruefer import (
    alle_baeume,
    decode_pruefer,
    encode_pruefer,
    ist_baum,
    kante,
    wurzeln,
    zufallsbaum,
)
from chl_rng import SplitMix64


def test_handwert_h1_decode_und_encode():
    assert decode_pruefer(H1_CODE, H1_N) == H1_KANTEN
    assert encode_pruefer(H1_KANTEN, H1_N) == H1_CODE


@pytest.mark.parametrize("n,anzahl", [(2, 1), (3, 3), (4, 16), (5, 125), (6, 1296)])
def test_alle_baeume_sind_n_hoch_n_minus_2_verschiedene_baeume(n, anzahl):
    baeume = alle_baeume(n)
    assert len(baeume) == anzahl == len(set(baeume)) == (n ** (n - 2) if n > 2 else 1)
    assert all(ist_baum(t, n) and len(t) == n - 1 for t in baeume)


def test_hin_und_zurueck_fuer_alle_codes_bei_n_6():
    n = 6
    for code in itertools.product(range(n), repeat=n - 2):
        assert encode_pruefer(decode_pruefer(code, n), n) == code


def test_kein_baum_wird_als_baum_akzeptiert():
    assert not ist_baum({(0, 1), (2, 3)}, 4)                 # zwei Teile
    assert not ist_baum({(0, 1), (1, 2), (0, 2)}, 4)         # Kreis, Knoten 3 fehlt
    assert not ist_baum({(0, 1), (1, 2)}, 4)                 # zu wenige Kanten


def test_kanten_stehen_klein_zuerst_und_wurzeln_ist_breitensuche_ab_0():
    assert kante(5, 2) == (2, 5)
    reihe, vater, _ = wurzeln(H1_KANTEN, H1_N)
    assert reihe[0] == 0 and sorted(reihe) == list(range(H1_N)) and vater[0] is None
    assert all(kante(v, vater[v]) in H1_KANTEN for v in reihe[1:])


def test_zufallsbaum_ist_ein_baum_und_gleichverteilt_bei_n_4():
    r = SplitMix64(11)
    zaehler = Counter(zufallsbaum(r, 4) for _ in range(16000))
    assert len(zaehler) == 16 and all(ist_baum(t, 4) for t in zaehler)
    assert max(abs(c - 1000) for c in zaehler.values()) < 4.5 * (1000 * 15 / 16) ** 0.5     # 4,5 Standardabweichungen je Baum
    assert 8 ** 6 == 262144

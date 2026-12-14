"""Die erfundene Welt: Kanäle, Ziehungen gegen exakte Verteilungen, Abstand M, Verzerrung der MI (exakt), exakte Wahrscheinlichkeit gegen Simulation, Ring, XOR, nichtlineare Welt."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import chl_core as K
import chl_exakt as X
import chl_world as W
from chl_block import BlockSplitMix64
from chl_pruefer import kante


def test_kanal_haltewahrscheinlichkeit_und_mi_der_kante_handwerte():
    assert W.haelt_prob(0.6, 2) == pytest.approx(0.8) and W.haelt_prob(0.0, 3) == pytest.approx(1 / 3) and W.haelt_prob(1.0, 4) == 1.0
    assert W.mi_binaer(0.6) == pytest.approx(0.19274, abs=5e-6) and W.mi_binaer(0.36) == pytest.approx(0.06628, abs=5e-6)
    assert W.mi_binaer(0.0) == pytest.approx(0.0, abs=1e-15) and W.mi_binaer(1.0) == pytest.approx(math.log(2))
    for lam in (0.2, 0.6, 0.95):
        assert W.mi_kanal(lam, 2) == pytest.approx(W.mi_binaer(lam), abs=1e-12)


def test_abstand_m_handwerte_der_plan_tabelle():
    erwartet = {0.2: 0.0193, 0.4: 0.0694, 0.6: 0.1265, 0.8: 0.1463, 0.9: 0.1154, 0.95: 0.0779, 0.99: 0.0243}
    for lam, m in erwartet.items():
        assert W.abstand_m(lam) == pytest.approx(m, abs=6e-5), lam
    assert max(erwartet, key=lambda x: W.abstand_m(x)) == 0.8                     # im Raster am größten bei 0,8, danach fallend


def test_abstand_m_baum_stimmt_bei_gleichen_staerken_mit_der_formel_und_findet_die_engste_kante():
    kette = frozenset({(0, 1), (1, 2), (2, 3)})
    lam = {(0, 1): 0.6, (1, 2): 0.6, (2, 3): 0.6}
    m, eng = W.abstand_m_baum(kette, lam)
    assert m == pytest.approx(W.abstand_m(0.6), abs=1e-12) and eng in lam
    lam2 = {(0, 1): 0.9, (1, 2): 0.3, (2, 3): 0.9}
    m2, eng2 = W.abstand_m_baum(kette, lam2)
    assert eng2 == (1, 2) and m2 == pytest.approx(W.mi_binaer(0.3) - W.mi_binaer(0.9 * 0.3), abs=1e-12)
    assert W.abstand_m_baum(frozenset({(0, 1)}), {(0, 1): 0.5})[0] == math.inf


def test_ziehung_gegen_die_exakte_verteilung_einer_kette():
    kette = frozenset({(0, 1), (1, 2), (2, 3)})
    P = W.verteilung_baum(kette, 0.6, 2, 4)
    assert P.sum() == pytest.approx(1.0)
    o, v = W.baum_arrays([kette], 4)
    N = 80000
    Xd = W.ziehe_baumdaten(o, v, W.staerken_gleich(1, 4, 0.6), 2, N, BlockSplitMix64(3))[0]
    zus = W.zustaende((2,) * 4)
    idx = (Xd.astype(np.int64) * (2 ** np.arange(3, -1, -1))).sum(axis=1)
    freq = np.bincount(idx, minlength=16) / N
    assert np.abs(freq - P).max() < 4.5 * math.sqrt(P.max() / N)
    assert len(zus) == 16 and set(Xd.ravel().tolist()) == {0, 1}


def test_ziehung_mit_drei_zustaenden_hat_die_richtige_kanalmatrix():
    paar = frozenset({(0, 1)})
    o, v = W.baum_arrays([paar], 2)
    N = 60000
    Xd = W.ziehe_baumdaten(o, v, W.staerken_gleich(1, 2, 0.4), 3, N, BlockSplitMix64(9))[0]
    for a in range(3):
        sel = Xd[Xd[:, 0] == a][:, 1]
        ps = W.haelt_prob(0.4, 3)
        assert (sel == a).mean() == pytest.approx(ps, abs=0.015)
        for b in range(3):
            if b != a:
                assert (sel == b).mean() == pytest.approx((1 - ps) / 2, abs=0.015)


def test_ziehe_aus_verteilung_und_unabhaengig():
    P = W.verteilung_xor()
    Xd = W.ziehe_aus_verteilung(P, (2, 2, 2), 1, 4000, BlockSplitMix64(5))[0]
    assert ((Xd[:, 0] ^ Xd[:, 1]) == Xd[:, 2]).all()
    U = W.ziehe_unabhaengig((2, 4), 1, 20000, BlockSplitMix64(6))[0]
    assert set(U[:, 1].tolist()) == {0, 1, 2, 3} and U[:, 0].mean() == pytest.approx(0.5, abs=0.02)


def test_ziehung_ist_unabhaengig_von_der_paketgroesse():
    baeume = W.baumfolge("zufällig", 8, 10, 77)
    o, v = W.baum_arrays(baeume, 8)
    L = W.staerken_gleich(10, 8, 0.5)
    ganz = W.ziehe_baumdaten(o, v, L, 2, 30, BlockSplitMix64(1))
    teil = np.concatenate([W.ziehe_baumdaten(o[a:b], v[a:b], L[a:b], 2, 30, BlockSplitMix64(1), a * 30 * 8) for a, b in ((0, 3), (3, 4), (4, 10))])
    assert np.array_equal(ganz, teil)


def test_zufallsbaeume_der_welt_sind_gleichverteilt_bei_d_4_und_formen_sind_pfad_und_stern():
    assert W.baumfolge("Pfad", 8, 1, 0)[0] == frozenset((i, i + 1) for i in range(7))
    assert W.baumfolge("Stern", 8, 1, 0)[0] == frozenset((0, i) for i in range(1, 8))
    t = W.baumfolge("zufällig", 4, 3200, 5)
    from collections import Counter
    c = Counter(t)
    assert len(c) == 16 and max(abs(x - 200) for x in c.values()) < 4.5 * math.sqrt(200)


def test_staerken_strang_und_gemischt():
    L, plaetze = W.staerken_strang(500, 8, 0.8, 0.3, 4)
    assert ((L[:, 1:] == 0.3).sum(axis=1) == 1).all() and ((L[:, 1:] == 0.8).sum(axis=1) == 6).all() and (L[:, 0] == 0).all()
    assert set(plaetze.tolist()) == set(range(1, 8)) and (L[np.arange(500), plaetze] == 0.3).all()
    G = W.staerken_gemischt(2000, 8, 0.3, 0.9, 5)
    assert G[:, 1:].min() >= 0.3 and G[:, 1:].max() <= 0.9 and G[:, 1:].mean() == pytest.approx(0.6, abs=0.01)


# ---------------------------------------------------------------------------------------------------------------------- exakte Verzerrung

def test_exakte_verzerrung_der_mi_gegen_die_plumpe_aufzaehlung():
    for N in (2, 5, 10):
        assert X.erwartete_mi_2x2(N) == pytest.approx(X.erwartete_mi_2x2_aufzaehlung(N), abs=1e-12)
    assert X.erwartete_mi_2x2(1) == pytest.approx(0.0, abs=1e-15)              # eine Zeile: keine Abhängigkeit sichtbar


def test_verzerrung_verhaeltnisse_der_plan_tabelle():
    assert X.verzerrung_verhaeltnis_2x2(10) == pytest.approx(1.2992, abs=5e-5)
    assert X.verzerrung_verhaeltnis_2x2(25) == pytest.approx(1.0774, abs=5e-5)
    assert X.verzerrung_verhaeltnis_2x2(50) == pytest.approx(1.0332, abs=5e-5)
    assert X.verzerrung_verhaeltnis_2x2(100) == pytest.approx(1.0157, abs=5e-5)
    assert X.erwartete_mi_2x4(12) / X.erwartete_mi_2x2(12) == pytest.approx(3.189, abs=5e-4)   # nominal 3, Zeilen < Zellen


def test_exakte_wahrscheinlichkeit_kette_d3_n1_n2_und_gegen_simulation():
    lam = 0.6
    assert X.wahrscheinlichkeit_kette_d3(1, lam) == pytest.approx(1 / 3, abs=1e-12)
    q = Fraction(1, 5)
    muster = Fraction(0)
    for s1, s2 in itertools.product(itertools.product((0, 1), repeat=3), repeat=2):
        p1 = Fraction(1, 2) * (1 - q if s1[1] == s1[0] else q) * (1 - q if s1[2] == s1[1] else q)
        p2 = Fraction(1, 2) * (1 - q if s2[1] == s2[0] else q) * (1 - q if s2[2] == s2[1] else q)
        nc = frozenset(i for i in range(3) if s1[i] != s2[i])
        regel = (Fraction(0) if nc == frozenset({0, 2}) else Fraction(1, 2)) if len(nc) == 2 else Fraction(1, 3)
        muster += p1 * p2 * regel
    assert X.wahrscheinlichkeit_kette_d3(2, lam) == pytest.approx(float(muster), abs=1e-12) and float(muster) == pytest.approx(0.3525, abs=5e-5)
    kette = frozenset({(0, 1), (1, 2)})
    o, v = W.baum_arrays([kette] * 20000, 3)
    for N in (3, 6, 10):
        exakt = X.wahrscheinlichkeit_kette_d3(N, lam)
        Xd = W.ziehe_baumdaten(o, v, W.staerken_gleich(20000, 3, lam), 2, N, BlockSplitMix64(31337 + N))
        A = K.chow_liu_stapel(K.paar_mi(Xd, (2,) * 3), K.gleichstand_rauschen(20000, 3, BlockSplitMix64(N)))
        frei = (A.sum(axis=(1, 2)) == 4) & A[:, 0, 1] & A[:, 1, 2]
        assert frei.mean() == pytest.approx(exakt, abs=4 * math.sqrt(exakt * (1 - exakt) / 20000))
    assert X.wahrscheinlichkeit_kette_d3(1, lam) < X.wahrscheinlichkeit_kette_d3(2, lam) < X.wahrscheinlichkeit_kette_d3(10, lam) < 1.0


# ---------------------------------------------------------------------------------------------------------------------- Ring, XOR, nichtlinear

def test_xor_alle_paar_mi_null_aber_multi_information_ln_2():
    P = W.verteilung_xor()
    MI = W.paar_mi_exakt(P, (2, 2, 2))
    assert np.abs(MI).max() < 1e-12 and W.multi_information(P, (2, 2, 2)) == pytest.approx(math.log(2))
    for t in ({(0, 1), (0, 2)}, {(0, 1), (1, 2)}, {(0, 2), (1, 2)}):
        assert W.kl_baummodell(P, (2, 2, 2), frozenset(t)) == pytest.approx(math.log(2))


def test_ring_exakte_werte_und_gleich_gute_baeume():
    for n, anzahl in ((4, 4), (6, 6), (8, 8)):
        P = W.verteilung_ring(n, 0.5)
        assert P.sum() == pytest.approx(1.0)
        MI = W.paar_mi_exakt(P, (2,) * n)
        nachbar = [MI[i, (i + 1) % n] for i in range(n)]
        assert max(nachbar) - min(nachbar) < 1e-12 and nachbar[0] > max(MI[i, j] for i in range(n) for j in range(i + 1, n) if (j - i) % n not in (1, n - 1))
        w = {(i, j): round(float(MI[i, j]), 10) for i in range(n) for j in range(i + 1, n)}
        assert K.anzahl_max_baeume(w, n) == anzahl
    P4 = W.verteilung_ring(4, 0.5)
    MI4 = W.paar_mi_exakt(P4, (2,) * 4)
    best = K.kruskal_max({(i, j): round(float(MI4[i, j]), 10) for i in range(4) for j in range(i + 1, 4)}, 4)
    erfasst = 1 - W.kl_baummodell(P4, (2,) * 4, best) / W.multi_information(P4, (2,) * 4)
    assert 0.5 < erfasst < 1.0                                                   # ein Baum erfasst einen Teil, nicht alles, nicht nichts


def test_nichtlineare_welt_exakt_und_gezogen():
    P = W.verteilung_nichtlinear()
    ks = W.NICHTLINEAR_KS
    assert P.sum() == pytest.approx(1.0)
    MI = W.paar_mi_exakt(P, ks)
    hb = W.bernoulli_entropie(1 / 3)
    assert MI[0, 1] == pytest.approx(hb, abs=1e-12)                              # Y ist eine Funktion von X: I(X;Y) = H(Y) = Hb(1/3)
    assert MI[0, 1] > MI[0, 2] > MI[1, 2] > 0
    Xd = W.ziehe_nichtlinear(1, 3000, BlockSplitMix64(2))
    wert = W.werte_nichtlinear(Xd)[0]
    assert (wert[:, 1] == wert[:, 0] ** 2).all()
    assert abs(np.corrcoef(wert[:, 0], wert[:, 1])[0, 1]) < 0.05              # die Korrelation von X und Y ist (bis auf Stichprobenfehler) null
    assert W.randverteilungen(P, ks)[1] == pytest.approx([1 / 3, 2 / 3])
    assert W.entropie([0.5, 0.5]) == pytest.approx(math.log(2))
    assert kante(3, 1) == (1, 3)

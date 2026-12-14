"""Kern: MI aus Zählungen, Kruskal (eigenes Union-Find) gegen scipy, Prim-Stapel = Kruskal, Chow–Liu = Maximum-Likelihood-Baum durch Aufzählung aller Bäume (d = 4 und 5),
KL-Identität für alle Bäume, Zähler der gleich guten Bäume, G-Schwellen, Miller–Madow, Handwerte H2."""

import math

import numpy as np
import pytest
from conftest import H2_BAUM, H2_MI, H2_SPALTEN
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import chi2

import chl_core as K
import chl_world as W
from chl_block import BlockSplitMix64
from chl_pruefer import alle_baeume
from chl_rng import SplitMix64


def test_handwerte_h2_mi_und_baum():
    mi = K.mi_matrix_spalten(list(H2_SPALTEN))
    for e, v in H2_MI.items():
        assert mi[e] == pytest.approx(v, abs=1e-12)
    assert mi[(0, 1)] == pytest.approx(0.13081, abs=1e-5) and mi[(0, 2)] == pytest.approx(0.38040, abs=1e-5) and mi[(1, 2)] == pytest.approx(0.03382, abs=1e-5)
    assert K.kruskal_max(mi, 3) == H2_BAUM


def test_handwerte_h2_log_likelihood_der_drei_baeume():
    spalten = list(H2_SPALTEN)
    ll = {tuple(sorted(t)): K.baum_loglik(spalten, t) for t in alle_baeume(3)}
    assert ll[((0, 1), (0, 2))] == pytest.approx(-12.2932, abs=5e-5)
    assert ll[((0, 2), (1, 2))] == pytest.approx(-13.0691, abs=5e-5)      # MI13 + MI23
    assert ll[((0, 1), (1, 2))] == pytest.approx(-15.0658, abs=5e-5)      # MI12 + MI23, die kleinste Summe
    assert max(ll, key=ll.get) == tuple(sorted(H2_BAUM))


def test_kruskal_protokoll_zeigt_den_kreisschluss():
    mi = K.mi_matrix_spalten(list(H2_SPALTEN))
    p = K.kruskal_protokoll(mi, 3)
    assert [(e, ok) for e, _w, ok in p] == [((0, 2), True), ((0, 1), True), ((1, 2), False)]


def test_paar_mi_stapel_gleicht_der_einzelrechnung():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 3, size=(4, 40, 5)).astype(np.int8)
    X[:, :, 1] = np.where(rng.random((4, 40)) < 0.6, X[:, :, 0], X[:, :, 1])
    MI = K.paar_mi(X, (3,) * 5)
    for r in range(4):
        cols = [tuple(X[r, :, i].tolist()) for i in range(5)]
        ref = K.mi_matrix_spalten(cols)
        for (i, j), v in ref.items():
            assert MI[r, i, j] == pytest.approx(v, abs=1e-12) and MI[r, j, i] == pytest.approx(MI[r, i, j], abs=1e-14)
        assert np.all(np.diag(MI[r]) == 0) and MI[r].min() >= -1e-15


def test_mi_ist_null_bei_konstanter_spalte_und_bei_unabhaengigkeit_in_der_vollstaendigen_tafel():
    assert K.mi_spalten((0, 0, 0, 0), (0, 1, 0, 1)) == 0.0
    a, b = (0, 0, 1, 1), (0, 1, 0, 1)                       # alle vier Paare je einmal: exakt unabhängig
    assert K.mi_spalten(a, b) == pytest.approx(0.0, abs=1e-15)
    assert K.mi_spalten(a, a) == pytest.approx(math.log(2))


def test_kruskal_max_gleicht_scipy_auf_zufaelligen_gewichten():
    rng = np.random.default_rng(5)
    for _ in range(60):
        d = int(rng.integers(3, 9))
        w = {(i, j): float(rng.random()) for i in range(d) for j in range(i + 1, d)}
        C = np.zeros((d, d))
        big = max(w.values()) + 1.0
        for (i, j), v in w.items():
            C[i, j] = big - v
        t = minimum_spanning_tree(C).tocoo()
        assert K.kruskal_max(w, d) == frozenset((min(a, b), max(a, b)) for a, b in zip(t.row.tolist(), t.col.tolist()))


def test_prim_stapel_gleicht_kruskal_auf_gestoerten_gewichten():
    rng = np.random.default_rng(8)
    R, d = 40, 7
    Wm = rng.random((R, d, d))
    Wm = (Wm + Wm.transpose(0, 2, 1)) / 2
    A = K.mst_stapel(Wm)
    for r in range(R):
        assert K.kanten_aus_adjazenz(A[r]) == K.kruskal_max(K.gewichte_dict(Wm[r]), d)
        assert A[r].sum() == 2 * (d - 1) and (A[r] == A[r].T).all()


def test_sabotage_ein_minimum_spannbaum_faellt_in_der_likelihood_pruefung_durch():
    rng = SplitMix64(3)
    d, N = 4, 40
    cols = [tuple(rng.below(2) for _ in range(N)) for _ in range(d)]
    cols = [cols[0]] + [tuple(cols[i - 1][t] if rng.random() < 0.7 else cols[i][t] for t in range(N)) for i in range(1, d)]
    mi = K.mi_matrix_spalten(cols)
    bester = K.kruskal_max(mi, d)
    schlechtester = K.kruskal_max({e: -v for e, v in mi.items()}, d)        # absichtlich falsch: Minimum-Spannbaum
    assert bester != schlechtester
    assert K.baum_loglik(cols, bester) > K.baum_loglik(cols, schlechtester)


@pytest.mark.parametrize("d,N,wiederholungen", [(4, 30, 12), (5, 40, 8)])
def test_chow_liu_ist_der_maximum_likelihood_baum_durch_aufzaehlung(d, N, wiederholungen):
    rng = SplitMix64(99 + d)
    baeume = alle_baeume(d)
    assert len(baeume) == d ** (d - 2)
    eindeutig = 0
    for _ in range(wiederholungen):
        cols = [tuple(rng.below(2) for _ in range(N)) for _ in range(d)]
        cols = [cols[0]] + [tuple(cols[i - 1][t] if rng.random() < 0.6 else cols[i][t] for t in range(N)) for i in range(1, d)]
        mi = K.mi_matrix_spalten(cols)
        ll = {t: K.baum_loglik(cols, t) for t in baeume}
        top = max(ll.values())
        sieger = [t for t, v in ll.items() if v > top - 1e-9]
        h = sum(K.entropie_spalte(c) for c in cols)
        for t in baeume:       # Identität LL = N (Summe MI - Summe H) für jeden Baum
            assert ll[t] == pytest.approx(N * (sum(mi[e] for e in t) - h), abs=1e-8)
        if len(sieger) == 1:
            eindeutig += 1
            assert K.kruskal_max(mi, d) == sieger[0]
        else:
            assert K.kruskal_max(mi, d) in sieger
    assert eindeutig >= wiederholungen - 2


def test_kl_identitaet_fuer_alle_baeume_bei_d_4_und_xor_ring():
    for P, ks in ((W.verteilung_ring(4, 0.5), (2,) * 4), (W.verteilung_baum(frozenset({(0, 1), (1, 2), (1, 3)}), 0.6, 2, 4), (2,) * 4)):
        MI = W.paar_mi_exakt(P, ks)
        itot = W.multi_information(P, ks)
        for t in alle_baeume(4):
            assert W.kl_baummodell(P, ks, t) == pytest.approx(itot - sum(MI[a, b] for a, b in t), abs=1e-10)
    assert W.kl_baummodell(W.verteilung_baum(frozenset({(0, 1), (1, 2), (1, 3)}), 0.6, 2, 4), (2,) * 4, frozenset({(0, 1), (1, 2), (1, 3)})) == pytest.approx(0.0, abs=1e-12)


def test_zaehler_der_gleich_guten_baeume():
    # Ring aus 4 Bits: vier gleich starke Nachbarkanten, zwei kleinere Diagonalen -> 4 Bäume (je eine Ringkante weglassen)
    MI4 = W.paar_mi_exakt(W.verteilung_ring(4, 0.5), (2,) * 4)
    w4 = {(i, j): round(float(MI4[i, j]), 10) for i in range(4) for j in range(i + 1, 4)}
    assert K.anzahl_max_baeume(w4, 4) == 4
    MI6 = W.paar_mi_exakt(W.verteilung_ring(6, 0.5), (2,) * 6)
    w6 = {(i, j): round(float(MI6[i, j]), 10) for i in range(6) for j in range(i + 1, 6)}
    assert K.anzahl_max_baeume(w6, 6) == 6
    xor = {(0, 1): 0.0, (0, 2): 0.0, (1, 2): 0.0}
    assert K.anzahl_max_baeume(xor, 3) == 3                  # Kirchhoff: das Dreieck hat 3 Spannbäume
    assert K.anzahl_max_baeume({(0, 1): 2.0, (0, 2): 1.0, (1, 2): 0.5}, 3) == 1
    # Gegenprobe durch Aufzählung auf einem Fall mit zwei Gewichtsklassen
    w = {(0, 1): 1.0, (0, 2): 1.0, (0, 3): 0.5, (1, 2): 1.0, (1, 3): 0.5, (2, 3): 0.5}
    summen = {t: sum(w[e] for e in t) for t in alle_baeume(4)}
    assert K.anzahl_max_baeume(w, 4) == sum(1 for v in summen.values() if v > max(summen.values()) - 1e-9)


def test_ganzzahlige_determinante_gegen_numpy_und_cayley():
    rng = np.random.default_rng(2)
    for _ in range(30):
        n = int(rng.integers(1, 7))
        a = rng.integers(-5, 6, size=(n, n))
        assert K._det_ganzzahlig(a.tolist()) == round(np.linalg.det(a))
    assert K._det_ganzzahlig([]) == 1 and K._det_ganzzahlig([[0, 1], [1, 0]]) == -1 and K._det_ganzzahlig([[0, 0], [0, 5]]) == 0
    for n in range(2, 11):                                   # Satz von Kirchhoff: das Laplace-Minor des vollständigen Graphen zählt n^(n-2) Bäume (Cayley)
        L = [[n - 1 if i == j else -1 for j in range(n)] for i in range(n)]
        assert K._det_ganzzahlig([z[1:] for z in L[1:]]) == n ** (n - 2)
    w = {(i, j): 1.0 for i in range(10) for j in range(i + 1, 10)}
    assert K.anzahl_max_baeume(w, 10) == 10 ** 8


def test_g_schwellen_gegen_scipy_und_die_bekannten_werte():
    assert K.g_schwelle(1, 0.05) == pytest.approx(3.841, abs=5e-4)
    assert K.g_schwelle(1, 0.05 / 7) == pytest.approx(7.237, abs=5e-4)
    assert K.g_schwelle(1, 0.05 / 28) == pytest.approx(9.758, abs=5e-4)
    for fg in (1, 2, 4, 9):
        assert K.g_schwelle(fg, 0.01) == pytest.approx(chi2.ppf(0.99, fg))
    # chi²_1 hängt mit der Normalverteilung zusammen: P(chi²_1 > x) = erfc(sqrt(x/2))
    assert math.erfc(math.sqrt(K.g_schwelle(1, 0.05) / 2)) == pytest.approx(0.05, abs=1e-9)


def test_miller_madow_abzug_und_freiheitsgrade():
    ks = (2, 4, 3)
    ab = K.miller_madow_abzug(ks, 100)
    assert ab[0, 1] == pytest.approx(1 * 3 / 200) and ab[1, 2] == pytest.approx(3 * 2 / 200) and ab[0, 0] == pytest.approx(1 / 200)
    assert K.freiheitsgrade(ks)[0, 1] == 3 and K.freiheitsgrade(ks)[1, 2] == 6
    assert K.alpha_der_korrektur("Bonferroni über 7 Kanten", 8) == pytest.approx(0.05 / 7)
    assert K.alpha_der_korrektur("Bonferroni über 28 Paare", 8) == pytest.approx(0.05 / 28)
    assert K.alpha_der_korrektur("keine", 8) is None and K.alpha_der_korrektur("Miller–Madow", 8) is None


def test_ueberlebende_kanten_zweige_unterscheiden_sich_auf_einer_instanz():
    """Zweig-Test: jede Filtervariante weicht auf mindestens einer Instanz von jeder anderen ab."""
    N, d = 60, 8
    ks = (2,) * d
    blk = BlockSplitMix64(31)
    X = W.ziehe_unabhaengig(ks, 300, N, blk)
    MI = K.paar_mi(X, ks)
    A = K.chow_liu_stapel(MI, K.gleichstand_rauschen(300, d, BlockSplitMix64(32)))
    erg = {f: K.ueberlebende_kanten(A, MI, N, ks, f).sum(axis=(1, 2)) // 2 for f in K.KORREKTUREN}
    assert (erg["keine"] == 7).all()
    namen = list(K.KORREKTUREN)
    for i in range(len(namen)):
        for j in range(i + 1, len(namen)):
            assert (erg[namen[i]] != erg[namen[j]]).any(), (namen[i], namen[j])
    assert (erg["p = 0,05"] >= erg["Bonferroni über 7 Kanten"]).all() and (erg["Bonferroni über 7 Kanten"] >= erg["Bonferroni über 28 Paare"]).all()


def test_pearson_betrag_konstante_spalte_hat_korrelation_0_ohne_nan():
    X = np.zeros((1, 10, 3))
    X[0, :, 0] = np.arange(10)
    X[0, :, 1] = 2.0 * np.arange(10) + 1
    r = K.pearson_betrag(X)[0]
    assert r[0, 1] == pytest.approx(1.0) and r[0, 2] == 0.0 and not np.isnan(r).any()

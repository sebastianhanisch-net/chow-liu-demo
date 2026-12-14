"""Messzellen: Wiederholbarkeit, Unabhängigkeit von der Paketgröße, Zählungen in sich stimmig, AUC gegen Mann-Whitney (scipy), Randfälle (N = 1, d = 2, konstante Spalte, k = 1, λ = 0 und 1)."""

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

import chl_core as K
import chl_messung as M
import chl_world as W
from chl_block import BlockSplitMix64


def _s(*k):
    return M.seeds_der_zelle(2026, *k)


def test_seeds_je_zweck_sind_verschieden_und_stabil():
    s = _s(1, 2)
    assert len(set(s.values())) == 4 and s == _s(1, 2) and s != _s(1, 3)


def test_zelle_gleich_ist_wiederholbar_und_unabhaengig_von_der_paketgroesse(monkeypatch):
    a = M.zelle_gleich("zufällig", 0.5, 60, 120, _s(1))
    assert a == M.zelle_gleich("zufällig", 0.5, 60, 120, _s(1))
    monkeypatch.setattr(M, "MAX_ELEMENTE", 60 * 8 * 7)     # 7 Versuche je Paket statt aller auf einmal
    assert M.zelle_gleich("zufällig", 0.5, 60, 120, _s(1)) == a
    assert a["R"] == 120 and a["richtig"] + a["fehl"] == 120 and 0 <= a["ein_kante"] <= a["fehl"]


def test_zelle_gleich_bei_starken_kanten_mit_vielen_zeilen_und_bei_wenigen():
    assert M.zelle_gleich("zufällig", 0.6, 1600, 100, _s(2))["richtig"] == 100
    schwach = M.zelle_gleich("zufällig", 0.6, 25, 200, _s(3))
    assert 0 < schwach["richtig"] < 100                         # bei 25 Zeilen ist der Baum noch nicht sicher (Tabelle: 0,17)


def test_zelle_strang_die_fehlende_kante_ist_die_schwache_und_ein_kanten_fehler():
    z = M.zelle_strang(0.3, 0.8, 200, 300, _s(4))
    assert z["fehlt_schwache"] <= z["fehl"] and z["fehl"] > 0
    assert z["fehlt_schwache"] >= 0.9 * z["fehl"] and z["ein_kante"] == z["fehl"]
    ohne = M.zelle_strang(0.8, 0.8, 50, 300, _s(5))
    assert ohne["fehlt_schwache"] < 0.4 * ohne["fehl"]          # ohne schwächere Kante ist keine besonders gefährdet (1/7 ≈ 0,14 bei gleich gefährdeten)


def test_auc_gegen_mann_whitney_mit_gleichstaenden():
    rng = np.random.default_rng(3)
    wert = np.round(rng.random(80), 1)                             # viele Gleichstände
    erfolg = rng.random(80) < 0.6 + 0.3 * (wert > 0.5) - 0.3
    u = mannwhitneyu(wert[erfolg], wert[~erfolg], method="asymptotic").statistic
    assert M.auc(erfolg, wert) == pytest.approx(u / (erfolg.sum() * (~erfolg).sum()), abs=1e-12)
    assert np.isnan(M.auc(np.ones(5, bool), np.arange(5)))
    assert M.auc(np.array([True, False]), np.array([2.0, 1.0])) == 1.0


def test_bootstrap_standardfehler_sind_klein_positiv_und_wiederholbar():
    rng = np.random.default_rng(1)
    erfolg = rng.random(400) < 0.7
    a, b = rng.random(400), rng.random(400) + 0.2 * erfolg
    r1 = M.bootstrap_auc(erfolg, a, b, 50, 9)
    assert r1 == M.bootstrap_auc(erfolg, a, b, 50, 9)
    assert 0 < r1["se_a"] < 0.1 and 0 < r1["se_b"] < 0.1 and 0 < r1["se_diff"] < 0.1


def test_zelle_gemischt_zaehlungen_und_auc_bereiche():
    z = M.zelle_gemischt(100, 400, _s(6), wiederholungen=30)
    assert z["richtig"] + z["fehl"] == 400 and z["fehlt_schwaechste"] <= z["fehl"] and z["fehlt_engste"] <= z["fehl"]
    assert 0.5 < z["auc_lam_min"] < 1.0 and 0.5 < z["auc_abstand"] < 1.0


def test_zelle_rauschen_unabhaengige_welt_und_baumwelt():
    u = M.zelle_rauschen("unabh2", 100, 200, _s(7))
    assert u["R"] == 200 and "richtig" not in u
    for f in (*M.E3_FILTER, "Miller–Madow"):
        assert 0 <= u[f]["mind1"] <= 200 and u[f]["mind1"] <= u[f]["summe"] <= 7 * 200
    assert u["Bonferroni über 28 Paare"]["summe"] <= u["Bonferroni über 7 Kanten"]["summe"] <= u["p = 0,05"]["summe"] <= 7 * 200
    assert u["grad"]["2"]["summe"] == 200 * 14 and u["grad"]["2"]["variablen"] == 8              # Gradsumme eines Baums über 8 Variablen: 2·7
    b = M.zelle_rauschen("baum2_06", 400, 100, _s(8))
    assert b["richtig"] == 100 and b["richtig_mm"] == 100 and b["alle_wahren_im_baum"] == 100
    assert all(b["wald_genau"][f] == 100 for f in M.E3_FILTER)
    w = M.zelle_rauschen("wald", 200, 100, _s(9))
    assert w["wahr_kanten"] == 6 and w["alle_wahren_im_baum"] <= 100


def test_zelle_rauschen_gemischte_zustandszahlen_geben_dem_vierer_mehr_grad():
    z = M.zelle_rauschen("unabhmix", 200, 400, _s(10))
    g4 = z["grad"]["4"]["summe"] / z["grad"]["4"]["variablen"] / 400
    g2 = z["grad"]["2"]["summe"] / z["grad"]["2"]["variablen"] / 400
    assert g4 > 2.5 > 1.75 > g2 and z["grad"]["4"]["summe_mm"] < z["grad"]["4"]["summe"]


def test_zelle_gewicht_binaer_und_nichtlinear():
    b = M.zelle_gewicht("binär", 0.8, 200, 200, _s(11))
    assert b["richtig_mi"] == 200 and b["verschieden"] <= 5
    n = M.zelle_gewicht("nichtlinear", 0.0, 300, 300, _s(12))
    assert n["richtig_mi"] == 300 and 0.25 * 300 < n["richtig_korr"] < 0.65 * 300 and n["verschieden"] > 100
    with pytest.raises(ValueError):
        M.zelle_gewicht("unsinn", 0.0, 10, 5, _s(13))


# ---------------------------------------------------------------------------------------------------------------------- Randfälle

def test_n_gleich_1_alle_mi_null_und_der_baum_ist_trotzdem_ein_baum():
    X = W.ziehe_unabhaengig((2,) * 8, 30, 1, BlockSplitMix64(1))
    MI = K.paar_mi(X, (2,) * 8)
    assert np.abs(MI).max() == 0.0
    A = K.chow_liu_stapel(MI, K.gleichstand_rauschen(30, 8, BlockSplitMix64(2)))
    assert (A.sum(axis=(1, 2)) == 14).all()
    assert len({K.kanten_aus_adjazenz(A[r]) for r in range(30)}) > 20          # Gleichstände werden zufällig aufgelöst, nicht immer gleich


def test_d_gleich_2_hat_genau_eine_kante():
    X = W.ziehe_unabhaengig((2, 2), 5, 50, BlockSplitMix64(3))
    A = K.chow_liu_stapel(K.paar_mi(X, (2, 2)), K.gleichstand_rauschen(5, 2, BlockSplitMix64(4)))
    assert all(K.kanten_aus_adjazenz(A[r]) == frozenset({(0, 1)}) for r in range(5))


def test_konstante_spalte_gibt_mi_null_ohne_nan_und_k_gleich_1():
    X = np.zeros((2, 40, 3), dtype=np.int8)
    X[:, :, 1] = np.arange(40) % 2
    MI = K.paar_mi(X, (1, 2, 1))
    assert not np.isnan(MI).any() and np.abs(MI).max() == 0.0
    Xk = W.ziehe_unabhaengig((1, 2), 1, 20, BlockSplitMix64(3))
    assert (Xk[:, :, 0] == 0).all()
    assert K.alpha_der_korrektur("p = 0,05", 8) == 0.05 and np.isinf(K.schwellen_matrix((1, 2), 0.05)[0, 1])      # k = 1: keine Freiheitsgrade, nie überlebend


def test_lambda_0_ist_rauschen_und_lambda_1_gibt_gleiche_spalten():
    o, v = W.baum_arrays([frozenset((i, i + 1) for i in range(7))] * 3, 8)
    X1 = W.ziehe_baumdaten(o, v, W.staerken_gleich(3, 8, 1.0), 2, 100, BlockSplitMix64(1))
    assert (X1 == X1[:, :, :1]).all()
    X0 = W.ziehe_baumdaten(o, v, W.staerken_gleich(3, 8, 0.0), 2, 4000, BlockSplitMix64(1))
    assert K.paar_mi(X0, (2,) * 8).max() < 0.01
    z = M.zelle_gleich("zufällig", 1.0, 100, 50, _s(14))
    assert z["richtig"] + z["fehl"] == 50 and z["richtig"] < 5                  # alle MI gleich: der Baum ist ein Zufallsbaum

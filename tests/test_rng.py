"""Zufallsquelle chl_rng (Kopie der Vorlage) und chl_block (Blockfassung): Vorlagentreue, Referenzfolge, Block = Folge, Unabhängigkeit von der Blockgröße."""

import hashlib
from pathlib import Path

import numpy as np

import chl_rng as R
from chl_block import GAMMA, BlockSplitMix64, mix_seed

# SHA-256 der ersten 83 Zeilen von chl_rng.py (= die Vorlage tools/templates/rng_splitmix64_exact.py der Website, byte-gleich; Zeilenenden normalisiert).
VORLAGE_ZEILEN = 83
VORLAGE_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def test_vorlage_ist_unveraendert():
    text = Path(R.__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    kopf = b"\n".join(text[:VORLAGE_ZEILEN]) + b"\n"
    assert hashlib.sha256(kopf).hexdigest() == VORLAGE_SHA256


def test_referenzfolge_seed_0():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_block_gleicht_der_skalaren_folge_ueber_mehr_als_10000_werte_und_blockgrenzen():
    seed = 20260101
    r = R.SplitMix64(seed)
    ref = np.array([r.next_u64() for _ in range(10500)], dtype=np.uint64)
    b = BlockSplitMix64(seed)
    assert np.array_equal(b.abschnitt(0, 10500), ref)
    assert np.array_equal(b.abschnitt(4999, 1500), ref[4999:6499])       # beginnt mitten in der Folge, überquert die Grenze 5000 und 6000
    assert np.array_equal(b.abschnitt(10499, 1), ref[10499:10500])


def test_zustandsbehaftete_aufrufe_setzen_die_folge_fort_und_unabhaengig_von_der_stueckelung():
    seed = 7
    ref = BlockSplitMix64(seed).abschnitt(0, 3000)
    b = BlockSplitMix64(seed)
    teile = [b.u64(k) for k in (1, 999, 2, 1000, 998)]
    assert np.array_equal(np.concatenate(teile), ref)
    assert BlockSplitMix64(seed).abschnitt(0, 0).size == 0
    assert b._gelesen() == 3000 and b.state == (seed + 3000 * GAMMA) % (1 << 64)


def test_gleichverteilt_liegt_in_0_bis_1_und_gleicht_random_der_vorlage():
    seed = 5
    r = R.SplitMix64(seed)
    ref = np.array([r.random() for _ in range(300)])
    u = BlockSplitMix64(seed).gleichverteilt(0, 300)
    assert np.array_equal(u, ref) and u.min() >= 0.0 and u.max() < 1.0


def test_mix_seed_ist_stabil_und_unterscheidet_Reihenfolge_und_Werte():
    assert mix_seed(1, 2, 3) == mix_seed(1, 2, 3)
    assert len({mix_seed(1, 2), mix_seed(2, 1), mix_seed(1, 3), mix_seed(1, 2, 0)}) == 4

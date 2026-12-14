"""Zufallszahlen in Blöcken: SplitMix64 vektorisiert (numpy, uint64), dieselbe Folge wie `chl_rng.SplitMix64`.

`chl_rng.py` ist die unveränderte Vorlage (Kopier-Test); sie liefert eine Zahl je Aufruf. Eine Messzelle braucht aber Millionen Zahlen
(Versuche × Zeilen × Variablen). SplitMix64 ist ein Zähler: das i-te Ergebnis ist eine feste Mischfunktion von `Zustand + i·γ`, also lässt sich jeder
Abschnitt der Folge ohne Schleife und ohne die davor liegenden Werte rechnen. Das macht die Ergebnisse unabhängig davon, wie die Versuche zu Paketen
zusammengefasst werden (Versuch r liest immer dieselben Folgenplätze).
`tests/test_block.py` prüft, dass jeder Abschnitt gleich der Folge der Vorlage ist (mehr als 10.000 Werte, auch über Blockgrenzen)."""

import numpy as np

from chl_rng import MASK, SplitMix64

GAMMA = 0x9E3779B97F4A7C15
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_G = np.uint64(GAMMA)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
TWO53 = float(1 << 53)


def mix_seed(*teile: int) -> int:
    """Aus ganzen Zahlen (Messreihe, Tabelle, Zelle, Zweck) einen Zufalls-Seed bilden; ohne `hash()`, auf jeder Plattform gleich."""
    s = 0x243F6A8885A308D3
    for t in teile:
        s = SplitMix64((s + (int(t) & MASK) * 0xD6E8FEB86659FD93 + 0x1234567) & MASK).next_u64()
    return s


class BlockSplitMix64:
    """Wie `SplitMix64`, aber in Blöcken. `abschnitt(start, k)` gibt die Folgenplätze start .. start+k-1 (ab 0 gezählt) als Array, ohne den Zustand zu ändern;
    `u64(k)`, `random(k)` und `below(k, n)` geben die nächsten k Werte und rücken den Zustand weiter."""

    def __init__(self, seed: int):
        self.seed = seed & MASK
        self.state = self.seed

    @classmethod
    def aus(cls, rng: SplitMix64) -> "BlockSplitMix64":
        """Setzt dort fort, wo die skalare Vorlage steht."""
        return cls(rng.state)

    def abschnitt(self, start: int, k: int) -> np.ndarray:
        """Die uint64-Werte an den Folgenplätzen start .. start+k-1, gezählt ab dem Seed (Platz 0 ist der erste Wert von `SplitMix64(seed)`)."""
        k = int(k)
        if k <= 0:
            return np.zeros(0, dtype=np.uint64)
        idx = np.arange(int(start) + 1, int(start) + k + 1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = np.uint64(self.seed) + idx * _G
            z = (z ^ (z >> _S30)) * _M1
            z = (z ^ (z >> _S27)) * _M2
            z = z ^ (z >> _S31)
        return z

    def gleichverteilt(self, start: int, k: int) -> np.ndarray:
        """Gleichverteilte Zahlen in [0, 1) mit 53 Bit an den Folgenplätzen start .. start+k-1 (wie `SplitMix64.random`)."""
        return (self.abschnitt(start, k) >> _S11).astype(np.float64) / TWO53

    def u64(self, k: int) -> np.ndarray:
        k = int(k)
        z = self.abschnitt(self._gelesen(), k)
        self.state = (self.state + k * GAMMA) & MASK
        return z

    def _gelesen(self) -> int:
        """Wie viele Werte seit dem Seed schon vergeben sind (der Zustand läuft in Schritten von γ)."""
        return ((self.state - self.seed) & MASK) * pow(GAMMA, -1, 1 << 64) % (1 << 64)

    def random(self, k: int) -> np.ndarray:
        return (self.u64(k) >> _S11).astype(np.float64) / TWO53

    def below(self, k: int, n: int) -> np.ndarray:
        return self.u64(k) % np.uint64(n)

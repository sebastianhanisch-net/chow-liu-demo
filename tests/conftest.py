"""Gemeinsame Fixtures: die Handbeispiele (DEMO-PLAYBOOK §1b), an denen jede Einheit von Hand geprüft wird.

H1 (Prüfer-Code, Herkunft: A1): Code (3, 3, 4, 4) mit Knoten 1..6 ist der Baum mit den Kanten 1–3, 2–3, 3–4, 4–5, 4–6 (hier 0-basiert: Code (2, 2, 3, 3)).
H2 (Chow–Liu, dieser Ordner): drei erfundene Spalten mit 8 Zeilen; MI12 = 0,13081, MI13 = 0,38040, MI23 = 0,03382 nat; Chow–Liu-Baum {X1–X2, X1–X3}."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

H1_CODE = (2, 2, 3, 3)
H1_N = 6
H1_KANTEN = frozenset({(0, 2), (1, 2), (2, 3), (3, 4), (3, 5)})

H2_SPALTEN = ((0, 0, 0, 0, 1, 1, 1, 1), (0, 0, 0, 1, 1, 1, 1, 0), (0, 0, 0, 0, 0, 1, 1, 1))
H2_MI = {(0, 1): 3 / 4 * math.log(1.5) + 1 / 4 * math.log(0.5),
         (0, 2): 1 / 2 * math.log(8 / 5) + 1 / 8 * math.log(2 / 5) + 3 / 8 * math.log(2),
         (1, 2): 3 / 8 * math.log(6 / 5) + 1 / 4 * math.log(4 / 5) + 1 / 4 * math.log(4 / 3) + 1 / 8 * math.log(2 / 3)}
H2_BAUM = frozenset({(0, 1), (0, 2)})


@pytest.fixture
def h2():
    return H2_SPALTEN

"""Eingefrorene Messtabellen: lädt `chl_eingefroren.json` (erzeugt von `tools/chl_make_tables.py`, Messreihe 200412).

Die Datei enthält Zählungen (ganze Zahlen) je Zelle; Anteile, Standardfehler und Mittel entstehen hier daraus, damit jede Zahl in README und App nachgerechnet werden kann
(tests/test_claims.py). Einheit überall: Versuche (ein Versuch = ein neuer Datensatz)."""

import json
import math
from functools import lru_cache
from pathlib import Path

DATEI = Path(__file__).resolve().parent / "chl_eingefroren.json"


@lru_cache(maxsize=1)
def lade():
    return json.loads(DATEI.read_text(encoding="utf-8"))


def anteil(k: int, n: int) -> float:
    return k / n if n else float("nan")


def se(k: int, n: int) -> float:
    """Standardfehler eines Anteils k/n."""
    p = k / n
    return math.sqrt(p * (1 - p) / n)


def e1_zelle(form: str, lam: float, n: int) -> dict:
    for z in lade()["e1"]:
        if z["form"] == form and z["lam"] == lam and z["N"] == n:
            return z
    raise KeyError((form, lam, n))


def e1_kurve(form: str, lam: float) -> list:
    """Zellen aller Zeilenzahlen N einer Form und Stärke, nach N sortiert."""
    return sorted((z for z in lade()["e1"] if z["form"] == form and z["lam"] == lam), key=lambda z: z["N"])


def e2_strang_zelle(lam_w: float, n: int) -> dict:
    for z in lade()["e2_strang"]:
        if z["lam_w"] == lam_w and z["N"] == n:
            return z
    raise KeyError((lam_w, n))


def e2_gemischt_zelle(n: int) -> dict:
    for z in lade()["e2_gemischt"]:
        if z["N"] == n:
            return z
    raise KeyError(n)


def e3_zelle(welt: str, n: int) -> dict:
    for z in lade()["e3"]:
        if z["welt"] == welt and z["N"] == n:
            return z
    raise KeyError((welt, n))


def e5_binaer_zelle(lam: float, n: int) -> dict:
    for z in lade()["e5_binaer"]:
        if z["lam"] == lam and z["N"] == n:
            return z
    raise KeyError((lam, n))


def e5_nichtlinear_zelle(n: int) -> dict:
    for z in lade()["e5_nichtlinear"]:
        if z["N"] == n:
            return z
    raise KeyError(n)

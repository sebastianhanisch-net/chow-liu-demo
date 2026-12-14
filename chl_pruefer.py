"""Prüfer-Code (englisch Prüfer sequence): jede Folge aus n-2 Knotennummern ist genau ein beschrifteter Baum mit n Knoten. Eigene Kopie für die Wahrheit der Welt.

Knoten heißen hier 0 .. n-1 (die Literatur und `tests/conftest.py` zählen ab 1; der Handwerttest verschiebt um 1). Kante = (kleinerer, größerer Knoten).
Gleichverteilt über alle n^(n-2) beschrifteten Bäume wird, indem man die n-2 Einträge gleichverteilt zieht (Zufall nur über den übergebenen Generator).
Der Decoder ist die Definition: Schritt i verbindet den kleinsten Knoten, der noch nicht entfernt ist und im Rest des Codes nicht mehr vorkommt, mit code[i]."""

from itertools import product


def kante(a: int, b: int) -> tuple:
    return (a, b) if a < b else (b, a)


def decode_pruefer(code, n: int) -> frozenset:
    """Prüfer-Code (Länge n-2, Einträge 0 .. n-1) -> Kantenmenge des Baums (n-1 Kanten)."""
    code = list(code)
    if n < 2:
        return frozenset()
    if n == 2:
        return frozenset({(0, 1)})
    if len(code) != n - 2 or any(not 0 <= v < n for v in code):
        raise ValueError("kein gültiger Prüfer-Code")
    grad = [1] * n
    for v in code:
        grad[v] += 1
    kanten = []
    for v in code:
        blatt = min(i for i in range(n) if grad[i] == 1)
        kanten.append(kante(blatt, v))
        grad[blatt] = 0
        grad[v] -= 1
    rest = [i for i in range(n) if grad[i] == 1]
    kanten.append(kante(rest[0], rest[1]))
    return frozenset(kanten)


def encode_pruefer(kanten, n: int) -> tuple:
    """Kantenmenge eines Baums -> Prüfer-Code (kleinstes Blatt zuerst entfernen, seinen Nachbarn notieren)."""
    nachbarn = {i: set() for i in range(n)}
    for a, b in kanten:
        nachbarn[a].add(b)
        nachbarn[b].add(a)
    code = []
    for _ in range(n - 2):
        blatt = min(i for i in range(n) if len(nachbarn[i]) == 1)
        (nb,) = tuple(nachbarn[blatt])
        code.append(nb)
        nachbarn[nb].discard(blatt)
        nachbarn[blatt].clear()
    return tuple(code)


def alle_baeume(n: int) -> list:
    """Alle n^(n-2) beschrifteten Bäume (als Kantenmengen), durch Aufzählung aller Prüfer-Codes."""
    if n < 3:
        return [decode_pruefer((), n)]
    return [decode_pruefer(c, n) for c in product(range(n), repeat=n - 2)]


def zufallsbaum(rng, n: int) -> frozenset:
    """Ein gleichverteilt gezogener beschrifteter Baum: n-2 Würfe `rng.below(n)`, dann dekodieren."""
    return decode_pruefer([rng.below(n) for _ in range(n - 2)], n)


def ist_baum(kanten, n: int) -> bool:
    """Unabhängiger Prüfer (Union-Find): n-1 Kanten, kein Kreis, alle Knoten 0 .. n-1."""
    eltern = list(range(n))

    def wurzel(x):
        while eltern[x] != x:
            eltern[x] = eltern[eltern[x]]
            x = eltern[x]
        return x

    kanten = list(kanten)
    if len(kanten) != n - 1:
        return False
    for a, b in kanten:
        if not (0 <= a < n and 0 <= b < n) or a == b:
            return False
        ra, rb = wurzel(a), wurzel(b)
        if ra == rb:
            return False
        eltern[ra] = rb
    return True


def wurzeln(kanten, n: int, wurzel: int = 0):
    """Breitensuche ab `wurzel`: (Knoten in Besuchsreihenfolge, Vater je Knoten, Tiefe je Knoten); Knoten ohne Verbindung fehlen in der Reihenfolge."""
    nachbarn = {i: [] for i in range(n)}
    for a, b in sorted(kanten):
        nachbarn[a].append(b)
        nachbarn[b].append(a)
    reihenfolge, vater, tiefe = [wurzel], {wurzel: None}, {wurzel: 0}
    for x in reihenfolge:
        for y in nachbarn[x]:
            if y not in vater:
                vater[y] = x
                tiefe[y] = tiefe[x] + 1
                reihenfolge.append(y)
    return reihenfolge, vater, tiefe

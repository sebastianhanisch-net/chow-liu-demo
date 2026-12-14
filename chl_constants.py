"""Konstanten: Regler-Grenzen und Raster, feste Annahmen, Farben und Presets.

Alle Welten sind erfunden. d = 8 Variablen in allen Zellen mit Baumwelt (Variablen X1 bis X8, im Code 0 bis 7).
Raster der Regler = Raster der eingefrorenen Tabellen (`chl_eingefroren.json`, erzeugt von `tools/chl_make_tables.py`); ein Regler außerhalb des Rasters gibt es nicht.
Rechenaufwand der Live-Teile (am Maximum der Regler): ein Datensatz mit N = 3200 Zeilen, d = 8: O(N·d·k)-Ziehung, MI aller 28 Paare O(N·(d·k)²); „100 weitere Datensätze“
bei N = 3200: 100 solche Pakete (eine Rechnung von unter einer Sekunde lokal)."""

D = 8
SEED_MAX, DEFAULT_SEED = 999999, 35

# ---- Experiment 1: Wie viele Zeilen braucht der Baum?
FORMEN = ("zufällig", "Pfad", "Stern")
LAMS = (0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99)
NS = (25, 50, 100, 200, 400, 800, 1600, 3200)
R_E1 = 2000

# ---- Experiment 2: Welche Kante entscheidet?
E2_LAM_W = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
E2_NS = (50, 100, 200, 400)
E2_GEMISCHT_NS = (50, 100, 200, 400, 800)
E2_REST = 0.8
E2_GEMISCHT_BEREICH = (0.3, 0.9)
R_E2_STRANG, R_E2_GEMISCHT = 1500, 3000
E2_ZUFALL = "Zufällige Stärken je Kante in [0,3; 0,9]"


def e2_text_strang(lam_w: float) -> str:
    kommazahl = f"{lam_w:.1f}".replace(".", ",")
    return f"Ein Strang mit λ = {kommazahl}, alle anderen 0,8" if lam_w != E2_REST else "Alle Kanten 0,8 (kein schwächerer Strang)"


E2_WELTEN = tuple(e2_text_strang(x) for x in E2_LAM_W) + (E2_ZUFALL,)
E2_LAM_DER_WELT = {e2_text_strang(x): x for x in E2_LAM_W}

# ---- Experiment 3: Kanten nach Rauschen
E3_NS = (25, 50, 100, 200, 400)
R_E3 = 2000
E3_WELT_SCHLUESSEL = ("unabh2", "unabh3", "unabhmix", "wald", "baum2_06", "baum2_04", "baum3_04")
E3_KORREKTUREN = ("keine", "Miller–Madow", "p = 0,05", "Bonferroni über 7 Kanten", "Bonferroni über 28 Paare")

# ---- Experiment 4: Wenn die Wahrheit kein Baum ist (exakt, live)
E4_RING_N = (4, 6, 8)
E4_RING_J = (0.3, 0.5, 0.6, 1.0)
E4_NS = (50, 100, 200, 400, 800)
E4_BAUM = "Baum (die Wahrheit ist ein Baum, λ = 0,6)"
E4_XOR = "XOR (X3 = X1 xor X2)"


def e4_text_ring(n: int, J: float) -> str:
    return f"Ring aus {n} Bits, J = {str(J).replace('.', ',')}"


E4_RINGE = tuple((n, J) for n in E4_RING_N for J in E4_RING_J if not (J == 0.5 and n != 4))
E4_WELTEN = (E4_BAUM, E4_XOR) + tuple(e4_text_ring(n, J) for n, J in E4_RINGE)
E4_REPLIKEN = 100          # Datensätze für die Häufigkeit der gewählten Bäume

# ---- Experiment 5: Welches Gewicht?
E5_NS = (25, 50, 100, 200, 300, 400, 800)
E5_BINAER_LAMS = (0.4, 0.8)
R_E5_BINAER, R_E5_NICHTLINEAR = 1000, 2000
E5_NICHTLINEAR = "Konstruiert nichtlinear (X, Y = X², Z)"
E5_WELTEN = ("Binär symmetrisch, λ = 0,4", "Binär symmetrisch, λ = 0,8", E5_NICHTLINEAR)

# ---- Standardwerte
DEFAULTS = {
    "form": "zufällig", "lam": 0.6, "n": 100, "seed": DEFAULT_SEED,
    "e2": E2_ZUFALL, "e2n": 200,
    "e3": "baum2_06", "e3n": 200, "e3k": "p = 0,05",
    "e4": E4_BAUM, "e4n": 200,
    "e5": "Binär symmetrisch, λ = 0,8", "e5n": 100,
}

COLOR_RICHTIG = "#2F6B65"
COLOR_FALSCH = "#C0392B"
COLOR_FEHLT = "#E08A00"
COLOR_KNOTEN = "#4c78a8"
COLOR_LINE = "#4c78a8"

STANDARD = "Standard (λ = 0,6, N = 100)"
_PRESETS_KURZ = {
    STANDARD: {},
    "Schwacher Strang": {"e2": e2_text_strang(0.3), "e2n": 200},
    "Fast deterministische Kanten": {"lam": 0.95, "n": 100},
    "Reines Rauschen": {"e3": "unabh2", "e3n": 200},
    "Gemischte Zustandszahlen": {"e3": "unabhmix", "e3n": 200},
    "XOR": {"e4": E4_XOR, "e4n": 200},
    "Ring": {"e4": e4_text_ring(4, 0.5), "e4n": 200},
    "Nichtlinear": {"e5": E5_NICHTLINEAR, "e5n": 300},
}
PRESETS = {name: {**DEFAULTS, **abweichung} for name, abweichung in _PRESETS_KURZ.items()}   # jedes Preset setzt jeden Regler
PRESET_HELP = {
    STANDARD: "Alle Experimente in der Grundstellung: zufälliger Baum aus 8 Variablen, Kanten der Stärke 0,6, 100 Zeilen. Das Verfahren findet den Baum in fast allen Versuchen.",
    "Schwacher Strang": "Experiment 2: alle Kanten 0,8, eine zufällige nur 0,3, 200 Zeilen. Bei einem klar schwächeren Strang ist es diese Kante, die fehlt.",
    "Fast deterministische Kanten": "Experiment 1, Gegenfall: Kanten der Stärke 0,95. Sehr starke Kanten machen das Finden nicht leichter, sondern schwerer.",
    "Reines Rauschen": "Experiment 3: 8 unabhängige Ja/Nein-Variablen. Der Chow–Liu-Baum hat trotzdem 7 Kanten; wie viele davon einen Test bestehen, zeigt das Experiment.",
    "Gemischte Zustandszahlen": "Experiment 3: unabhängige Variablen, 6 mit 2 und 2 mit 4 Zuständen. Die beiden Variablen mit vielen Zuständen werden zu Knoten mit auffällig vielen Kanten.",
    "XOR": "Experiment 4: X3 = X1 xor X2. Alle Paare sind einzeln unabhängig, kein Baum erfasst etwas; der Chow–Liu-Baum sieht nichts.",
    "Ring": "Experiment 4: vier Bits im Ring (Kopplung J = 0,5). Der beste Baum erfasst nur einen Teil der Abhängigkeit; vier Bäume sind gleich gut.",
    "Nichtlinear": "Experiment 5: konstruierte Welt mit Y = X². Die Korrelation von X und Y ist null, die gegenseitige Information nicht.",
}

# Chow–Liu-Baum: einen Baum aus Daten schätzen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-chow-liu-demo.streamlit.app/)**

Interaktive Konzept-Demo zum **Chow–Liu-Baum** (englisch Chow–Liu tree), ein Stück der Linie „Bäume zählen“ von [Sebastian Hanisch](https://sebastianhanisch.net); das Repository gehört zu `github.com/sebastianhanisch-net/chow-liu-demo`. Aus einer Tabelle diskreter Variablen wird der Baum der stärksten Abhängigkeiten gebaut: für jedes Paar die gegenseitige Information (MI, englisch mutual information), dann der Spannbaum mit der größten MI-Summe. Die Demo misst in erfundenen Welten mit 8 Variablen, wann der wahre Baum gefunden wird, welche Kante zuerst verloren geht, was bei reinem Rauschen herauskommt, was bei einer Wahrheit ohne Baumform und was bei einem anderen Gewicht als der MI. Alle Daten sind erfunden; die Demo gibt keine Beratung. Anwendungsbeispiel: acht erfundene Merkmale eines Fertigungsloses (je gut oder schlecht), von denen man wissen will, welche unmittelbar zusammenhängen.

Abgrenzung: `strukturlernen-demo` zeigt nach ihrer README den PC-Algorithmus für lineare Gauß-Modelle mit Teilkorrelationen und Ursachendiagrammen; hier geht es um diskrete Daten und ein Baummodell mit Likelihood.

## Kernfrage und Kernbotschaft

**Wann findet der Chow–Liu-Baum den wahren Baum aus Daten, und wann nicht?** Antwort in einem Absatz (gemessen, Zählweise: beschriftete Bäume über den Variablen X1 bis X8, Einheit: Versuche, je Versuch ein neuer Datensatz mit neuem wahren Baum):

Bei zufälligem Baum, Kantenstärke λ = 0,6 und N = 100 Zeilen findet das Verfahren den Baum in 96,2 % der Versuche (Standardfehler 0,4 %), bei N = 50 in 64,4 %. **Stärker ist nicht immer leichter:** bei N = 100 sind es 96,1 % (λ = 0,8), 84,9 % (λ = 0,9), 53,3 % (λ = 0,95) und 1,1 % (λ = 0,99). Der Abstand M zwischen einer Baumkante und der Nicht-Kante, die sie ersetzen könnte, schrumpft in diesem Bereich ab etwa λ = 0,8 ebenfalls (mögliche Deutung, nicht gemessen; M allein erklärt die Raten nicht). Das Verfahren liefert **immer 7 Kanten**, auch bei unabhängigen Variablen: bei N = 200 bestehen im Mittel 1,47 Kanten einen G-Test ohne Korrektur, und in 79,1 % der Versuche mindestens eine.

Was die Aussagen **nicht** sagen: nichts über echte Daten, nichts über Daten mit mehr als 8 Variablen, nichts über stetige Variablen, nichts über Ursachen (die Kanten haben keine Richtung).

## Modell

* **Welt (erfunden):** 8 Variablen X1 bis X8 mit k Zuständen (meist 2), der wahre Baum ist gleichverteilt über alle 8^6 = 262.144 beschrifteten Bäume (Prüfer-Code) oder ein Pfad oder ein Stern. Jede Kante ist ein symmetrischer Kanal der Stärke λ: der Kindwert gleicht dem Vaterwert mit Wahrscheinlichkeit (1 + (k−1)λ)/k, jeder andere Wert hat (1 − λ)/k; die Wurzel ist gleichverteilt. λ = 0 heißt unabhängig, λ = 1 zwei gleiche Spalten.
* **Verfahren:** Zählen, MI jedes Paares, Kruskal auf den MI-Gewichten (eigenes Union-Find; Gleichstände werden zufällig aufgelöst: zu jedem Gewicht kommt 1e-12 mal eine Zufallszahl aus einem eigenen Strom). Unter allen Baummodellen hat dieser Baum die größte Likelihood (Chow und Liu, 1968, zitiert nach Tan u. a.).
* **Maße:** *Anteil richtig* = Versuche mit genau der wahren Kantenmenge ÷ Versuche. *Abstand M* (nur binär, symmetrisch) = kleinster Abstand zwischen der MI der schwächsten Baumkante auf dem Weg einer Nicht-Kante und der MI dieser Nicht-Kante; bei gleichen Stärken M(λ) = MI(λ) − MI(λ²). *Anteil erfasst* = Σ MI der Baumkanten ÷ Multi-Information = 1 − KL ÷ Multi-Information.
* **Filter** für die 7 Kanten (Experiment 3): kein Filter, MI nach Miller–Madow-Abzug größer 0 (vereinfachte Form (r − 1)(c − 1)/(2N) mit den nominellen Zustandszahlen; die Korrektur, auf die er zurückgeht, zählt die besetzten Fächer, was nur bei voll besetzter Tafel dasselbe ergibt), G-Test (G = 2N·MI gegen eine χ²-Schwelle) mit p = 0,05 je Kante, mit Bonferroni über 7 Kanten oder über alle 28 Paare. Die Formeln stehen im 📐-Expander der App.

## Methodik

Zufall: ein exakt festgelegter SplitMix64 (`chl_rng.py`, Kopie der Vorlage, per Hash geprüft); die Blockfassung für numpy (`chl_block.py`) liest dieselbe Folge in Blöcken, ein Versuch liest immer dieselben Folgenplätze, die Ergebnisse hängen nicht von der Paketgröße ab. Getrennte Zufalls-Seeds für Wahrheit, Stärken, Daten und Gleichstände; je Tabelle und Messzelle (ein Rasterpunkt, z. B. eine Kombination aus λ und N) wird ein eigener Satz dieser vier Zufalls-Seeds aus der Messreihe abgeleitet. Die eingefrorenen Tabellen (`chl_eingefroren.json`, Erzeuger `tools/chl_make_tables.py`, Messreihe 200412) enthalten Zählungen; Anteile und Standardfehler √(p(1−p)/R) entstehen daraus. Die Erwartungen und Entscheidungsregeln stehen vor dem Lauf im Kopf des Erzeugers. Experiment 4 rechnet exakt aus der Verteilung (alle 2^n Zustände); nur die Häufigkeit der gewählten Bäume stammt aus 100 gezogenen Datensätzen. Der Prüfer-Erzeuger ist eine eigene Kopie, geprüft an Handwerten.

## Befunde (gemessen, keine Behauptungen)

Die Zahlen sind in `tests/test_claims.py` gegen die eingefrorenen Tabellen und die exakten Rechnungen nachgerechnet. Ausgenommen sind die beiden unabhängigen Nachrechnungen mit 24.000 und 15.000 Versuchen in der Zeile „Welche Kante geht verloren?“: ihre Werte stehen nur hier, der Test prüft sie nicht. Zähleinheit je Befund in der Zeile.

| Frage | Befund (Voraussetzung) |
|---|---|
| Wie viele Zeilen braucht der Baum? | Zufälliger Baum, 2.000 Versuche je Zelle: λ = 0,6: N = 25 19,2 %, N = 50 64,4 %, N = 100 96,2 %, N = 200 100,0 %. λ = 0,4: N = 100 74,1 %, N = 200 98,9 %. λ = 0,2: N = 400 81,6 %, N = 800 99,7 %. |
| Gilt das für jede Form des wahren Baums? | λ = 0,6, N = 100: Pfad 97,5 %, zufälliger Baum 96,2 %, Stern 91,4 % (je 2.000 Versuche). |
| Sind sehr starke Kanten leichter? | Nein. N = 100, zufälliger Baum: λ = 0,8 96,1 %, λ = 0,9 84,9 %, λ = 0,95 53,3 %, λ = 0,99 1,1 %. Abstand M (nat, Rechnung aus der exakten Verteilung): 0,1463 bei λ = 0,8, danach 0,1154, 0,0779, 0,0243. |
| Welche Kante geht verloren? | Alle Kanten 0,8, eine zufällige Kante 0,3, N = 200 (1.500 Versuche): 77,1 % richtig; in allen 344 Fehlfällen dieser Stichprobe fehlt die schwache Kante (in einer unabhängigen Nachrechnung mit 24.000 Versuchen in 99,85 %), jeweils mit genau einer falschen Kante. Bei zufälligen Stärken in [0,3; 0,9] und N = 200 (3.000 Versuche) fehlt die schwächste Kante in 60,1 % der Fehlfälle (bei zufälliger Wahl unter den 7 Kanten wären es 1/7 ≈ 14,3 %); das sind nur 348 Fehlfälle (Standardfehler rund 3 Punkte), eine unabhängige Nachrechnung mit 15.000 Versuchen gab 57,1 %. |
| Sagt der Abstand M den Erfolg besser voraus als die schwächste Kante? | AUC (Wahrscheinlichkeit, dass ein zufälliger Erfolg den größeren Wert hat als ein zufälliger Fehlschlag; 0,5 = Raten), 3.000 Versuche je N: schwächste Stärke 0,593 / 0,624 / 0,646 / 0,637, Abstand M 0,615 / 0,644 / 0,704 / 0,797 bei N = 50 / 100 / 200 / 400; Bootstrap-Standardfehler des Unterschieds 0,010 / 0,011 / 0,015 / 0,030. Unterschied 0,022 / 0,020 / 0,058 / 0,160 (2,1 / 1,9 / 3,9 / 5,4 Standardfehler): bei N = 50 und N = 100 grenzwertig, ab N = 200 deutlich; beide Maße sind nur mäßig. |
| Wie viele falsche Kanten hat ein Fehlfall? | Zufällige Stärken: mit zwei oder mehr falschen Kanten 40,4 % der Fehlfälle bei N = 50, 15,2 % bei N = 100, 5,5 % bei N = 200. |
| Was bleibt bei reinem Rauschen? | 8 unabhängige Bits, N = 200, 2.000 Versuche: der Baum hat immer 7 Kanten; im Mittel bestehen 1,47 (p = 0,05 je Kante), 0,22 (Bonferroni über 7) und 0,06 (Bonferroni über 28 Paare) den G-Test; mindestens eine Kante in 79,1 %, 20,0 % und 5,7 % der Versuche. Bei Bonferroni über 28 Paare: N = 25 7,0 %, N = 50 4,9 %, N = 100 5,9 %, N = 400 4,9 %. Nur bei N = 25 liegt der Wert mehr als 3 Standardfehler über 5 %; die übrigen liegen höchstens 2 Standardfehler (je rund 0,5 Prozentpunkte) von 5 % entfernt. |
| Ist der Miller–Madow-Abzug ein Test? | Nein: 6,27 von 7 Kanten bestehen ihn bei N = 200 (die 7 größten von 28 Paar-MI liegen in etwa neun von zehn Fällen über dem mittleren Abzug). |
| Hub-Falle | 6 binäre und 2 Variablen mit 4 Zuständen, unabhängig, N = 200: mittlerer Grad der 4-Zustands-Variablen 3,22 (bei gleicher Zustandszahl 1,75), mit Miller–Madow-Abzug 2,09. |
| Wie groß ist die Verzerrung der MI? | Zwei unabhängige faire Bits: Erwartung der empirischen MI ÷ 1/(2N) exakt 1,299 bei N = 10, 1,077 bei N = 25, 1,033 bei N = 50, 1,016 bei N = 100 (Aufzählung aller Zähltafeln); eine Variable mit 4 Zuständen gegen ein Bit bei N = 12: 3,189 gegen 2×2. |
| Wald statt Baum | Baum ohne eine zufällige Kante (6 wahre Kanten, binär, λ = 0,6), N = 200: alle 6 stehen im gelernten Baum in 1.999 von 2.000 Versuchen; der Filter liefert genau den wahren Wald in 67,2 % (p = 0,05), 92,8 % (Bonferroni über 7) und 98,1 % (Bonferroni über 28). |
| Wenn die Wahrheit kein Baum ist | Exakt: XOR (X3 = X1 xor X2): alle Paar-MI 0, jeder der 3 Bäume hat KL = ln 2 = 0,693 nat. Ring aus 4 Bits (Kopplung J = 0,5): 4 Bäume gleich gut, KL 0,0926 nat von 0,5476 nat, der beste Baum erfasst 83,1 %. Ring aus 6 Bits, J = 0,6: 6 Bäume gleich gut, 85,7 % erfasst. |
| Welches Gewicht? | Binär, N = 100 (1.000 Versuche): MI und der Betrag der Korrelation geben bei λ = 0,8 in 0 von 1.000 Datensätzen verschiedene Bäume (je 96,7 % richtig); das gilt ab etwa N = 100, bei λ = 0,8 sind es 41 von 1.000 Datensätzen bei N = 25 und 11 von 1.000 bei N = 50. Konstruierte Welt Y = X², N = 300 (2.000 Versuche): MI 100,0 % (2.000 von 2.000), Betrag der Korrelation 44,2 % (884 von 2.000) richtig (ein Münzwurf zwischen den beiden Kandidaten für die zweite Kante ergäbe 50 %; die Korrelation liegt in allen sieben gemessenen N von 25 bis 800 darunter, bei 43 bis 46 %). |

## Befunde und Korrekturen gegenüber dem Plan

* Das Wort „Rand“ ist durch **„Abstand M“** ersetzt (im Fachteil Margin), weil es mit „Randverteilung“ kollidiert; Randverteilung und Randfälle bleiben.
* **Starke Kanten:** λ-Regler bis 0,99, Preset „Fast deterministische Kanten“ als Gegenfall. Die erste Messreihe mit 500 Versuchen je Zelle lag bei λ = 0,4, N = 100 mit 70,0 % rund 3 Standardfehler unter dem Wert des Gegenlesens (0,76); mit 2.000 Versuchen je Zelle sind es 74,1 %, ein Lauf mit 6.000 Versuchen gab 75,9 %. Seither hat jede Zelle von Experiment 1 2.000 Versuche.
* **Zufallsrate:** bei den Fehlfällen von Experiment 2 steht überall 1/7 ≈ 14,3 % als Vergleich (Gegenlesen A4-B2); „kaum besser als Raten“ steht nicht mehr da, die AUC heißt „nur mäßig“ und kommt mit Bootstrap-Standardfehler.
* **Ein-Kanten-Fehler** nach N getrennt genannt (40,4 % / 15,2 % / 5,5 % der Fehlfälle mit zwei oder mehr falschen Kanten bei N = 50 / 100 / 200), kein Verweis auf eine Literaturaussage.
* **Bonferroni über 28 Paare** hält 5 % bei kleinem N nicht ganz: 7,0 % bei N = 25 (mehr als 3 Standardfehler über 5 %); ab N = 200 sind die Werte (5,7 % bzw. 4,9 % bei N = 400) von 5 % kaum zu unterscheiden (2.000 Versuche, Standardfehler rund 0,5 Prozentpunkte). **Miller–Madow** ist neu gegenüber dem Plan als Filter gemessen und ist kein Test.
* **Nichtlineare Welt:** |Korrelation| 44,2 % (Plan: 45,7 %, innerhalb von 1,4 Standardfehlern); der Satz sagt ausdrücklich „konstruierte Welt“ und „ein Münzwurf zwischen den zwei Kandidaten ergäbe 50 %“ (die Korrelation liegt in allen gemessenen N darunter).
* Wald mit Bonferroni über 7: 92,8 % (Plan: 94 %), im Rahmen der Stichprobenschwankung.

## Ehrliche Grenzen

* Alle Welten sind erfunden: 8 Variablen (Experiment 4 bis 8 Bits), diskret, symmetrische Kanäle, gleichverteilte Wurzel. d ≠ 8, ungleiche Randverteilungen und Kanäle, stetige Variablen und echte Daten sind nicht gemessen.
* Der Abstand M ist nur für binäre, symmetrische Kanäle definiert und berechnet.
* Zählweise: immer beschriftete Bäume; „gleich gute Bäume“ sind Maximum-Spannbäume zu exakt gleichem Gewicht (gerundet auf 10 Stellen).
* Die G-Test-Schwellen sind die Näherung der χ²-Verteilung; bei kleinem N und binären Tabellen ist sie ungenau (siehe Bonferroni über 28 Paare bei N = 25).
* Experiment 5 vergleicht gegen eine **konstruierte** Welt (Y = X²: die Korrelation von X und Y, einer wahren Kante, und die von Y und Z, keiner Kante, sind exakt 0); in der binär-symmetrischen Welt sind beide Bäume ab etwa N = 100 praktisch gleich (bei N = 25 unterscheiden sie sich in 41 bis 52 von 1.000 Datensätzen).
* Die Stichproben-Häufigkeit gewählter Bäume (Experiment 4) beruht auf 100 Datensätzen; sie zeigt, dass bei gleich guten Bäumen der Zufall entscheidet, nicht die genauen Anteile.
* Gemessen sind Anteile, nie Zeit; auf Streamlit Cloud wurde die Laufzeit nicht gemessen. Die Live-Rechnung ist ein Datensatz je Aufruf (N bis 3.200 mit 8 Variablen) und der Knopf „100 weitere Datensätze“.
* Literatur: Gelesen (in den Teilen zum Verfahren bzw. zur Verzerrung) sind Tan, Anandkumar und Willsky, JMLR 12 (2011), und Paninski, Neural Computation 15 (2003). Chow und Liu (1968) und Kruskal (1956) sind nach Tan u. a. zitiert, Miller (1955) nach Paninski; diese drei Originale sind nicht gelesen. „Im Portfolio kein Treffer“ ist keine Neuheitsaussage.

## Verifikation

Die Suite hat **204 Tests**.

- **Kern:** Handbeispiel H2 (drei Spalten, 8 Zeilen) von Hand gerechnet (`tests/conftest.py`, `tests/test_core.py`): MI 0,13081 / 0,38040 / 0,03382, Baum {X1–X2, X1–X3}, Log-Likelihoods −12,2932 / −13,0691 / −15,0658; Chow–Liu gleich dem Maximum-Likelihood-Baum durch Aufzählung aller 16 (d = 4) und 125 (d = 5) Bäume; Prim-Stapel = Kruskal = scipy-Spannbaum; absichtlich falsche Gewichte (Minimum-Spannbaum) werden gefunden.
- **Orakel:** `tests/test_oracle_chow_liu.py`: eigene Likelihood im Test, scikit-learn (`mutual_info_score`, importorskip), Aufzählung aller Datensätze für die exakte Kettenwahrscheinlichkeit (N = 1 bis 4), KL des Baummodells Zustand für Zustand, Zähler der gleich guten Bäume gegen alle 1.296 Bäume.
- **Zufallsquelle und Prüfer-Erzeuger:** Kopie der Vorlage per Hash, Blockfassung gegen die skalare Folge über mehr als 10.000 Werte; der Prüfer-Erzeuger gegen den Handwert H1 aus `pruefer-code-demo` (Code (3, 3, 4, 4), 0-basiert (2, 2, 3, 3)).
- **Welt:** Ziehungen gegen exakte Verteilungen, exakte Verzerrung gegen die plumpe Aufzählung, exakte Kettenwahrscheinlichkeit gegen Simulation, Ring, XOR, nichtlineare Welt.
- **Verdikte** an von Hand gesetzten Zeilen (`tests/test_verdicts.py`), **Presets** (jedes zeigt, was sein Name sagt), **Layout**, **AppTest** (jeder Wert jedes Reglers, jeder Button), Randfälle (N = 1, d = 2, konstante Spalte, k = 1, λ = 0 und 1), Footer, Laufzeit-Importe, Tabellenerzeuger `--check`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `chl_block.py` | Blockfassung von SplitMix64 für numpy (eigenes Modul, die Kopie bleibt unverändert) |
| `chl_constants.py` | Regler-Grenzen und Raster, Farben, Presets |
| `chl_core.py` | MI, Kruskal (Union-Find), Prim-Stapel, G-Schwellen, Max-Baum-Zähler |
| `chl_eingefroren.json` | eingefrorene Messtabellen |
| `chl_evaluation.py` | Live-Ziehungen, Verdikt-Funktionen, Handbeispiel, Tabelle der Grenzen |
| `chl_exakt.py` | exakte Erwartungen (Verzerrung der MI, Kettenwahrscheinlichkeit) |
| `chl_layout.py` | Fester Kopf (Stylesheet) |
| `chl_messung.py` | Messzellen der Experimente (eine Zelle = ein Raster-Punkt) |
| `chl_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `chl_pruefer.py` | Prüfer-Code (eigene Kopie, nur für Zufallsbäume und Aufzählung) |
| `chl_rng.py` | SplitMix64 (Kopie der Vorlage, per Hash geprüft) |
| `chl_tabellen.py` | Lader der eingefrorenen Tabellen |
| `chl_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `chl_world.py` | die erfundene Welt: Bäume, Kanäle, Ziehungen, exakte Verteilungen |
| `modul_frisch.py` | lädt Hilfsmodule nach einem Update der Cloud neu |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt); scipy nur für die χ²-Schwellen |
| `tools/chl_make_tables.py` | Erzeuger der eingefrorenen Tabellen, `--check` |
| `tests/` | Suite (Kern, Welt, Messzellen, Verdikte, Presets, Layout, AppTest, Orakel, Aussagen) |

## Bewusst nicht umgesetzt

* Auswahl der Kantenzahl durch BIC oder Likelihood-Quotienten, stetige Variablen (gaußscher Fall), echte Daten, Anzahl der Variablen d ≠ 8, Zeitmessung. Fortpflanzung von Wahrscheinlichkeiten auf dem Baum (Belief Propagation) gehört nicht in dieses Stück.
* Keine Aussage über Ursachen und keine Richtung der Kanten.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).

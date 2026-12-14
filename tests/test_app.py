"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ---------------------------------------------------------------------------------------------------------------------- zusätzliche Tests (unter der Vorlage)

import re  # noqa: E402

import pytest  # noqa: E402

import chl_constants as C  # noqa: E402
import chl_presets as P  # noqa: E402


def _regler(at, key):
    for art in ("select_slider", "selectbox", "number_input"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


@pytest.mark.parametrize("state_key", [k for k, s in P.SETTING_SPECS.items() if s.options is not None])
def test_jeder_wert_jedes_auswahlreglers_laeuft(state_key):
    for option in P.SETTING_SPECS[state_key].options:
        at = _fresh_app()
        _regler(at, state_key).set_value(option).run(timeout=TIMEOUT)
        assert not at.exception, (state_key, option, [str(e) for e in at.exception])


def test_zufalls_seed_an_seinen_grenzen():
    for wert in (0, C.SEED_MAX):
        at = _fresh_app()
        at.sidebar.number_input(key="seed_input").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (wert, [str(e) for e in at.exception])


def _texte(at):
    return " ".join([m.value for m in at.markdown] + [s.value for s in at.subheader] + [s.value for s in at.success] + [i.value for i in at.info]
                    + [w.value for w in at.warning] + [e.value for e in at.error] + [c.value for c in at.caption])


def test_standardansicht_zeigt_alle_abschnitte_und_ein_verdikt_je_experiment():
    at = _fresh_app()
    text = _texte(at)
    for kopf in ("Experiment 2", "Experiment 3", "Experiment 4", "Experiment 5", "Wo die Annahmen enden", "Kernfrage"):
        assert kopf in text, kopf
    assert [e.label for e in at.expander][-1] == "📐 Mathematische Formulierung"
    assert any(e.label == "So funktioniert der Chow–Liu-Baum" for e in at.expander)
    assert len(at.success) + len(at.info) + len(at.warning) >= 5
    assert len(at.get("plotly_chart")) >= 9


def test_weitere_datensaetze_zahl_button_ergebnis_und_verschwinden_bei_anderer_einstellung():
    at = _fresh_app()
    at.slider(key="weitere_n").set_value(40).run(timeout=TIMEOUT)
    at.button(key="weitere_btn").click().run(timeout=TIMEOUT)
    assert not at.exception
    treffer = [i.value for i in at.info if "weiteren Datensätzen" in i.value]
    assert treffer and treffer[0].startswith("Von 40 weiteren Datensätzen")
    at.sidebar.select_slider(key="n_slider").set_value(200).run(timeout=TIMEOUT)
    assert not at.exception and not any("weiteren Datensätzen" in i.value for i in at.info)


def test_jedes_preset_laeuft_und_setzt_jeden_regler():
    for name, preset in C.PRESETS.items():
        at = _fresh_app()
        at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        assert not at.exception, (name, [str(e) for e in at.exception])
        for key, state_key in P.PRESET_KEYS.items():
            assert at.session_state[state_key] == preset[key], (name, key)


def _signatur(at) -> str:
    teile = []
    for art in ("markdown", "metric", "success", "info", "warning", "error", "caption", "dataframe", "plotly_chart"):
        teile += [str(el.proto) for el in at.get(art)]
    return "\n".join(teile)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_kein_toter_regler_jede_aenderung_veraendert_die_seite(state_key):
    spec = P.SETTING_SPECS[state_key]
    basis = _signatur(_fresh_app())
    at = _fresh_app()
    neu = next(o for o in (spec.options or (spec.default + 1,)) if o != spec.default)
    if state_key == "form_select":
        neu = "Stern"
    _regler(at, state_key).set_value(neu).run(timeout=TIMEOUT)
    assert not at.exception
    assert _signatur(at) != basis, state_key


def test_texte_enthalten_nie_rand_als_eigenes_wort_und_nie_traegt():
    """„Rand“ kollidiert mit „Randverteilungen“ (Wort für den Abstand ist „Abstand M“); „trägt/tragen“, „Schwanz“ und „Gestalt“ sind nach Nutzerwunsch vermieden."""
    at = _fresh_app()
    for name in C.PRESETS:
        at2 = _fresh_app()
        at2.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        text = _texte(at2)
        assert not re.search(r"\bRand\b|\bRänder\b|\bRandes\b", text), name
        assert not re.search(r"\bträgt\b|\btragen\b|Schwanz|Gestalt", text), name
    assert "Abstand M" in _texte(at)

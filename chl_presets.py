"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Jeder Regler der Seitenleiste steht in SETTING_SPECS (tests/test_layout.py prüft das): Zahlen und Auswahlen mit festem Raster (Raster = Raster der eingefrorenen Tabellen)."""

import random
from dataclasses import dataclass

import streamlit as st

import chl_constants as C

TEXT_MAX = 400


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


D = C.DEFAULTS
SETTING_SPECS = {
    "form_select": SettingSpec("form", str, D["form"], options=C.FORMEN),
    "lam_slider": SettingSpec("lam", float, D["lam"], options=C.LAMS),
    "n_slider": SettingSpec("n", int, D["n"], options=C.NS),
    "seed_input": SettingSpec("seed", int, D["seed"], 0, C.SEED_MAX),
    "e2_select": SettingSpec("e2", str, D["e2"], options=C.E2_WELTEN),
    "e2n_slider": SettingSpec("e2n", int, D["e2n"], options=C.E2_NS),
    "e3_select": SettingSpec("e3", str, D["e3"], options=C.E3_WELT_SCHLUESSEL),
    "e3n_slider": SettingSpec("e3n", int, D["e3n"], options=C.E3_NS),
    "e3k_select": SettingSpec("e3k", str, D["e3k"], options=C.E3_KORREKTUREN),
    "e4_select": SettingSpec("e4", str, D["e4"], options=C.E4_WELTEN),
    "e4n_slider": SettingSpec("e4n", int, D["e4n"], options=C.E4_NS),
    "e5_select": SettingSpec("e5", str, D["e5"], options=C.E5_WELTEN),
    "e5n_slider": SettingSpec("e5n", int, D["e5n"], options=C.E5_NS),
}
PRESET_KEYS = {"form": "form_select", "lam": "lam_slider", "n": "n_slider", "seed": "seed_input", "e2": "e2_select", "e2n": "e2n_slider", "e3": "e3_select",
               "e3n": "e3n_slider", "e3k": "e3k_select", "e4": "e4_select", "e4n": "e4n_slider", "e5": "e5_select", "e5n": "e5n_slider"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(spec, value):
    """Wert auf die Grenzen bzw. Auswahl des Reglers bringen; None, wenn er nicht zu retten ist (dann gilt der Standard)."""
    if spec.options is not None:
        return value if value in spec.options else None
    if spec.caster is str:
        return str(value)[:TEXT_MAX]
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            value = begrenzen(spec, value)
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler, auch den, zu dem das Preset nichts sagt (Standardwert): die Hervorhebung muss zum angezeigten Fall passen."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)

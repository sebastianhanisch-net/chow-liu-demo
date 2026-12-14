"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset zeigt, was sein Name sagt; Permalink-Begrenzung."""

import pytest

import chl_constants as C
import chl_evaluation as ev
import chl_presets as P
import chl_tabellen as T


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_grenzen():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            wert = preset[key]
            if spec.options is not None:
                assert wert in spec.options, (name, key)
            else:
                assert spec.lo <= wert <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS[C.STANDARD]) == ev.Settings()
    assert next(iter(C.PRESETS)) == C.STANDARD


def test_setting_specs_cover_every_preset_key_and_defaults_are_valid_options():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    for spec in P.SETTING_SPECS.values():
        if spec.options is not None:
            assert spec.default in spec.options


def test_jedes_preset_unterscheidet_sich_vom_standard_und_von_jedem_anderen():
    namen = list(C.PRESETS)
    for i, a in enumerate(namen):
        for b in namen[i + 1:]:
            assert C.PRESETS[a] != C.PRESETS[b], (a, b)


def test_begrenzen_zieht_werte_auf_die_grenzen_und_verwirft_unbekannte_auswahl():
    assert P.begrenzen(P.SETTING_SPECS["seed_input"], 10 ** 12) == C.SEED_MAX and P.begrenzen(P.SETTING_SPECS["seed_input"], -5) == 0
    assert P.begrenzen(P.SETTING_SPECS["lam_slider"], 0.97) is None and P.begrenzen(P.SETTING_SPECS["lam_slider"], 0.99) == 0.99
    assert P.begrenzen(P.SETTING_SPECS["n_slider"], 3200) == 3200 and P.begrenzen(P.SETTING_SPECS["n_slider"], 3201) is None
    assert P.begrenzen(P.SETTING_SPECS["form_select"], "Unsinn") is None and P.begrenzen(P.SETTING_SPECS["form_select"], "Stern") == "Stern"
    assert P.begrenzen(P.SETTING_SPECS["e3_select"], "unabhmix") == "unabhmix"


def test_lambda_regler_reicht_bis_in_den_bereich_sehr_starker_kanten():
    assert max(C.LAMS) == 0.99 and 0.95 in C.LAMS and 0.9 in C.LAMS


# ---------------------------------------------------------------------------------------------------------------------- jedes Preset zeigt, was sein Name sagt

def _s(name):
    return ev.Settings(**C.PRESETS[name])


def test_preset_standard_findet_den_baum_fast_immer():
    s = _s(C.STANDARD)
    z = T.e1_zelle(s.form, s.lam, s.n)
    assert (s.lam, s.n, s.form) == (0.6, 100, "zufällig") and z["richtig"] / z["R"] == pytest.approx(0.96, abs=0.01)
    assert ev.verdict_e1(s.form, s.lam, s.n, T.e1_kurve(s.form, s.lam))[0] == "success"


def test_preset_schwacher_strang_zeigt_die_schwache_kante_als_ursache():
    s = _s("Schwacher Strang")
    lw = C.E2_LAM_DER_WELT[s.e2]
    z = T.e2_strang_zelle(lw, s.e2n)
    kind, text = ev.verdict_e2_strang(lw, s.e2n, z)
    assert lw == 0.3 and kind == "warning" and z["fehlt_schwache"] == z["fehl"] > 0 and "344 von 344" in text
    live = ev.live_e2(s)
    assert min(live["lam"].values()) == pytest.approx(0.3) and sorted(live["lam"].values())[1] == pytest.approx(0.8)


def test_preset_fast_deterministische_kanten_ist_der_gegenfall():
    s = _s("Fast deterministische Kanten")
    assert s.lam == 0.95
    kurve = T.e1_kurve(s.form, s.lam)
    p95 = T.e1_zelle(s.form, 0.95, s.n)["richtig"] / C.R_E1
    p80 = T.e1_zelle(s.form, 0.8, s.n)["richtig"] / C.R_E1
    assert p95 < 0.6 < 0.9 < p80
    kind, text = ev.verdict_e1(s.form, s.lam, s.n, kurve)
    assert kind == "info" and "Sehr starke Kanten machen es hier schwerer" in text


def test_preset_reines_rauschen_zeigt_kanten_ohne_wahre_kante():
    s = _s("Reines Rauschen")
    z = T.e3_zelle(s.e3, s.e3n)
    kind, text = ev.verdict_e3(s.e3, s.e3n, s.e3k, z)
    assert s.e3 == "unabh2" and kind == "warning" and z["p = 0,05"]["mind1"] / z["R"] > 0.7 and "Keine einzige ist wahr" in text
    live = ev.live_e3(s)
    assert live["wahr"] == frozenset() and len(live["gelernt"]) == 7 and len(live["ueberlebt"]) <= 7


def test_preset_gemischte_zustandszahlen_zeigt_die_hub_falle():
    s = _s("Gemischte Zustandszahlen")
    z = T.e3_zelle(s.e3, s.e3n)
    assert s.e3 == "unabhmix" and ev.e3_grad(z, "4") > 3.0 and ev.e3_grad(z, "2") < 1.75 and ev.e3_grad(z, "4", True) < ev.e3_grad(z, "4")
    live = ev.live_e3(s)
    assert live["ks"] == (2,) * 6 + (4,) * 2 and int(live["grad"].sum()) == 14


def test_preset_xor_sieht_der_baum_nichts():
    s = _s("XOR")
    a = ev.e4_analyse(s.e4, s.seed)
    assert a["max_mi"] < 1e-12 and a["anzahl_beste"] == 3 and ev.verdict_e4(a, s.e4)[0] == "warning"


def test_preset_ring_hat_vier_gleich_gute_baeume():
    s = _s("Ring")
    a = ev.e4_analyse(s.e4, s.seed)
    assert a["d"] == 4 and a["anzahl_beste"] == 4 and a["erfasst"] == pytest.approx(0.8309, abs=5e-5) and ev.verdict_e4(a, s.e4)[0] == "info"


def test_preset_nichtlinear_mi_findet_den_baum_korrelation_raet():
    s = _s("Nichtlinear")
    z = ev.e5_zelle(s.e5, s.e5n)
    assert s.e5n == 300 and z["richtig_mi"] == z["R"] and 0.35 < z["richtig_korr"] / z["R"] < 0.55
    live = ev.live_e5(s)
    assert live["mi_baum"] == live["wahr"] == frozenset({(0, 1), (0, 2)}) and len(live["korr_baum"]) == 2
    assert ev.verdict_e5(s.e5, s.e5n, z)[0] == "info"

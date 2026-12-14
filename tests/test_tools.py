"""Das Werkzeug im Repo: `tools/chl_make_tables.py --check` rechnet die kleinen Zellen der eingefrorenen Datei neu und findet keine Abweichung; Aufbau der Datei und der Entscheidungsregeln."""

import json
import os
import subprocess
import sys
from pathlib import Path

import chl_constants as C

ROOT = Path(__file__).resolve().parent.parent


def test_check_rechnet_die_kleinen_zellen_neu_und_findet_nichts():
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    res = subprocess.run([sys.executable, "-B", str(ROOT / "tools" / "chl_make_tables.py"), "--check"], capture_output=True, text=True, encoding="utf-8", env=env,
                         cwd=ROOT, timeout=170, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stdout + res.stderr
    assert " 0 Fehler" in res.stdout and "0 abweichende Zeilen" in res.stdout, res.stdout


def test_eingefrorene_datei_hat_die_erwarteten_tabellen_und_raster():
    tab = json.loads((ROOT / "chl_eingefroren.json").read_text(encoding="utf-8"))
    assert set(tab) == {"meta", "e1", "e2_strang", "e2_gemischt", "e3", "e5_binaer", "e5_nichtlinear", "exakt"}
    assert len(tab["e1"]) == len(C.FORMEN) * len(C.LAMS) * len(C.NS)
    assert {(z["form"], z["lam"], z["N"]) for z in tab["e1"]} == {(f, lam, n) for f in C.FORMEN for lam in C.LAMS for n in C.NS}
    assert {(z["lam_w"], z["N"]) for z in tab["e2_strang"]} == {(lw, n) for lw in C.E2_LAM_W for n in C.E2_NS}
    assert [z["N"] for z in tab["e2_gemischt"]] == list(C.E2_GEMISCHT_NS)
    assert {(z["welt"], z["N"]) for z in tab["e3"]} == {(w, n) for w in C.E3_WELT_SCHLUESSEL for n in C.E3_NS}
    assert {(z["lam"], z["N"]) for z in tab["e5_binaer"]} == {(lam, n) for lam in C.E5_BINAER_LAMS for n in C.E5_NS}
    assert [z["N"] for z in tab["e5_nichtlinear"]] == list(C.E5_NS)
    assert tab["meta"]["fehler"] == 0 and tab["meta"]["pruefungen"] > 100
    for z in tab["e1"]:
        assert 0 <= z["ein_kante"] <= z["fehl"] <= z["R"] and z["richtig"] + z["fehl"] == z["R"]


def test_entscheidungsregeln_stehen_im_kopf_des_erzeugers_vor_dem_code():
    text = (ROOT / "tools" / "chl_make_tables.py").read_text(encoding="utf-8")
    kopf = text.split("import argparse")[0]
    assert "ENTSCHEIDUNGSREGELN UND ERWARTUNGEN VOR DEM LAUF" in kopf and "Zähleinheit: Versuche" in kopf and "H2 Starke Kanten" in kopf and "nichts wird abgestimmt" in kopf

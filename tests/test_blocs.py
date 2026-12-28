import json
import re
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from bleau import api, blocs


@pytest.fixture
def base(tmp_path):
    f = tmp_path / "boolder.db"
    with closing(sqlite3.connect(f)) as c, c:
        c.execute("CREATE TABLE areas (id, name)")
        c.execute("CREATE TABLE problems (id, name, grade, latitude, longitude, area_id, steepness, sit_start, bleau_info_id, popularity)")
        c.execute("CREATE TABLE lines (id, problem_id, topo_id, coordinates)")
        c.execute("INSERT INTO areas VALUES (1, 'Cuvier')")
        c.executemany("INSERT INTO problems VALUES (?,?,?,48.44700049,2.638,1,'wall',0,?,?)", [
            (1, "Facile", "6b+", "10", 5), (2, "Limite", "6c", "11", None), (3, "Dur", "8a+", None, 7), (4, "Sans cotation", "", "12", 1)])
        c.executemany("INSERT INTO lines VALUES (?,?,?,?)", [
            (2, 2, 101, "[]"), (1, 2, 100, '[{"x":0.12345,"y":0.5},{"x":0.2,"y":0.1}]'), (3, 3, 102, "null")])
    return f


def test_extraire(base):
    d = blocs.extraire(base)
    a, b = (dict(zip(d["champs"], x)) for x in d["blocs"])
    assert a == {"id": 2, "nom": "Limite", "cotation": "6c", "lat": 48.447, "lon": 2.638, "secteur": "Cuvier", "type": "wall",
                 "assis": 0, "bleau": 11, "popularite": 0, "photo": 100, "trace": [[0.123, 0.5], [0.2, 0.1]]}
    assert (b["nom"], b["bleau"], b["photo"], b["trace"]) == ("Dur", None, 102, [])


def test_mise_a_jour_ratee_garde_l_ancien_fichier(monkeypatch, tmp_path):
    f = tmp_path / "blocs.json"
    f.write_text("ancien")
    monkeypatch.setattr(blocs, "FICHIER", f)

    class Reponse:
        content = b"pas une base"
        raise_for_status = staticmethod(lambda: None)
    monkeypatch.setattr(blocs.requests, "get", lambda *a, **k: Reponse)
    with pytest.raises(ValueError, match="illisible"):
        blocs.mettre_a_jour()
    assert f.read_text() == "ancien"


def test_fichier_livre_et_api(cfg):
    d = TestClient(api.creer(cfg)).get("/api/blocs").json()
    assert d == json.loads(blocs.FICHIER.read_text(encoding="utf-8")) and tuple(d["champs"]) == blocs.CHAMPS
    assert len(d["blocs"]) > 5000
    for id_, nom, cotation, lat, lon, *_ in d["blocs"]:
        assert nom and re.fullmatch(r"(6c|[789][abc])\+?", cotation) and 48 < lat < 49 and 2 < lon < 3

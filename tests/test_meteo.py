import numpy as np
import pandas as pd
import pytest
import xarray as xr

from bleau.meteo import archive, grib, interpolation, openmeteo
from bleau.physique import es_kpa, point_de_rosee, strd_brutsaert

from . import conftest as c


@pytest.mark.parametrize("edition", [1, 2])
@pytest.mark.parametrize("depuis_run", [True, False])
def test_import_et_decumul(tmp_path, cfg, depuis_run, edition):
    ds = grib.importer(c.ecrire_run(tmp_path / "r.grib", depuis_run, edition=edition), cfg)
    assert ds.attrs["run"] == "2026-01-15T06:00:00"
    assert np.isnan(ds.pluie[0]).all() and np.isnan(ds.ssrd[0]).all()
    for nom, attendu in (("pluie", c.PLUIE), ("ssrd", c.SOLEIL), ("strd", c.INFRA)):
        np.testing.assert_allclose(ds[nom][1:, 3, 3], attendu, atol=0.02)
    assert ds.attrs["strd_origine"] == "modele"
    np.testing.assert_allclose(ds.alt, 100, atol=0.01)
    # Orientation : la température synthétique croît vers le nord.
    assert (np.diff(ds.lat) > 0).all()
    np.testing.assert_allclose(ds.t2m[2, :, 0], 5 + 2 + ds.lat - 48, atol=0.01)
    assert ds.lat[0] <= 48.20 and ds.lat[-1] >= 48.55 and ds.lon[-1] >= 2.90


@pytest.mark.parametrize("champ,libelle", [
    ("2t", "température"), ("2r", "humidité"), ("10u", "vent zonal"),
    ("tp", "précipitations"), ("ssrd", "rayonnement solaire"), ("alt", "altitude")])
def test_variable_absente(tmp_path, cfg, champ, libelle):
    with pytest.raises(grib.ErreurMeteo, match=libelle):
        grib.importer(c.ecrire_run(tmp_path / "r.grib", sans=(champ,)), cfg)


def test_strd_absent_sans_nebulosite(tmp_path, cfg):
    with pytest.raises(grib.ErreurMeteo, match="Infrarouge"):
        grib.importer(c.ecrire_run(tmp_path / "r.grib", sans=("strd",)), cfg)


def test_strd_estime_nebulosite_en_pourcent(tmp_path, cfg):
    ds = grib.importer(c.ecrire_run(tmp_path / "r.grib", sans=("strd",), nebulosite=50.0), cfg)
    assert ds.attrs["strd_origine"] == "brutsaert"
    t = ds.t2m.values
    f = lambda k: strd_brutsaert(t[k], es_kpa(t[k]) * 0.8, 0.5)
    np.testing.assert_allclose(ds.strd[2], (f(1) + f(2)) / 2, rtol=1e-4)


def test_zone_non_couverte(tmp_path, cfg):
    f = c.ecrire_run(tmp_path / "r.grib", lons=c.LONS[:20])
    with pytest.raises(grib.ErreurMeteo, match="Zone non couverte"):
        grib.importer(f, cfg)


def test_fichier_invalide_ou_trop_gros(tmp_path, cfg):
    f = tmp_path / "x.grib"
    f.write_bytes(b"pas un grib" * 100)
    with pytest.raises(grib.ErreurMeteo):
        grib.importer(f, cfg)
    cfg["meteo"]["import_taille_max_mo"] = 0.0001
    with pytest.raises(grib.ErreurMeteo, match="volumineux"):
        grib.importer(f, cfg)


def test_grib_tronque(tmp_path, cfg):
    f = c.ecrire_run(tmp_path / "r.grib")
    f.write_bytes(f.read_bytes()[:-500])
    with pytest.raises(grib.ErreurMeteo):
        grib.importer(f, cfg)


def test_tmax_ne_remplace_pas_t2m(tmp_path, cfg):
    f = c.ecrire_run(tmp_path / "r.grib")
    with open(f, "ab") as g:
        c.message(g, "2t", 1, 2, 320.0, type_stat=2)      # Tmax sur l'heure
    assert float(grib.importer(f, cfg).t2m.max()) < 15


def test_cumul_troue_ou_decroissant():
    v = lambda x: xr.DataArray(np.full((2, 2), float(x)))
    with pytest.raises(grib.ErreurMeteo, match="manque"):
        grib.decumuler("pluie", {(0, 1): v(1), (0, 3): v(2)}, 0.05)
    with pytest.raises(grib.ErreurMeteo, match="décroissant"):
        grib.decumuler("pluie", {(0, 1): v(1), (0, 2): v(0.5)}, 0.05)
    assert float(grib.decumuler("pluie", {(0, 1): v(1), (0, 2): v(0.99)}, 0.05)[2].max()) == 0


def _run(debut, t, source="openmeteo", n=7):
    lat, lon = np.array([48.0, 48.1]), np.array([2.0, 2.1, 2.2])
    f = lambda x: xr.DataArray(np.full((2, 3), float(x)), dims=("lat", "lon"),
                               coords={"lat": lat, "lon": lon})
    champs = {k: {e: f(v) for e in range(n)} for k, v in
              {"t2m": t, "hr": 80, "u10": 1, "v10": 1}.items()}
    champs |= {k: {e: f(v) for e in range(1, n)} for k, v in
               {"pluie": t, "ssrd": 100, "nebulosite": 0.5}.items()}
    return archive.construire_run(pd.Timestamp(debut), champs, f(100), source)


def test_serie_echeance_la_plus_courte(cfg):
    for h, t in (("00", 10), ("03", 20)):
        ds = _run(f"2026-01-01T{h}", t)
        archive.ecrire(ds, archive.chemin_run(cfg, ds.attrs["run"], "openmeteo"))
    s = archive.serie(cfg)
    assert list(s.t2m[:, 0, 0]) == [10] * 3 + [20] * 7
    # À 03 h, le cumul n'existe pas à l'échéance 0 du second run : celui du premier sert.
    assert list(s.pluie[1:, 0, 0]) == [10] * 3 + [20] * 6
    assert s.echeance_moyens.values[3] == 3 and s.echeance.values[3] == 0
    assert s.attrs["heures_manquantes"] == ["2026-01-01T00:00:00"]
    assert bool(s.strd_estime[5])


def test_serie_priorite_source_et_trou(cfg):
    for h, t, src in (("2026-01-01T00", 1, "openmeteo"), ("2026-01-01T00", 2, "meteofrance"),
                      ("2026-01-01T12", 3, "openmeteo")):
        ds = _run(h, t, src)
        archive.ecrire(ds, archive.chemin_run(cfg, ds.attrs["run"], src))
    s = archive.serie(cfg)
    assert float(s.t2m[0, 0, 0]) == 2
    assert np.isnan(s.t2m[8, 0, 0]), "un trou reste vide, il n'est pas inventé"
    assert "2026-01-01T08:00:00" in s.attrs["heures_manquantes"]


def test_interpolation_bilineaire_et_altitude():
    ds = _run("2026-01-01T00", 9)
    ds["t2m"] = ds.t2m + (ds.lat - 48) * 10 + (ds.lon - 2) * 5      # plan : bilinéaire exact
    ds["hr"][:] = 100
    lat, lon = np.array([48.03, 48.07]), np.array([2.05, 2.17])
    b = interpolation.Bilineaire(ds.lat.values, ds.lon.values, lat, lon)
    f = interpolation.forcages(ds, b, np.array([100.0, 200.0]))
    brut = 9 + (lat - 48) * 10 + (lon - 2) * 5
    np.testing.assert_allclose(f["t"][0], brut + [0, -0.65], atol=1e-4)
    assert f["ea"][0, 1] == pytest.approx(es_kpa(f["t"][0, 1]))       # plafonnée à saturation
    with pytest.raises(ValueError):
        interpolation.Bilineaire(ds.lat.values, ds.lon.values, np.array([49.0]), np.array([2.1]))


def test_physique():
    assert es_kpa(5) == pytest.approx(0.87, abs=0.005)
    assert 0.8 * es_kpa(5) == pytest.approx(0.70, abs=0.005)
    assert point_de_rosee(es_kpa(7.3)) == pytest.approx(7.3)
    clair, couvert = strd_brutsaert(5, 0.7, 0.0), strd_brutsaert(5, 0.7, 1.0)
    assert 230 < clair < 270 and 290 < couvert <= 5.670374e-8 * 278.15**4


def test_indices_openmeteo(cfg):
    sy, lats, sx, lons = openmeteo._indices(cfg)
    assert lats[0] <= 48.2 and lats[-1] >= 48.55 and lons[0] <= 2.35 and lons[-1] >= 2.9
    assert sy.start == 428 and lats[0] == 48.2


def test_openmeteo_corrige_la_conversion_du_rayonnement():
    # 3600 J/m² valent 1 W/m² moyen ; l'archive contient 3600 * 3600 / 1e7.
    assert 3600 * 3600 / 1e7 * openmeteo.CORRECTION_SSRD == pytest.approx(1.0)


def test_vent_100m_importe_s_il_est_present(tmp_path, cfg):
    f = c.ecrire_run(tmp_path / "r.grib")
    assert grib.importer(f, cfg).u100.isnull().all()
    with open(f, "ab") as g:
        for e in range(5):
            c.message(g, "100u", e, e, 8.0)
            c.message(g, "100v", e, e, -2.0)
    ds = grib.importer(f, cfg)
    np.testing.assert_allclose(ds.u100, 8, atol=1e-3)
    np.testing.assert_allclose(ds.v100, -2, atol=1e-3)
    np.testing.assert_allclose(ds.u10, 3, atol=1e-3)


def test_serie_vent_100m_pris_dans_un_autre_run(cfg):
    """Le run le plus récent n'a pas encore le vent à 100 m : celui du précédent sert."""
    for h in ("00", "03"):
        ds = _run(f"2026-01-01T{h}", 10)
        if h == "00":
            ds["u100"][:], ds["v100"][:] = 5, 0
        archive.ecrire(ds, archive.chemin_run(cfg, ds.attrs["run"], "openmeteo"))
    s = archive.serie(cfg)
    assert (s.u100[:7] == 5).all() and s.u100[7:].isnull().all()
    assert s.attrs["heures_manquantes"] == ["2026-01-01T00:00:00"]       # facultatif : pas un trou


def _run_zone(cfg, run):
    _, lat, _, lon = openmeteo._indices(cfg)
    f = lambda x: xr.DataArray(np.full((len(lat), len(lon)), float(x)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    champs = {n: {e: f(1) for e in range(4)} for n in ("t2m", "hr", "u10", "v10", "pluie", "ssrd", "nebulosite")}
    ds = archive.construire_run(pd.Timestamp(run), champs, f(100), "meteofrance")
    return archive.ecrire(ds, archive.chemin_run(cfg, run, "meteofrance"))


def test_completer_vent_100m(cfg, monkeypatch):
    complet, tardif, panne = (_run_zone(cfg, f"2026-01-01T{h}") for h in ("00", "03", "06"))
    with xr.open_dataset(complet) as d:                                    # archive d'avant l'ajout
        ancien = d.load().drop_vars(["u100", "v100"])
    ancien.to_netcdf(complet)

    def lire(_, chemin, sl):
        if "0300Z" in chemin:
            raise FileNotFoundError(chemin)
        if "0600Z" in chemin:
            raise OSError("réseau")
        forme = tuple(s.stop - s.start for s in sl)
        return np.broadcast_to(np.arange(4.0) + (10 if "_u_" in chemin else 20), (*forme, 4))

    monkeypatch.setattr(openmeteo, "_fs", lambda: None)
    monkeypatch.setattr(openmeteo, "_lire", lire)
    quand = pd.Timestamp("2026-01-01T09:00")
    assert openmeteo.completer_vent100(cfg, maintenant=quand) == 1
    ds = archive.lire(complet)
    assert ds.u100[:, 0, 0].values.tolist() == [10, 11, 12, 13] and ds.v100[2, 3, 3] == 22
    assert ds.u10.equals(ancien.u10) and ds.attrs["source"] == "meteofrance"
    assert archive.lire(tardif).u100.isnull().all() and archive.lire(panne).u100.isnull().all()
    monkeypatch.setattr(openmeteo, "_lire", lambda _, chemin, sl: lire(_, chemin.replace("0300Z", ""), sl))
    assert openmeteo.completer_vent100(cfg, maintenant=quand) == 1         # repris au passage suivant


def test_liste_meilleure_source_en_dernier(cfg):
    for src in ("meteofrance", "openmeteo"):
        archive.ecrire(_run("2026-01-01T00", 1, src), archive.chemin_run(cfg, "2026-01-01T00", src))
    assert archive.lister(cfg)[-1].stem.endswith("meteofrance")


def test_amorcage_ecrit_dans_le_fil_principal(cfg, monkeypatch):
    """HDF5 affiche de fausses erreurs quand un NetCDF est créé dans un autre fil."""
    import threading
    fils = []
    monkeypatch.setattr(openmeteo, "_fs", lambda: None)
    monkeypatch.setattr(openmeteo, "altitude", lambda *_: None)
    monkeypatch.setattr(openmeteo, "lire_run", lambda c, r, *_: xr.Dataset() if r.hour else "absent")
    monkeypatch.setattr(archive, "ecrire", lambda *_: fils.append(threading.current_thread()))
    etats = openmeteo.amorcer(cfg, 1, pd.Timestamp("2026-02-12T10:00"))
    assert etats == {"absent": 1, "archive": 8} and set(fils) == {threading.main_thread()}

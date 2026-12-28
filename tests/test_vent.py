import numpy as np
import pytest

from bleau import config, terrain, vent

CFG = config.charger()
R, C = CFG["vent"]["relief"], CFG["vent"]["couvert"]


# --- Relief : théorie linéaire ---

def _crete(H=10.0, L=100.0, res=10.0, n=601):
    x = (np.arange(n) - n // 2) * res
    return np.broadcast_to(H / (1 + (x / L) ** 2), (n, n)).copy(), n // 2


def test_crete_2d_gain_theorique():
    """Crête nord-sud : gain 2H/L au sommet par vent d'ouest comme d'est, nul par vent du sud."""
    z, c = _crete()
    champ = vent.perturbation(z, 10.0, 2.0)
    for az in (270, 90):
        s, t = champ(az)
        assert s[c, c] == pytest.approx(0.2, abs=0.01)
        assert s[c].min() < 0 and abs(t[c]).max() < 1e-3
    assert abs(champ(180)[0][c]).max() < 0.005


def test_terrain_plat_ou_en_pente_reguliere_sans_effet():
    y, x = np.mgrid[:200, :300]
    for z in (np.full((200, 300), 80.0), 80 + 0.3 * x - 0.2 * y):
        s, t = vent.perturbation(z, 10.0, 2.0)(250)
        assert abs(s).max() < 1e-5 and abs(t).max() < 1e-5


def test_vent_canalise_dans_une_vallee():
    """Vallée nord-sud, vent de sud-ouest : au fond, il se rapproche de l'axe ; sur une crête, il s'en écarte."""
    z, c = _crete()
    for signe, sens in ((-1, 1), (1, -1)):
        s, t = vent.perturbation(signe * z, 10.0, 2.0)(225)
        _, dev, _ = vent.facteur_relief(s, t, np.full_like(s, -5), np.zeros_like(s), R)
        # Vers le sud (180°) : l'azimut d'origine diminue au fond de la vallée.
        assert np.sign(dev[c, c]) == -sens and 1 < abs(dev[c, c]) < 15


# --- Relief : abri ---

def test_sx_marche_au_vent():
    z = np.zeros((101, 101), "float32")
    z[:, :40] = 20                                                    # plateau à l'ouest
    foret = np.zeros_like(z)
    foret[:, 40:50] = 1
    sx = lambda az: vent._sx(z, foret, 10.0, 0, 0, 0, 0, 101, 101, az, 20.0, 300.0)
    a, couvert = sx(270.0)
    # À 200 m de la dernière cellule haute (colonne 39), donc colonne 59.
    assert a[50, 59] == pytest.approx(np.degrees(np.arctan(20 / 200)), abs=0.05)
    assert couvert[50, 59] == pytest.approx(10 / 19, abs=0.02)        # colonnes 40 à 49 parmi 39 à 57
    assert sx(90.0)[0][50, 59] == 0 and sx(0.0)[0][50, 59] == 0
    assert a[50, 95] == 0                                             # au-delà de 300 m


def test_abri_plus_tot_en_foret_et_seuils():
    f = lambda sx, c: float(vent.facteur_relief(np.zeros(1), np.zeros(1), np.array([sx]), np.array([c]), R)[0][0])
    assert f(4, 1) == f(8, 0) == 1 and f(10, 1) == f(17, 0) == 0.25
    assert f(7, 1) == pytest.approx(0.625) and f(7, 0) == 1 and f(7, 1) < f(7, 0.5) < 1
    lin = lambda s: float(vent.facteur_relief(np.array([s]), np.zeros(1), np.zeros(1), np.zeros(1), R)[0][0])
    assert lin(3.0) == 1.6 and lin(-3.0) == 0.5


# --- Couvert ---

def test_profil_sous_couvert():
    assert vent.canopy_ratio(20, 20, 3) == pytest.approx(1)
    u = [vent.canopy_ratio(1.5, 20, p) for p in (0.5, 1, 2, 4)]
    assert all(a > b > 0 for a, b in zip(u, u[1:]))


def test_equilibre_ouvert_foret_et_raccord():
    ouvert, t = vent.rapport_ouvert(C), vent.table_foret(C)
    assert ouvert == pytest.approx(np.log(50) / np.log(100 / 0.03))
    eq = lambda h, fc, pai: float(vent.equilibre(np.array([h]), np.array([fc]), np.array([pai]), t, C)[0][0])
    assert eq(0.0, 0.0, 0.0) == eq(20.0, 0.1, 0.2) == eq(2.9, 1.0, 5.0) == pytest.approx(ouvert)
    assert eq(20.0, 0.9, 2.0) == pytest.approx(vent.rapport_foret(20.0, 2.0, C), rel=1e-4)
    assert eq(20.4, 0.9, 2.03) == pytest.approx(vent.rapport_foret(20.4, 2.03, C), rel=0.01)
    assert 0.03 <= eq(20.0, 0.9, 2.0) < eq(20.0, 0.3, 0.7) < ouvert
    assert eq(20.0, 1.0, 5.0) >= 0.03 - 1e-6


def test_pai_et_saison():
    assert vent.pai_ete(np.array([0.0, 0.5, 1.0]), C) == pytest.approx([0, 2 * np.log(2), 5])
    types = np.array([terrain.FEUILLU, terrain.RESINEUX, terrain.MIXTE, terrain.OUVERT])
    np.testing.assert_allclose(vent.part_hiver(types, C), [0.25, 1, 0.625, 0.625])


# --- Lisières ---

@pytest.mark.parametrize("az", [270, 0, 45, 200])
def test_lisieres_uniforme_inchange(az):
    req = np.full((60, 80), 0.3, "float32")
    r = vent._lisieres(req, np.full_like(req, 50), np.full_like(req, 20), *vent._sens(az), 10.0, 0, 0, 60, 80)
    np.testing.assert_allclose(r, 0.3, atol=1e-6)


@pytest.mark.parametrize("az,axe,retourne", [(270, 1, False), (90, 1, True), (0, 0, False), (180, 0, True)])
def test_lisieres_relaxation_dans_le_sens_du_vent(az, axe, retourne):
    """Ouvert, forêt, ouvert : R garde la mémoire de l'amont avec la bonne longueur, dans les quatre sens."""
    n, foret = 120, slice(40, 80)
    req, lam, h = (np.full((n, n), v, "float32") for v in (0.5, 0, 0))
    req[:, foret], lam[:, foret], h[:, foret] = 0.1, 100, 20
    if axe == 0:
        req, lam, h = req.T, lam.T, h.T
    if retourne:
        req, lam, h = (np.flip(a, axe) for a in (req, lam, h))
    r = vent._lisieres(*(np.ascontiguousarray(a) for a in (req, lam, h)), *vent._sens(az), 10.0, 0, 0, n, n)
    if retourne:
        r = np.flip(r, axe)
    r = (r if axe == 1 else r.T)[n // 2]
    np.testing.assert_allclose(r[:39], 0.5, atol=1e-5)
    # Entre deux colonnes, la rotation peut décaler la lisière d'une cellule au plus.
    dans = 0.1 + 0.4 * np.exp(-10 * (np.arange(40) + 1) / 100)
    assert (np.abs(r[42:78] - dans[2:38]) < 0.4 * 0.1 * 1.01 + 1e-3).all()
    sortie = 0.5 + (r[79] - 0.5) * np.exp(-10 * np.arange(41) / 80)      # 4 x 20 m
    assert (np.abs(r[82:118] - sortie[3:39]) < 0.05).all() and r[82] < 0.3


def test_lisieres_vent_oblique():
    """Même relaxation quand la grille est tournée : lisière en diagonale, vent perpendiculaire."""
    n = 160
    y, x = np.mgrid[:n, :n]
    d = ((x - y) / np.sqrt(2)) * 10.0                                   # distance vers le nord-est
    foret = d > 0
    req = np.where(foret, 0.1, 0.5).astype("float32")
    r = vent._lisieres(req, np.where(foret, 100, 0).astype("float32"), np.where(foret, 20, 0).astype("float32"),
                       *vent._sens(225), 10.0, 0, 0, n, n)
    ok = (d > 30) & (d < 400) & (np.abs(x + y - n) < 60)
    np.testing.assert_allclose(r[ok], 0.1 + 0.4 * np.exp(-d[ok] / 100), atol=0.03)
    np.testing.assert_allclose(r[(d < -30)], 0.5, atol=1e-4)


# --- Chaîne ---

def test_moyenne_vers_la_sortie():
    a = np.arange(100, dtype="float32").reshape(10, 10)
    b = vent._vers_sortie(a, 10, 25)
    assert b.shape == (4, 4) and b.mean() == pytest.approx(a.mean())
    assert b[0, 0] == pytest.approx((np.repeat(np.repeat(a, 2, 0), 2, 1)[:5, :5]).mean())


def test_facteurs_sur_terrain_plat():
    """Plaine : 1 et 0,48 partout. Forêt de feuillus : bien plus de vent sans feuilles."""
    n, m, mz = 50, 50, 200
    f = lambda v: np.full((n + 2 * m,) * 2, v, "float32")
    src = dict(res=10, z=np.full((n + 2 * mz,) * 2, 80.0), marge_z=2000, marge_couvert=500, h=f(0), fc=f(0),
               fc_pixel=f(0), type=np.full((n + 2 * m,) * 2, terrain.FEUILLU, "uint8"))
    cfg = {**CFG, "vent": {**CFG["vent"], "directions": 4}}
    r = vent.facteurs(src, cfg, 25)
    assert set(r) == set(vent.COUCHES) and r["f_relief"].shape == (4, 20, 20)
    np.testing.assert_allclose(r["f_relief"], 1, atol=1e-5)
    np.testing.assert_allclose(r["deviation"], 0, atol=1e-3)
    np.testing.assert_allclose(r["couvert_ete"], vent.rapport_ouvert(C), rtol=1e-5)
    src |= dict(h=f(20), fc=f(0.8), fc_pixel=f(0.8))
    src["fc"][:3] = np.nan                                             # hauteur non publiée : reprise du voisin
    r = vent.facteurs(src, cfg, 25)
    assert r["couvert_hiver"].mean() > 1.5 * r["couvert_ete"].mean()
    np.testing.assert_allclose(r["couvert_ete"], r["couvert_ete"][0, 0, 0], rtol=1e-4)
    assert max(r["pente_ete"].max(), r["pente_hiver"].max()) < 1e-3        # sol plat : aucune poussée


# --- Pente au vent sous les arbres ---

def _facteurs_crete(fc=0.9, pente_reguliere=0.0, H=40.0, **relief):
    """Crête est-ouest de demi-largeur 150 m, sous 18 m de feuillus. Vents de nord, est, sud, ouest."""
    n, m, mz = 100, 50, 200
    y = (np.arange(n + 2 * mz) - (n + 2 * mz - 1) / 2) * 10.0                 # vers le sud
    z = np.broadcast_to((H / (1 + (y / 150) ** 2) + pente_reguliere * y)[:, None], (len(y),) * 2)
    f = lambda v: np.full((n + 2 * m,) * 2, v, "float32")
    src = dict(res=10, z=z, marge_z=2000, marge_couvert=500, h=f(18 if fc else 0), fc=f(fc), fc_pixel=f(fc),
               type=np.full((n + 2 * m,) * 2, terrain.FEUILLU, "uint8"))
    cfg = {**CFG, "vent": {**CFG["vent"], "directions": 4, "relief": {**R, **relief}}}
    return {k: v.mean(2) for k, v in vent.facteurs(src, cfg, 25).items()}      # (direction, ligne du nord au sud)


def test_pente_au_vent_ventilee_sous_les_arbres():
    """Le vent sous les arbres est le plus fort sur la pente au vent, avant la crête, et suit le vent qui tourne."""
    r = _facteurs_crete()
    total = np.sqrt((r["f_relief"] * r["couvert_ete"]) ** 2 + r["pente_ete"] ** 2)
    nord, sud = slice(12, 18), slice(22, 28)                                   # versants, crête entre 19 et 20
    for d, au_vent, abrite in ((2, sud, nord), (0, nord, sud)):
        assert total[d, au_vent].min() > 3 * r["couvert_ete"].max()            # bien plus que sur du plat
        assert total[d, au_vent].min() > 3 * total[d, abrite].max()
        assert r["pente_ete"][d, abrite].max() < 0.02
    assert 21 <= total[2].argmax() <= 25 and 14 <= total[0].argmax() <= 18
    np.testing.assert_allclose(r["pente_ete"][0], r["pente_ete"][2][::-1], atol=1e-3)
    assert r["pente_ete"][[1, 3]].max() < 0.02                                 # vent le long de la crête
    assert (r["pente_hiver"][2, sud] > r["pente_ete"][2, sud]).all()           # moins de feuilles, moins de frein


def test_pente_sans_effet_hors_foret_sur_pente_reguliere_ou_sans_pression():
    for r in (_facteurs_crete(fc=0.0), _facteurs_crete(pression=0.0), _facteurs_crete(H=0.0, pente_reguliere=0.2)):
        assert max(r["pente_ete"].max(), r["pente_hiver"].max()) < 2e-3


def test_pente_pas_plus_que_le_terrain_ouvert():
    r = _facteurs_crete(H=120.0, pression=5.0)
    total = np.sqrt((r["f_relief"] * r["couvert_hiver"]) ** 2 + r["pente_hiver"] ** 2)
    assert r["pente_hiver"].max() > 0.4 and total.max() <= R["lin_max"] * vent.rapport_ouvert(C) + 1e-3


def test_pousse_equilibre_et_inertie():
    """Gain qui croît régulièrement : u² = Lc ds/dx, atteint sur la longueur Lc / 2 après l'entrée en forêt."""
    n, lc = 120, 60.0
    s = np.broadcast_to(np.arange(n) * 10.0 * 1e-3, (n, n))                    # vers l'est
    foret = np.zeros((n, n), bool)
    foret[:, 40:] = True
    u2 = vent.pousse(s, np.full((n, n), lc), foret, 10.0, vent._sens(270), (0, 0, n, n))[n // 2]
    assert (u2[:39] == 0).all() and u2[80] == pytest.approx(lc * 1e-3, rel=1e-3)
    attendu = lc * 1e-3 * (1 - np.exp(-10 * (np.arange(20) + 1) / (lc / 2)))
    assert (u2[42:58] >= attendu[1:17] - 1e-3).all() and (u2[42:58] <= attendu[3:19] + 1e-3).all()
    assert vent.pousse(s, np.full((n, n), lc), foret, 10.0, vent._sens(90), (0, 0, n, n)).max() == 0

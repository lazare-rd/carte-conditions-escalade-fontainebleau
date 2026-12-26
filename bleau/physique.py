"""Formules thermodynamiques partagées. Températures en °C, sauf suffixe _K."""
import numpy as np

SIGMA = 5.670374e-8
ZERO_K = 273.15


def es_kpa(t_c):
    """Pression de vapeur saturante (kPa), formule de la spec."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def point_de_rosee(ea_kpa):
    """Inverse exact de es_kpa (°C)."""
    x = np.log(np.maximum(ea_kpa, 1e-6) / 0.6108)
    return 237.3 * x / (17.27 - x)


def strd_brutsaert(t_c, ea_kpa, nebulosite):
    """Infrarouge descendant estimé (W/m²).

    Ciel clair : Brutsaert (1975), eps = 1.24 (e_hPa / T_K)^(1/7).
    Nuages : facteur 1 + 0.22 c^2.75 (Brutsaert 1982), émissivité plafonnée à 1.
    """
    t_k = t_c + ZERO_K
    eps = 1.24 * (10 * ea_kpa / t_k) ** (1 / 7) * (1 + 0.22 * nebulosite**2.75)
    return np.minimum(eps, 1.0) * SIGMA * t_k**4

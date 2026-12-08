"""Repères du jour J pour le Keno : la zone habituelle de chaque critère d'une grille de 10 numéros.

Un tirage Keno sort 20 numéros, une grille en compte 10 : la « grille du tirage » n'existe pas. On prend donc,
pour chaque vrai tirage publié avant la date T, des grilles de 10 numéros choisies parmi ses 20 numéros (des
grilles qui auraient fait 10 bons numéros ce jour-là), et on mesure sur elles chaque critère du générateur, comme
sur une grille jouée à la date T : forme (pairs, bas, suites, dizaines, somme) et passé (nombre de tirages à k
bons numéros et meilleur score, contre les AUTRES tirages d'avant T). Les mêmes mesures sur des grilles au
hasard servent de comparaison. Zone habituelle : du 10e au 90e centile (80 % des grilles).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional, Tuple

import numpy as np

from .moteur import Historique, numeros_de

CENTILES = (10, 90)
TAILLE = 10

CRITERES: Dict[str, str] = {
    "pairs": "Numéros pairs",
    "bas": "Numéros bas (1 à 28)",
    "consecutifs": "Paires de numéros qui se suivent",
    "dizaines": "Dizaines couvertes",
    "somme": "Somme des numéros",
    "max": "Meilleur score sur un tirage passé (bons numéros)",
    **{f"k{k}": f"Tirages passés à {k} bon{'s' if k > 1 else ''} numéro{'s' if k > 1 else ''}"
       for k in range(TAILLE, -1, -1)},
}


@dataclass(frozen=True)
class Zone:
    moyenne: float
    bas: int
    haut: int

    @property
    def plage(self) -> Tuple[int, int]:
        return (self.bas, self.haut)


@dataclass
class ReperesKeno:
    reference: date
    nb_tirages: int
    tirages: Dict[str, Zone]        # grilles prises dans les vrais tirages
    hasard: Dict[str, Zone]         # grilles au hasard


def _zone(v) -> Zone:
    v = np.asarray(v, dtype=float)
    a, b = np.percentile(v, CENTILES)
    return Zone(float(v.mean()), int(np.floor(a)), int(np.ceil(b)))


def _mesures(g: np.ndarray, oh_passe: np.ndarray, exclure: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """g : (n, 10) grilles triées ; oh_passe : (N, 57) tirages d'avant T ; exclure : indice du tirage d'origine."""
    out = {"pairs": (g % 2 == 0).sum(1), "bas": (g <= 28).sum(1),
           "consecutifs": (np.diff(g, axis=1) == 1).sum(1), "somme": g.sum(1)}
    diz = g // 10
    out["dizaines"] = np.array([len(set(r)) for r in diz])
    oh = np.zeros((len(g), 57), dtype=np.float32)
    oh[np.arange(len(g))[:, None], g] = 1
    m = (oh @ oh_passe.T).astype(np.int64)                       # (n, N) bons numéros par tirage passé
    if exclure is not None:
        m[np.arange(len(g)), exclure] = -1
    out["max"] = m.max(1) if m.shape[1] else np.zeros(len(g), dtype=np.int64)
    for k in range(g.shape[1] + 1):
        out[f"k{k}"] = (m == k).sum(1)
    return out


def calculer(h: Historique, T: date, par_tirage: int = 30, graine: int = 12345, taille: int = TAILLE) -> ReperesKeno:
    rng = np.random.default_rng(graine)
    fin = h.avant(T)
    if fin < 2:
        return ReperesKeno(T, fin, {}, {})
    tirages = [np.array(numeros_de(h.masques[i]), dtype=np.int64) for i in range(fin)]
    oh = np.zeros((fin, 57), dtype=np.float32)
    for i, t in enumerate(tirages):
        oh[i, t] = 1
    g, orig = [], []
    for i, t in enumerate(tirages):
        for _ in range(par_tirage):
            g.append(np.sort(rng.choice(t, taille, replace=False)))
            orig.append(i)
    g, orig = np.array(g), np.array(orig)
    gh = np.sort(np.argsort(rng.random((len(g), 56)), axis=1)[:, :taille] + 1, axis=1)
    mt, mh = _mesures(g, oh, orig), _mesures(gh, oh)
    return ReperesKeno(T, fin, {k: _zone(v) for k, v in mt.items()}, {k: _zone(v) for k, v in mh.items()})


def reglages_generateur(r: ReperesKeno) -> Dict[str, object]:
    """Valeurs des réglages du générateur Keno (clés kg_...) pour la zone des vrais tirages."""
    z = r.tirages
    if not z:
        return {}
    out: Dict[str, object] = {
        "kg_parite2": "Choisir (un nombre ou un intervalle)", "kg_pairs_plage": z["pairs"].plage,
        "kg_bas_mode2": "Choisir (un nombre ou un intervalle)", "kg_bas_plage": z["bas"].plage,
        "kg_consec2": "intervalle", "kg_consec_plage": (z["consecutifs"].bas, min(9, z["consecutifs"].haut)),
        "kg_diz_mode": "Choisir", "kg_diz": (max(1, z["dizaines"].bas), min(6, z["dizaines"].haut)),
        "kg_somme_mode": "Choisir une plage",
        "kg_somme": (max(55, min(515, z["somme"].bas)), min(515, max(55, z["somme"].haut))),
        "kg_max2": "Choisir (de … à …)", "kg_max_plage": (min(10, z["max"].bas), min(10, z["max"].haut)),
    }
    for k in range(TAILLE + 1):
        if f"k{k}" not in z:
            continue
        zk = z[f"k{k}"]
        if zk.haut == 0 and k >= 8:
            out[f"kg_mode_{k}"], out[f"kg_n_{k}"] = "Exactement", 0
        else:
            out[f"kg_mode_{k}"], out[f"kg_min_{k}"], out[f"kg_max_{k}"] = "Entre", min(400, zk.bas), min(400, zk.haut)
    return out

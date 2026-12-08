"""Règles d'EuroMillions : tout vient de config/euromillions.yaml, rien n'est écrit en dur ici."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

RACINE = Path(__file__).resolve().parent.parent
FICHIER_REGLES = RACINE / "config" / "euromillions.yaml"

# Les 18 combinaisons (bons numéros, bonnes étoiles), de la plus forte à la plus faible
COMBOS = [(k, s) for k in range(5, -1, -1) for s in (2, 1, 0)]


def cle(k: int, s: int) -> str:
    return f"{k}+{s}"


def couple(txt: str) -> Tuple[int, int]:
    a, b = str(txt).split("+")
    return int(a), int(b)


def nom_combo(k: int, s: int) -> str:
    n = f"{k} bon{'s' if k > 1 else ''} numéro{'s' if k > 1 else ''}"
    e = f"{s} bonne{'s' if s > 1 else ''} étoile{'s' if s > 1 else ''}" if s else "aucune étoile"
    return f"{n} + {e}"


@dataclass(frozen=True)
class Seuils:
    t4: int
    t5: int
    reference: date
    nom: str = "Personnalisé"


@dataclass(frozen=True)
class ReglesEM:
    brut: dict

    # --- jeu -----------------------------------------------------------------
    @property
    def nom(self) -> str:
        return str(self.brut["jeu"]["nom"])

    @property
    def date_debut(self) -> date:
        return date.fromisoformat(str(self.brut["jeu"]["date_debut"]))

    @property
    def numeros_total(self) -> int:
        return int(self.brut["jeu"]["numeros_total"])

    @property
    def numeros_tires(self) -> int:
        return int(self.brut["jeu"]["numeros_tires"])

    @property
    def etoiles_tirees(self) -> int:
        return int(self.brut["jeu"]["etoiles_tirees"])

    @property
    def etoiles_max(self) -> int:
        return max(int(p["total"]) for p in self.brut["etoiles"])

    def _periode(self, liste: list, jour: date) -> dict:
        choisi = liste[0]
        for p in sorted(liste, key=lambda p: str(p["debut"])):
            if date.fromisoformat(str(p["debut"])) <= jour:
                choisi = p
        return choisi

    def nb_etoiles(self, jour: date) -> int:
        """Nombre d'étoiles en jeu à cette date (9, 11 ou 12)."""
        return int(self._periode(self.brut["etoiles"], jour)["total"])

    def jours_tirage(self, jour: date) -> List[int]:
        return [int(j) for j in self._periode(self.brut["calendrier"], jour)["jours"]]

    @property
    def heure_limite_jeu(self) -> str:
        return str(self.brut["jeu"]["heure_limite_jeu"])

    @property
    def heure_tirage(self) -> str:
        return str(self.brut["jeu"]["heure_tirage"])

    @property
    def heure_resultats(self) -> str:
        return str(self.brut["jeu"]["heure_resultats"])

    @property
    def mise(self) -> float:
        return float(self.brut["mise"])

    @property
    def prix_etoile_plus(self) -> float:
        return float(self.brut["etoile_plus"])

    # --- combinaisons --------------------------------------------------------
    def combinaisons(self, nb_etoiles: Optional[int] = None) -> int:
        e = nb_etoiles or self.etoiles_max
        return comb(self.numeros_total, self.numeros_tires) * comb(e, self.etoiles_tirees)

    def multiples_possibles(self) -> Dict[int, List[int]]:
        return {int(k): [int(x) for x in v] for k, v in self.brut["grilles_multiples"]["possibles"].items()}

    def verifier_multiple(self, nb_numeros: int, nb_etoiles: int) -> None:
        p = self.multiples_possibles()
        if nb_numeros not in p:
            raise ValueError(f"Une grille contient de {min(p)} à {max(p)} numéros")
        if nb_etoiles not in p[nb_numeros]:
            raise ValueError(f"Avec {nb_numeros} numéros, on peut cocher {min(p[nb_numeros])} à "
                             f"{max(p[nb_numeros])} étoiles")

    def nb_grilles_simples(self, nb_numeros: int, nb_etoiles: int) -> int:
        return comb(nb_numeros, self.numeros_tires) * comb(nb_etoiles, self.etoiles_tirees)

    def prix(self, nb_numeros: int = 5, nb_etoiles: int = 2, etoile_plus: bool = False) -> float:
        self.verifier_multiple(nb_numeros, nb_etoiles)
        n = self.nb_grilles_simples(nb_numeros, nb_etoiles)
        return n * (self.mise + (self.prix_etoile_plus if etoile_plus else 0.0))

    # --- rangs ---------------------------------------------------------------
    def rangs(self, jour: Optional[date] = None) -> Dict[int, Tuple[int, int]]:
        """{numéro du rang: (bons numéros, bonnes étoiles)} en vigueur à cette date (aujourd'hui par défaut)."""
        p = self._periode(self.brut["rangs"], jour or date.today())
        return {i + 1: couple(c) for i, c in enumerate(p["liste"])}

    def rang(self, k: int, s: int, jour: Optional[date] = None) -> Optional[int]:
        for r, c in self.rangs(jour).items():
            if c == (k, s):
                return r
        return None

    def combos_gagnants(self, jour: Optional[date] = None) -> List[Tuple[int, int]]:
        return list(self.rangs(jour).values())

    def libelle_rang(self, k: int, s: int, jour: Optional[date] = None) -> str:
        r = self.rang(k, s, jour)
        return (f"Rang {r} · " if r else "") + f"{k} numéro{'s' if k > 1 else ''} + {s} étoile{'s' if s > 1 else ''}"

    @property
    def debut_etoile_plus(self) -> date:
        return date.fromisoformat(str(self.brut["etoile_plus_rangs"]["debut"]))

    def rangs_etoile_plus(self) -> Dict[int, Tuple[int, int]]:
        return {i + 1: couple(c) for i, c in enumerate(self.brut["etoile_plus_rangs"]["liste"])}

    def rang_etoile_plus(self, k: int, s: int) -> Optional[int]:
        for r, c in self.rangs_etoile_plus().items():
            if c == (k, s):
                return r
        return None

    def gain_indicatif(self, k: int, s: int) -> float:
        return float((self.brut.get("bareme_indicatif") or {}).get(cle(k, s), 0.0))

    def probabilite(self, k: int, s: int, nb_etoiles: Optional[int] = None) -> float:
        """Probabilité exacte d'avoir k bons numéros et s bonnes étoiles avec une grille simple."""
        n, t = self.numeros_total, self.numeros_tires
        e, te = nb_etoiles or self.etoiles_max, self.etoiles_tirees
        pn = comb(t, k) * comb(n - t, t - k) / comb(n, t)
        pe = comb(te, s) * comb(e - te, te - s) / comb(e, te)
        return pn * pe

    def probabilite_rang(self, k: int, s: int) -> float:
        return self.probabilite(k, s)

    # --- seuils de rareté ------------------------------------------------------
    def seuils(self, reference: date, t4: Optional[int] = None, t5: Optional[int] = None,
               nom: str = "Personnalisé") -> Seuils:
        r = self.brut["rarete"]
        return Seuils(int(r["t4"] if t4 is None else t4), int(r["t5"] if t5 is None else t5), reference, nom)

    @property
    def novembre(self) -> Tuple[int, int]:
        n = self.brut["rarete"]["novembre"]
        return int(n["t4"]), int(n["t5"])

    # --- calendrier --------------------------------------------------------------
    def est_jour_de_tirage(self, jour: date) -> bool:
        return jour >= self.date_debut and jour.weekday() in self.jours_tirage(jour)

    def jours_de_tirage(self, debut: date, fin: date) -> List[date]:
        jours, j = [], max(debut, self.date_debut)
        while j <= fin:
            if self.est_jour_de_tirage(j):
                jours.append(j)
            j += timedelta(days=1)
        return jours

    def prochain_jour_de_tirage(self, apres: date, inclus: bool = True) -> date:
        j = apres if inclus else apres + timedelta(days=1)
        while not self.est_jour_de_tirage(j):
            j += timedelta(days=1)
        return j

    @property
    def debut_suivi_petite_etoile(self) -> date:
        return date.fromisoformat(str(self.brut["suivi_petite_etoile"]["debut"]))


def charger_regles(chemin: Path | str = FICHIER_REGLES) -> ReglesEM:
    with open(chemin, encoding="utf-8") as f:
        return ReglesEM(yaml.safe_load(f))

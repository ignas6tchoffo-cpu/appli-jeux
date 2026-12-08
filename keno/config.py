"""Chargement des règles du jeu et calcul des gains.

Toutes les règles viennent de config/regles.yaml : rien n'est écrit en dur ici.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent.parent
FICHIER_REGLES = RACINE / "config" / "regles.yaml"


@dataclass(frozen=True)
class Regles:
    brut: dict

    # --- jeu -----------------------------------------------------------
    @property
    def numeros_total(self) -> int:
        return int(self.brut["jeu"]["numeros_total"])

    @property
    def numeros_tires(self) -> int:
        return int(self.brut["jeu"]["numeros_tires"])

    @property
    def date_debut(self) -> str:
        return str(self.brut["jeu"]["date_debut"])

    @property
    def heure_limite_jeu(self) -> str:
        return str(self.brut["jeu"]["heure_limite_jeu"])

    @property
    def heure_resultats(self) -> str:
        return str(self.brut["jeu"]["heure_resultats"])

    @property
    def formules(self) -> list[int]:
        """Nombres de numéros qu'on peut cocher (4 à 10)."""
        return sorted(int(k) for k in self.brut["gains"])

    # --- mises et multiplicateur ----------------------------------------
    @property
    def mises(self) -> list[float]:
        return [float(m) for m in self.brut["mises"]["possibles"]]

    @property
    def valeurs_multiplicateur(self) -> list[int]:
        return [int(v) for v in self.brut["multiplicateur"]["valeurs"]]

    @property
    def probas_multiplicateur(self) -> dict[int, float]:
        return {int(k): float(v) for k, v in self.brut["multiplicateur"]["probabilites"].items()}

    @property
    def multiplicateur_sur_gain_zero(self) -> bool:
        return bool(self.brut["multiplicateur"]["applique_au_gain_zero"])

    # --- gains -----------------------------------------------------------
    def table_gains(self, coches: int) -> dict[int, float]:
        """Lots pour 1 € de mise : {numéros trouvés: euros}."""
        table = self.brut["gains"].get(coches) or self.brut["gains"].get(str(coches))
        if table is None:
            raise ValueError(f"Formule à {coches} numéros inconnue (possibles : {self.formules})")
        return {int(k): float(v) for k, v in table.items()}

    def gain(self, coches: int, trouves: int, mise: float = 1.0,
             multiplicateur: int | None = None) -> float:
        """Gain d'une grille.

        coches : nombre de numéros cochés (4 à 10)
        trouves : nombre de bons numéros
        mise : mise de la grille, hors option (1, 2, 3, 5 ou 10 €)
        multiplicateur : coefficient du tirage si l'option est jouée, sinon None
        """
        if not 0 <= trouves <= coches:
            raise ValueError("Nombre de bons numéros impossible")
        if mise not in self.mises:
            raise ValueError(f"Mise {mise} € non autorisée (possibles : {self.mises})")
        base = self.table_gains(coches).get(trouves, 0.0) * mise
        if multiplicateur is None or base == 0:
            return base
        if multiplicateur not in self.valeurs_multiplicateur:
            raise ValueError(f"Multiplicateur {multiplicateur} inconnu")
        if trouves == 0 and not self.multiplicateur_sur_gain_zero:
            return base
        return base * multiplicateur

    def cout(self, mise: float = 1.0, avec_multiplicateur: bool = False) -> float:
        """Coût d'une grille pour un tirage : l'option coûte autant que la mise."""
        if mise not in self.mises:
            raise ValueError(f"Mise {mise} € non autorisée (possibles : {self.mises})")
        return mise * (2 if avec_multiplicateur else 1)

    # --- probabilités théoriques -----------------------------------------
    def probabilite(self, coches: int, trouves: int) -> float:
        """Probabilité d'avoir exactement `trouves` bons numéros sur `coches`."""
        n, t = self.numeros_total, self.numeros_tires
        return comb(coches, trouves) * comb(n - coches, t - trouves) / comb(n, t)

    def taux_de_retour(self, coches: int, avec_multiplicateur: bool = False) -> float:
        """Part moyenne des mises rendue aux joueurs (entre 0 et 1)."""
        attendu = sum(g * self.probabilite(coches, k) for k, g in self.table_gains(coches).items())
        if not avec_multiplicateur:
            return attendu
        p = self.probas_multiplicateur
        moyenne_mult = sum(v * q for v, q in p.items()) / sum(p.values())
        return attendu * moyenne_mult / 2


def charger_regles(chemin: Path | str = FICHIER_REGLES) -> Regles:
    with open(chemin, encoding="utf-8") as f:
        return Regles(yaml.safe_load(f))

"""Lecture des réglages du Quinté+ (config/quinte.yaml)."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict

import yaml

RACINE = Path(__file__).resolve().parent.parent
FICHIER = RACINE / "config" / "quinte.yaml"
DONNEES = RACINE / "donnees"


class Regles:
    """Accès simple aux réglages : R.valeur("api", "base") ou R.paris["QUINTE_PLUS"]."""

    def __init__(self, donnees: Dict[str, Any]):
        self.d = donnees

    def valeur(self, *cles, defaut=None):
        x: Any = self.d
        for c in cles:
            if not isinstance(x, dict) or c not in x:
                return defaut
            x = x[c]
        return x

    @property
    def paris(self) -> Dict[str, dict]:
        return self.d.get("paris", {})

    def mise_base(self, pari: str, canal: str = "pdv") -> float:
        p = self.paris.get((pari[2:] if pari.startswith("E_") else pari), {})
        return float(p.get("internet" if canal == "internet" else "pdv", 0) or 0)

    def nom_pari(self, pari: str) -> str:
        cle = pari[2:] if pari.startswith("E_") else pari
        autres = self.d.get("noms_autres_paris") or {}
        return self.paris.get(cle, {}).get("nom") or autres.get(cle) or cle.replace("_", " ").capitalize()

    def date(self, *cles) -> date:
        return date.fromisoformat(str(self.valeur(*cles)))

    @property
    def couleur(self) -> str:
        return self.valeur("jeu", "couleur", defaut="#0b7a5e")


def charger_regles(chemin: Path = FICHIER) -> Regles:
    with open(chemin, encoding="utf-8") as f:
        return Regles(yaml.safe_load(f) or {})

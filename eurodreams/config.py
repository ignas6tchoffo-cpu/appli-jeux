"""Règles d'EuroDreams : tout vient de config/eurodreams.yaml, rien n'est écrit en dur ici."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import comb, floor
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent.parent
FICHIER_REGLES = RACINE / "config" / "eurodreams.yaml"


def arrondi(x: float) -> int:
    """Arrondi à l'entier le plus proche (0,5 arrondi vers le haut)."""
    return int(floor(x + 0.5))


@dataclass(frozen=True)
class Seuils:
    t4: int
    t5: int
    reference: date
    manuel: bool
    d_ed: int = 0
    d_em: int = 0


@dataclass(frozen=True)
class ReglesED:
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
    def dreams_total(self) -> int:
        return int(self.brut["jeu"]["dreams_total"])

    @property
    def jours_tirage(self) -> list[int]:
        return [int(j) for j in self.brut["jeu"]["jours_tirage"]]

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

    # --- combinaisons --------------------------------------------------------
    @property
    def combinaisons(self) -> int:
        return comb(self.numeros_total, self.numeros_tires) * self.dreams_total

    def multiples_possibles(self) -> dict[int, list[int]]:
        return {int(k): [int(x) for x in v] for k, v in self.brut["grilles_multiples"]["possibles"].items()}

    def verifier_multiple(self, nb_numeros: int, nb_dreams: int) -> None:
        p = self.multiples_possibles()
        if nb_numeros not in p:
            raise ValueError(f"Une grille contient de {min(p)} à {max(p)} numéros")
        if nb_dreams not in p[nb_numeros]:
            raise ValueError(f"Avec {nb_numeros} numéros, on peut cocher {min(p[nb_numeros])} à "
                             f"{max(p[nb_numeros])} N°Dream")

    def nb_grilles_simples(self, nb_numeros: int, nb_dreams: int) -> int:
        return comb(nb_numeros, self.numeros_tires) * nb_dreams

    def prix(self, nb_numeros: int = 6, nb_dreams: int = 1) -> float:
        self.verifier_multiple(nb_numeros, nb_dreams)
        return self.nb_grilles_simples(nb_numeros, nb_dreams) * self.mise

    # --- rangs et barème -----------------------------------------------------
    @property
    def rangs(self) -> dict[int, dict]:
        return {int(k): v for k, v in self.brut["rangs"].items()}

    def rang(self, bons: int, dream_ok: bool) -> int | None:
        """Rang obtenu avec `bons` numéros et le N°Dream trouvé ou non (None = perdant)."""
        for r, d in sorted(self.rangs.items()):
            if bons == int(d["numeros"]) and (d["dream"] is None or bool(d["dream"]) == dream_ok):
                return r
        return None

    def bareme(self, jour: date) -> dict:
        """Barème en vigueur à cette date."""
        choisi = None
        for b in sorted(self.brut["baremes"], key=lambda b: str(b["debut"])):
            if date.fromisoformat(str(b["debut"])) <= jour:
                choisi = b
        return choisi or self.brut["baremes"][0]

    def rente(self, rang: int, jour: date) -> dict | None:
        b = self.bareme(jour)
        return b.get(f"rente_rang{rang}")

    def gain_bareme(self, rang: int, jour: date) -> float:
        """Montant du barème pour un rang : capital équivalent pour les rentes (mensualité × 12 × années)."""
        b = self.bareme(jour)
        rente = b.get(f"rente_rang{rang}")
        if rente:
            return float(rente["mensualite"]) * 12 * float(rente["annees"])
        if rang in (b.get("fixe") or {}):
            return float(b["fixe"][rang])
        return float((b.get("estimation") or {}).get(rang, 0.0))

    def est_rente(self, rang: int) -> bool:
        return rang in (1, 2)

    def probabilite_rang(self, rang: int) -> float:
        """Probabilité exacte d'un rang pour une grille simple."""
        d = self.rangs[rang]
        n, t, k = self.numeros_total, self.numeros_tires, int(d["numeros"])
        p = comb(t, k) * comb(n - t, t - k) / comb(n, t)
        if d["dream"] is True:
            p /= self.dreams_total
        elif d["dream"] is False:
            p *= (self.dreams_total - 1) / self.dreams_total
        return p

    def part_mises_gagnants(self, jour: date) -> float | None:
        v = self.bareme(jour).get("part_mises_gagnants")
        return None if v in (None, "") else float(v)

    # --- seuils de rareté (section 5) -------------------------------------------
    def seuils(self, reference: date, annees_4: float | None = None, annees_5: float | None = None,
               depart_em: date | None = None, manuel: bool | None = None,
               t4: int | None = None, t5: int | None = None) -> Seuils:
        r = self.brut["rarete"]
        manuel = bool(r["mode_manuel"]) if manuel is None else manuel
        if manuel:
            return Seuils(int(t4 if t4 is not None else r["t4_manuel"]),
                          int(t5 if t5 is not None else r["t5_manuel"]), reference, True)
        a4 = float(r["annees_4"] if annees_4 is None else annees_4)
        a5 = float(r["annees_5"] if annees_5 is None else annees_5)
        em = depart_em or date.fromisoformat(str(r["depart_euromillions"]))
        d_ed = (reference - self.date_debut).days
        d_em = (reference - em).days
        if d_em <= 0 or d_ed < 0:
            return Seuils(0, 0, reference, False, max(d_ed, 0), max(d_em, 0))
        return Seuils(arrondi(a4 * 365.25 / d_em * d_ed), arrondi(a5 * 365.25 / d_em * d_ed),
                      reference, False, d_ed, d_em)

    # --- calendrier --------------------------------------------------------------
    def est_jour_de_tirage(self, jour: date) -> bool:
        return jour.weekday() in self.jours_tirage

    def jours_de_tirage(self, debut: date, fin: date) -> list[date]:
        jours, j = [], debut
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


def charger_regles(chemin: Path | str = FICHIER_REGLES) -> ReglesED:
    with open(chemin, encoding="utf-8") as f:
        return ReglesED(yaml.safe_load(f))

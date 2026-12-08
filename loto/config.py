"""Règles du Loto : tout vient de config/loto.yaml, rien n'est écrit en dur ici."""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

RACINE = Path(__file__).resolve().parent.parent
FICHIER_REGLES = RACINE / "config" / "loto.yaml"
A_VERIFIER = "À_VÉRIFIER"

# Les 12 combinaisons (bons numéros, Chance trouvé 1/0), de la plus forte à la plus faible
COMBOS = [(k, c) for k in range(5, -1, -1) for c in (1, 0)]


def nom_combo(k: int, c: int) -> str:
    n = f"{k} bon{'s' if k > 1 else ''} numéro{'s' if k > 1 else ''}"
    return n + (" + Chance" if c else " sans la Chance")


def court(k: int, c: int) -> str:
    return f"{k}+{'C' if c else '0'}"


def moins(d: date, annees: int = 0, mois: int = 0) -> date:
    """d moins une durée calendaire (années et mois), jour ramené à la fin du mois si besoin (29/02...)."""
    m = d.year * 12 + d.month - 1 - (annees * 12 + mois)
    a, mm = divmod(m, 12)
    mm += 1
    return date(a, mm, min(d.day, calendar.monthrange(a, mm)[1]))


def texte_duree(annees: int, mois: int) -> str:
    t = []
    if annees:
        t.append(f"{annees} an{'s' if annees > 1 else ''}")
    if mois:
        t.append(f"{mois} mois")
    return " ".join(t) or "0"


def _combos_rang(txt: str) -> List[Tuple[int, int]]:
    out = []
    for p in str(txt).split("|"):
        k, c = p.split("+")
        out += [(int(k), x) for x in (1, 0)] if c == "*" else [(int(k), int(c))]
    return out


@dataclass(frozen=True)
class Fenetre:
    nom: str
    de: Tuple[int, int]        # (années, mois) : la borne la plus ancienne, T - de
    a: Tuple[int, int]         # la borne la plus récente, T - a

    def bornes(self, T: date, tolerance: int = 0) -> Tuple[date, date]:
        return moins(T, *self.de) - timedelta(days=tolerance), moins(T, *self.a) + timedelta(days=tolerance)

    def texte(self) -> str:
        return f"de T − {texte_duree(*self.de)} à T − {texte_duree(*self.a)}"


@dataclass(frozen=True)
class ReglesLoto:
    brut: dict

    # --- jeu -----------------------------------------------------------------
    @property
    def nom(self) -> str:
        return str(self.brut["jeu"]["nom"])

    @property
    def date_debut(self) -> date:
        return date.fromisoformat(str(self.brut["jeu"]["format_actuel_depuis"]))

    @property
    def numeros_total(self) -> int:
        return int(self.brut["jeu"]["numeros_total"])

    @property
    def numeros_tires(self) -> int:
        return int(self.brut["jeu"]["numeros_tires"])

    @property
    def chance_total(self) -> int:
        return int(self.brut["jeu"]["chance_total"])

    @property
    def jours_tirage(self) -> List[int]:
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
        return float(self.brut["prix_grille_simple"])

    @property
    def prix_second(self) -> float:
        return float(self.brut["option_2nd_tirage"])

    @property
    def prix_numero7(self) -> List[float]:
        return [float(x) for x in self.brut["option_numero7"]]

    @property
    def debut_second(self) -> date:
        return date.fromisoformat(str(self.brut["second_tirage"]["debut"]))

    def valeur(self, cle: str):
        """Valeur brute de la config ; « À_VÉRIFIER » est rendu tel quel (jamais inventé)."""
        return self.brut.get(cle)

    def taux_retour(self, jour: Optional[date] = None) -> float:
        jour = jour or date.today()
        lst = sorted(self.brut["taux_retour"], key=lambda p: str(p["debut"]))
        v = lst[0]["valeur"]
        for p in lst:
            if date.fromisoformat(str(p["debut"])) <= jour:
                v = p["valeur"]
        return float(v)

    # --- combinaisons et prix --------------------------------------------------
    def combinaisons(self) -> int:
        return comb(self.numeros_total, self.numeros_tires) * self.chance_total

    def nb_grilles_simples(self, nb_numeros: int = 5, nb_chances: int = 1) -> int:
        return comb(nb_numeros, self.numeros_tires) * nb_chances

    def verifier_multiple(self, nb_numeros: int, nb_chances: int) -> None:
        if not 5 <= nb_numeros <= 9:
            raise ValueError("Une grille contient de 5 à 9 numéros")
        if not 1 <= nb_chances <= self.chance_total:
            raise ValueError(f"Une grille contient de 1 à {self.chance_total} numéros Chance")

    def prix(self, nb_numeros: int = 5, nb_chances: int = 1, second: bool = False, numero7: float = 0.0) -> float:
        """Prix pour un tirage : grilles simples × (2,20 € + 0,80 € si 2nd tirage) + Numéro7 (par jeu).
        Grilles multiples : prix calculé grille simple par grille simple (tarif officiel À_VÉRIFIER)."""
        self.verifier_multiple(nb_numeros, nb_chances)
        n = self.nb_grilles_simples(nb_numeros, nb_chances)
        return round(n * (self.mise + (self.prix_second if second else 0.0)) + float(numero7 or 0.0), 2)

    # --- rangs ---------------------------------------------------------------
    def _periode(self, jour: date) -> dict:
        lst = sorted(self.brut["rangs"], key=lambda p: str(p["debut"]))
        choisi = lst[0]
        for p in lst:
            if date.fromisoformat(str(p["debut"])) <= jour:
                choisi = p
        return choisi

    def rangs(self, jour: Optional[date] = None) -> Dict[int, List[Tuple[int, int]]]:
        """{numéro du rang: [(bons numéros, Chance), ...]} en vigueur à cette date (aujourd'hui par défaut)."""
        p = self._periode(jour or date.today())
        return {i + 1: _combos_rang(t) for i, t in enumerate(p["liste"])}

    def textes_rangs(self, jour: Optional[date] = None) -> Dict[int, str]:
        p = self._periode(jour or date.today())
        return {i + 1: str(t) for i, t in enumerate(p["liste"])}

    def rang(self, k: int, c: int, jour: Optional[date] = None) -> Optional[int]:
        for r, lst in self.rangs(jour).items():
            if (k, c) in lst:
                return r
        return None

    def libelle_rang_txt(self, txt: str) -> str:
        morceaux = []
        for p in str(txt).split("|"):
            k, c = p.split("+")
            n = f"{k} numéro{'s' if int(k) > 1 else ''}"
            morceaux.append(n + (" (avec ou sans Chance)" if c == "*" else " + Chance" if c == "1" else ""))
        return " ou ".join(morceaux)

    def libelle_rang(self, k: int, c: int, jour: Optional[date] = None) -> str:
        r = self.rang(k, c, jour)
        return (f"Rang {r} · " if r else "") + nom_combo(k, c)

    def gain_indicatif_txt(self, txt: str) -> float:
        return float((self.brut.get("bareme_indicatif") or {}).get(str(txt), 0.0))

    def gain_indicatif(self, k: int, c: int, jour: Optional[date] = None) -> float:
        r = self.rang(k, c, jour)
        if r is None:
            return 0.0
        txt = self.textes_rangs(jour)[r]
        bar = self.brut.get("bareme_indicatif") or {}
        if txt in bar:
            return float(bar[txt])
        return float(bar.get(f"{k}+{c}", 0.0))       # ancien rang « 4+* » : barème de 4+c

    def rangs_second(self) -> Dict[int, int]:
        return {i + 1: int(k) for i, k in enumerate(self.brut["second_tirage"]["rangs"])}

    def rang_second(self, k: int) -> Optional[int]:
        for r, b in self.rangs_second().items():
            if b == k:
                return r
        return None

    def gain_indicatif_second(self, k: int) -> float:
        return float((self.brut.get("bareme_second_tirage") or {}).get(k, 0.0))

    def probabilite(self, k: int, c: int) -> float:
        """Probabilité exacte d'avoir k bons numéros et la Chance (c = 1) ou non (c = 0) avec une grille simple."""
        n, t = self.numeros_total, self.numeros_tires
        pn = comb(t, k) * comb(n - t, t - k) / comb(n, t)
        return pn * (1 / self.chance_total if c else 1 - 1 / self.chance_total)

    def probabilite_rang(self, r: int, jour: Optional[date] = None) -> float:
        return sum(self.probabilite(k, c) for k, c in self.rangs(jour)[r])

    # --- méthode de rareté -----------------------------------------------------
    def fenetres(self) -> Dict[str, Fenetre]:
        f = self.brut["rarete"]["fenetres"]
        return {n: Fenetre(n, tuple(int(x) for x in v["de"]), tuple(int(x) for x in v["a"])) for n, v in f.items()}

    @property
    def tolerance(self) -> int:
        return int(self.brut["rarete"].get("tolerance_jours", 0))

    # --- calendrier --------------------------------------------------------------
    def est_jour_de_tirage(self, jour: date) -> bool:
        return jour >= self.date_debut and jour.weekday() in self.jours_tirage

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


def charger_regles(chemin: Path | str = FICHIER_REGLES) -> ReglesLoto:
    with open(chemin, encoding="utf-8") as f:
        return ReglesLoto(yaml.safe_load(f))

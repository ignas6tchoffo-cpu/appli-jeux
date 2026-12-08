"""Tickets PMU : nombre de combinaisons, coût, et gain avec les vrais rapports.

Formules :
- unitaire : exactement le nombre de chevaux du pari (5 pour le Quinté+) ;
- combiné n chevaux : toutes les combinaisons de k chevaux parmi n (Quinté+ 6 chevaux = 6 combinaisons) ;
- champ réduit : 1 ou 2 « bases » présentes dans chaque combinaison + des associés (C(n, k - bases)) ;
- Multi en N (4 à 7 chevaux) : un pari à la mise de base, payé si les 4 premiers sont parmi les N.
Pour le Tiercé, le Quarté+ et le Quinté+, une combinaison gagne l'ordre OU le désordre (ou un bonus).
Flexi : on joue 50 % ou 25 % de la mise de base ; les gains sont réduits d'autant.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, permutations
from math import comb, perm
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import Regles

ORDRE_PARIS = ["QUINTE_PLUS", "QUARTE_PLUS", "TIERCE", "DEUX_SUR_QUATRE", "MULTI", "SIMPLE_GAGNANT", "SIMPLE_PLACE"]
# tous les paris qu'on peut saisir à la main (ceux de la course du Quinté+ et quelques autres possibles ailleurs)
TOUS_PARIS = ORDRE_PARIS + ["COUPLE_GAGNANT", "COUPLE_PLACE", "COUPLE_ORDRE", "TRIO", "TRIO_ORDRE"]
K_PARI = {"QUINTE_PLUS": 5, "QUARTE_PLUS": 4, "TIERCE": 3, "DEUX_SUR_QUATRE": 2, "MULTI": 4, "SIMPLE_GAGNANT": 1,
          "SIMPLE_PLACE": 1, "COUPLE_GAGNANT": 2, "COUPLE_PLACE": 2, "COUPLE_ORDRE": 2, "TRIO": 3, "TRIO_ORDRE": 3,
          "SUPER_PICK5": 5, "PICK5": 5}
# paris joués « dans l'ordre » seulement : un combiné / champ joue toutes les places (tous les ordres)
PARIS_ORDONNES = {"COUPLE_ORDRE", "TRIO_ORDRE"}
CHAMP_ORDONNE = {"SUPER_PICK5"}   # champ réduit / total : bases à leur place, associés dans tous les ordres
# (règle du guide e-Super Pick5 ; appliquée aussi à l'ancien Pick5 pour le rétro-test : même % rendu, désordre seul)
FORMULES = {"unitaire": "Unitaire", "combine": "Combiné", "champ_reduit": "Champ réduit",
            "champ_total": "Champ total", "multi": "Multi en N"}


@dataclass
class Ticket:
    pari: str
    formule: str                       # unitaire, combine, champ_reduit
    chevaux: List[int]                 # associés (hors bases)
    bases: List[int] = field(default_factory=list)
    canal: str = "pdv"                 # pdv (point de vente) ou internet
    flexi: int = 100                   # % de la mise de base
    taille_multi: Optional[int] = None
    max_num: Optional[int] = None      # option Max (Quinté+ seulement) : numéro choisi de 1 à 30
    multiple: int = 1                  # nombre de mises de base par combinaison (2 = 4 € au Quinté+)
    places: List[int] = field(default_factory=list)   # Super Pick5 : place (1 à 5) de chaque base, dans l'ordre des bases
    complement: Optional[int] = None   # Super Pick5 : cheval de complément (gratuit, remplace un non-partant)

    def places_bases(self) -> List[int]:
        """Places des bases (1 à 5) ; par défaut les premières places dans l'ordre des bases."""
        b = list(dict.fromkeys(self.bases))
        p = [int(x) for x in (self.places or [])]
        if len(p) == len(b) and len(set(p)) == len(p) and all(1 <= x <= self.k for x in p):
            return p
        return list(range(1, len(b) + 1))

    def grille(self) -> str:
        """« 9-15-X-11-X » : les bases à leur place, X pour les places des associés."""
        g = ["X"] * self.k
        for n, pl in zip(list(dict.fromkeys(self.bases)), self.places_bases()):
            g[pl - 1] = str(n)
        return "-".join(g)

    @property
    def k(self) -> int:
        return K_PARI[self.pari]

    def combinaisons(self) -> List[Tuple[int, ...]]:
        """Liste des combinaisons jouées (pour le Multi : les groupes de N chevaux)."""
        # l'ordre des chevaux est gardé : il compte pour l'« ordre » d'un ticket unitaire
        b = list(dict.fromkeys(self.bases))
        ch = [x for x in dict.fromkeys(self.chevaux) if x not in b]
        if self.pari == "MULTI":
            n = self.taille_multi or max(4, len(ch) + len(b))
            if len(b) + len(ch) < n:
                return []
            return [tuple(b + list(c)) for c in combinations(ch, n - len(b))]
        k = self.k
        if self.formule == "unitaire":
            tout = b + ch
            return [tuple(tout)] if len(tout) == k else []
        if len(b) >= k:
            return []
        if self.pari in PARIS_ORDONNES:          # Couplé ordre, Trio ordre : chaque ensemble dans tous les ordres
            return [p for c in combinations(ch, k - len(b)) for p in permutations(tuple(b) + c)]
        if self.pari in CHAMP_ORDONNE and self.formule in ("champ_reduit", "champ_total"):
            # Super Pick5 (guide PMU) : les bases gardent leur place, les associés tournent sur les places restantes
            # dans tous les ordres. 2 bases + 4 associés = 4 × 3 × 2 = 24 combinaisons (48 €, 12 € en Flexi 25 %).
            return [self._placer(b, p) for p in permutations(ch, k - len(b))]
        return [tuple(b + list(c)) for c in combinations(ch, k - len(b))]

    def _placer(self, b: List[int], libres: Sequence[int]) -> Tuple[int, ...]:
        g: List[Optional[int]] = [None] * self.k
        for n, pl in zip(b, self.places_bases()):
            g[pl - 1] = n
        it = iter(libres)
        return tuple(x if x is not None else next(it) for x in g)

    def combinaisons_parmi(self, ens: Iterable[int]) -> List[Tuple[int, ...]]:
        """Seulement les combinaisons du ticket formées exactement des chevaux de « ens » (rapide, pour le
        rétro-test : ce sont les seules qui peuvent toucher l'Ordre, le Super Désordre ou le Désordre)."""
        ens = {int(x) for x in ens}
        b = list(dict.fromkeys(self.bases))
        ch = [x for x in dict.fromkeys(self.chevaux) if x not in b]
        if len(ens) != self.k or not set(b) <= ens or not ens <= set(b) | set(ch):
            return []
        if self.formule == "unitaire":
            return self.combinaisons()
        reste = [x for x in ch if x in ens]                 # dans l'ordre écrit
        if self.pari in CHAMP_ORDONNE and self.formule in ("champ_reduit", "champ_total"):
            return [self._placer(b, p) for p in permutations(reste)]
        if self.pari in PARIS_ORDONNES or self.pari == "MULTI":
            return [c for c in self.combinaisons() if set(c) == ens]
        return [tuple(b + reste)]

    def nb_combinaisons(self) -> int:
        ch = len(set(self.chevaux) - set(self.bases))
        b = len(set(self.bases))
        if self.pari == "MULTI":
            n = self.taille_multi or max(4, ch + b)
            return comb(ch, n - b) if ch + b >= n and n >= b else 0
        if self.formule == "unitaire":
            return 1 if ch + b == self.k else 0
        if self.pari in PARIS_ORDONNES:
            return len(self.combinaisons())
        if self.pari in CHAMP_ORDONNE and self.formule in ("champ_reduit", "champ_total"):
            return perm(ch, self.k - b) if self.k > b and ch >= self.k - b else 0
        return comb(ch, self.k - b) if self.k > b else 0

    def avec_max(self) -> bool:
        return self.pari == "QUINTE_PLUS" and self.max_num is not None

    def cout_pari(self, R: Regles) -> float:
        return round(self.nb_combinaisons() * R.mise_base(self.pari, self.canal) * self.flexi / 100
                     * max(int(self.multiple or 1), 1), 2)

    def cout_max(self, R: Regles) -> float:
        """Prix de l'option Max : 1 € de plus par mise de base de 2 € (réglable dans quinte.yaml)."""
        if not self.avec_max():
            return 0.0
        par_euro = float(R.valeur("option_max", "prix_pour_2_euros", defaut=1.0)) / 2.0
        return round(self.cout_pari(R) * par_euro, 2)

    def cout(self, R: Regles) -> float:
        return round(self.cout_pari(R) + self.cout_max(R), 2)

    def texte(self, R: Regles, course: Optional[dict] = None) -> str:
        """Texte à recopier au point de vente (ou à saisir en ligne)."""
        lignes = []
        if course:
            dc = str(course.get("date_course") or "")
            if len(dc) == 10:
                lignes.append(f"Course du {dc[8:10]}/{dc[5:7]}/{dc[:4]}")
            lignes.append(f"{R.nom_pari(self.pari)} · R{course.get('reunion')}C{course.get('course')} "
                          f"{course.get('hippodrome') or ''} · départ {str(course.get('heure_depart') or '')[-5:].replace(':', 'h')}")
        else:
            lignes.append(R.nom_pari(self.pari))
        nom = FORMULES.get(self.formule, self.formule)
        if self.pari == "MULTI":
            nom = f"Multi en {self.taille_multi or len(self.chevaux) + len(self.bases)}"
        lignes.append(f"Formule : {nom}")
        if self.bases and self.pari in CHAMP_ORDONNE and self.formule in ("champ_reduit", "champ_total"):
            lignes.append(f"Ticket : {self.grille()} / {','.join(map(str, self.chevaux))}")
            lignes.append("Bases à leur place : " + self.grille().replace("-", " - "))
            lignes.append("Associés (X, dans tous les ordres) : " + " - ".join(str(x) for x in sorted(self.chevaux)))
        elif self.bases:
            lignes.append("Base(s) : " + " - ".join(str(x) for x in sorted(self.bases)))
            lignes.append("Associés : " + " - ".join(str(x) for x in sorted(self.chevaux)))
        else:
            lignes.append("Chevaux : " + " - ".join(str(x) for x in self.chevaux))
        if self.complement is not None:
            lignes.append(f"Cheval de complément : {self.complement} (gratuit)")
        lignes.append(f"Combinaisons : {self.nb_combinaisons()}")
        if self.flexi != 100:
            lignes.append(f"Flexi : {self.flexi} % de la mise")
        if (self.multiple or 1) > 1:
            lignes.append(f"Mise : {self.multiple} fois la mise de base par combinaison")
        if self.avec_max():
            lignes.append(f"Option Max : numéro {self.max_num} (+ {self.cout_max(R):.2f} €)".replace(".", ","))
        lignes.append(f"Prix : {self.cout(R):.2f} €".replace(".", ","))
        return "\n".join(lignes)


# --- gains ----------------------------------------------------------------------------------------------

def _nums(texte: str) -> List[Optional[int]]:
    out = []
    for x in str(texte).replace("=", "-").split("-"):
        x = x.strip()
        out.append(int(x) if x.isdigit() else None)    # None = « NP »
    return out


def gain_combinaison(pari: str, combi: Sequence[int], lignes: List[dict], non_partants: Iterable[int] = (),
                     taille_multi: Optional[int] = None) -> Tuple[float, str]:
    """Gain pour 1 € misé (dividende pour 1 €) d'une combinaison, et le libellé payé. 0 si perdante.
    lignes : rapports de ce pari et de ce canal (dict avec libelle, combinaison, dividende_1e)."""
    jouee = list(combi)
    np_ = set(non_partants)
    s = set(jouee)
    meilleur, lib = 0.0, ""
    for l in lignes:
        d = l.get("dividende_1e") or 0.0
        if d <= meilleur:
            continue
        nums = _nums(l["combinaison"])
        libelle = str(l["libelle"])
        connus = [n for n in nums if n is not None]
        nb_np = len(nums) - len(connus)
        low = libelle.lower()
        ok = False
        if pari in ("SIMPLE_GAGNANT", "SIMPLE_PLACE"):
            ok = len(jouee) == 1 and connus == [jouee[0]]
        elif pari == "MULTI":
            n = taille_multi or len(jouee)
            ok = f"en {n}" in low and set(connus) <= s and nb_np == 0
        elif pari == "DEUX_SUR_QUATRE":
            ok = set(connus) == s and nb_np == 0
        elif pari in ("COUPLE_GAGNANT", "COUPLE_PLACE", "TRIO"):
            ok = set(connus) == s and nb_np == 0 and len(connus) == len(jouee)
        elif pari in PARIS_ORDONNES:
            ok = jouee == connus and nb_np == 0
        elif pari in ("SUPER_PICK5", "PICK5"):
            if nb_np:      # rapport avec non-partant : les chevaux connus + autant de non-partants joués
                ok = set(connus) <= s and len(s & np_) >= nb_np and len(s - np_ - set(connus)) == 0
            elif pari == "PICK5" or (("désordre" in low or "desordre" in low)
                                     and "super désordre" not in low and "super desordre" not in low):
                ok = s == set(connus)
            else:          # Ordre, ou une des combinaisons du Super Désordre (ordre exact à 2 chevaux inversés près)
                ok = jouee == connus
        else:   # Tiercé, Quarté+, Quinté+
            if nb_np:
                # combinaison payée avec un non-partant : les chevaux connus + autant de non-partants joués
                ok = set(connus) <= s and len(s & np_) >= nb_np and len(s - np_ - set(connus)) == 0
            elif "ordre" in low and "désordre" not in low and "desordre" not in low:
                ok = jouee == connus
            elif "désordre" in low or "desordre" in low:
                ok = s == set(connus)
            elif "bonus" in low:
                ok = set(connus) <= s
            elif "tirelire" in low:
                ok = False          # la tirelire se gagne avec l'ordre exact d'un ticket unitaire : non suivi
        if ok:
            meilleur, lib = d, libelle
    return meilleur, lib


REMPLACEMENT_PAR_FAVORI = ("QUINTE_PLUS", "QUARTE_PLUS", "MULTI")


def remplacer_non_partants(combi: Sequence[int], non_partants: Iterable[int], favoris: Sequence[int]) -> Tuple[int, ...]:
    """Quinté+, Quarté+, Multi : un non-partant est remplacé par le favori (cheval le plus joué) qui n'est pas déjà
    dans la combinaison, à la même place. (Règle PMU à vérifier : article 12 du règlement général.)"""
    np_ = set(non_partants)
    out = list(combi)
    libres = [f for f in favoris if f not in np_ and f not in out]
    for i, n in enumerate(out):
        if n in np_ and libres:
            out[i] = libres.pop(0)
    return tuple(out)


def categorie_rapport(libelle: str) -> str:
    """ordre, désordre, bonus ou tirelire (pour l'option Max)."""
    low = str(libelle).lower()
    if "tirelire" in low:
        return "tirelire"
    if "désordre" in low or "desordre" in low:
        return "désordre"
    if "bonus" in low:
        return "bonus"
    if "ordre" in low:
        return "ordre"
    return "autre"


def multiplicateur_max(t: "Ticket", tirage_max: Optional[Dict[int, float]]) -> float:
    if not t.avec_max() or not tirage_max:
        return 1.0
    return float(tirage_max.get(int(t.max_num), 1.0))


def _gain_avec_max(d: float, lib: str, lignes: List[dict], combi, coef: float, R: Optional[Regles]) -> float:
    """Dividende (pour 1 €) après l'option Max, selon les rangs concernés (réglages « option_max »)."""
    if coef <= 1:
        return d
    rangs = (R.valeur("option_max", "s_applique_a", defaut=["ordre", "désordre", "bonus"]) if R else
             ["ordre", "désordre", "bonus"])
    cat = categorie_rapport(lib)
    if cat == "tirelire":
        if R is not None and R.valeur("option_max", "tirelire_multipliee", defaut=False):
            return d * coef
        # seule la part « ordre » est multipliée, la tirelire est ajoutée telle quelle
        ordre = [l.get("dividende_1e") or 0.0 for l in lignes if categorie_rapport(l["libelle"]) == "ordre"
                 and l["combinaison"] == next((x["combinaison"] for x in lignes if x["libelle"] == lib), None)]
        d_o = max(ordre) if ordre else 0.0
        return d_o * coef + (d - d_o) if "ordre" in rangs else d
    return d * coef if cat in rangs else d


def gain_ticket(t: Ticket, rapports: List[dict], non_partants: Iterable[int] = (), R: Optional[Regles] = None,
                mise_base: Optional[float] = None, favoris: Sequence[int] = (),
                tirage_max: Optional[Dict[int, float]] = None,
                arrivee: Optional[Sequence[int]] = None) -> Tuple[float, List[str]]:
    """Gain total d'un ticket (euros) avec les rapports de son canal. Renvoie (gain, libellés gagnés).
    favoris : numéros des partants du plus joué au moins joué (pour remplacer un non-partant).
    tirage_max : {numéro: coefficient} de l'option Max du jour (si le ticket a l'option).
    arrivee : les 5 premiers (sans ex aequo) pour un calcul rapide au Super Pick5 / Pick5 (rétro-test) : on ne
    regarde que les combinaisons qui ont ces 5 chevaux (seules à pouvoir gagner quand aucun non-partant ne joue)."""
    lignes = [r for r in rapports if r["type_pari"] == t.pari and r["canal"] == t.canal]
    if t.formule != "unitaire":
        # la Tirelire ne se gagne qu'avec un ticket unitaire : un combiné / champ qui a l'ordre touche l'Ordre simple
        # (même règle que le rétro-test des formules ; vérifié le 06/12/2026, un combiné touchait la Tirelire)
        lignes = [r for r in lignes if "tirelire" not in str(r.get("libelle", "")).lower()]
    mb = mise_base if mise_base is not None else (R.mise_base(t.pari, t.canal) if R else 1.0)
    total, libs = 0.0, []
    np_ = set(non_partants)
    coef = multiplicateur_max(t, tirage_max)
    if (arrivee is not None and t.pari in ("SUPER_PICK5", "PICK5") and len(set(arrivee)) == t.k
            and not (np_ & (set(t.bases) | set(t.chevaux)))):
        liste = t.combinaisons_parmi(arrivee)
    else:
        liste = t.combinaisons()
    for c in liste:
        suffixe = ""
        if t.complement is not None and t.pari in ("SUPER_PICK5", "PICK5") and len(np_ & set(c)) == 1 \
                and int(t.complement) not in c and int(t.complement) not in np_:
            # cheval de complément (guide PMU) : il supprime le non-partant et se place en dernière position
            c = tuple([x for x in c if x not in np_] + [int(t.complement)])
            suffixe = " (cheval de complément)"
        if np_ & set(c) and t.pari in REMPLACEMENT_PAR_FAVORI and favoris:
            c = remplacer_non_partants(c, np_, favoris)
            suffixe = " (non-partant remplacé par le favori)"
        d, lib = gain_combinaison(t.pari, c, lignes, np_, t.taille_multi)
        if d == 0 and np_ & set(c) and t.pari in ("SIMPLE_GAGNANT", "SIMPLE_PLACE"):
            d, lib = 1.0, "Remboursé (non-partant)"
        if d > 0:
            d2 = _gain_avec_max(d, lib, lignes, c, coef, R)
            if d2 != d:
                suffixe += f" (× {coef:g} option Max)".replace(".", ",")
            total += d2 * mb * t.flexi / 100 * max(int(t.multiple or 1), 1)
            libs.append(lib + suffixe)
    return round(total, 2), libs


def meilleures_formules(classement: Sequence[int], budget: float, R: Regles, pari: str = "QUINTE_PLUS",
                        canal: str = "pdv", max_chevaux: int = 9) -> List[Tuple[Ticket, float]]:
    """Formules possibles avec les premiers chevaux d'un classement, dont le prix tient dans le budget.
    Triées : plus de chevaux couverts d'abord, puis le prix le plus proche du budget."""
    k = K_PARI[pari]
    out = []
    flexis = [100] + list(R.paris.get(pari, {}).get("flexi", []) or [])
    cl = list(classement)
    for fl in flexis:
        if len(cl) >= k:
            t = Ticket(pari, "unitaire", cl[:k], canal=canal, flexi=fl)
            out.append(t)
        for n in range(k + 1, min(max_chevaux, len(cl)) + 1):
            out.append(Ticket(pari, "combine", cl[:n], canal=canal, flexi=fl))
        if k >= 3:
            for b in (1, 2):
                for n in range(k - b + 1, min(max_chevaux, len(cl)) - b + 1):
                    out.append(Ticket(pari, "champ_reduit", cl[b:b + n], bases=cl[:b], canal=canal, flexi=fl))
    res = []
    for t in out:
        c = t.cout(R)
        if 0 < c <= budget + 1e-9:
            res.append((t, c))
    res.sort(key=lambda x: (-(len(x[0].chevaux) + len(x[0].bases)), -x[0].flexi, -x[1]))
    # une seule proposition par (formule, nombre de chevaux, bases)
    vus, propre = set(), []
    for t, c in res:
        cle = (t.formule, len(t.chevaux), len(t.bases))
        if cle not in vus:
            vus.add(cle)
            propre.append((t, c))
    return propre

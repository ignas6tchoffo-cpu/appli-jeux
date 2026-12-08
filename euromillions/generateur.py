"""Générateur de grilles EuroMillions (cahier des charges, section 8).

1. Tirer un grand nombre de candidates au hasard (200 000 par défaut).
2. Ne garder que celles qui respectent tous les filtres activés, sur l'historique complet.
3. Classer les valides (au hasard, par rareté, par popularité ou mélange).
4. Retenir les meilleures en les diversifiant.
Tous les filtres sont sur « Indifférent » au départ. Une grille qui viole un filtre activé n'est jamais proposée,
et aucun filtre n'est assoupli automatiquement : si rien ne passe, le résultat nomme les filtres trop stricts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np

from .analyses import popularite, popularite_etoiles, structures, structures_etoiles
from .config import ReglesEM
from .correlation import ReglesCorrel, SourcesTirage, compter
from keno import motifs as K

from . import optimum as O
from .moteur import (HistoriqueEM, ReglesRarete, TablesRarete, ages, codes_communs, elements_depuis_codes,
                     nom_case, CASES, SANS_LIMITE, zones_niveaux)

Plage = Optional[Tuple[Optional[int], Optional[int]]]


@dataclass
class CriteresEM:
    # popularité
    popularite_max: Plage = None              # indice de popularité (min, max) ; un entier = au plus
    popularite_etoiles_max: Plage = None
    nb_dates: Plage = None                    # numéros de 1 à 31
    nb_multiples_5: Plage = None
    suite_reguliere: str = "indifferent"      # indifferent, sans, avec
    # 1. forme des numéros
    pairs: Plage = None                       # nombre de pairs (min, max) ; un entier = exactement
    consecutifs: str = "indifferent"          # indifferent, aucun, au_moins_un, exactement
    nb_consecutifs: Plage = (1, 1)            # avec consecutifs « exactement » : nombre de paires (min, max)
    bas: Plage = None                         # numéros de 1 à 25 (min, max)
    dizaines: Plage = None
    somme: Plage = None
    max_par_dizaine: Plage = None             # (min, max) ; un entier = au plus
    max_meme_finale: Plage = None
    amplitude: Plage = None
    # 1 bis. forme des étoiles
    etoiles_paires: Plage = None              # nombre d'étoiles paires (min, max)
    etoiles_basses: Plage = None              # étoiles de 1 à 6 (min, max)
    somme_etoiles: Plage = None
    etoiles_consecutives: str = "indifferent"  # indifferent, oui, non
    # 2. passé de la grille
    rarete: Optional[ReglesRarete] = None
    nb_niveau: Dict[int, Tuple[Optional[int], Optional[int]]] = field(default_factory=dict)
    max_triplets: Plage = None
    max_paires: Plage = None
    max_paire_etoiles: Plage = None           # fois où la paire d'étoiles est déjà sortie
    repris_derniers: Plage = None
    nb_derniers: int = 1
    nb_chauds: Plage = None
    nb_froids: Plage = None
    nb_en_retard: Plage = None
    taille_groupes: int = 10
    nb_derniers_stats: Optional[int] = None   # None = tout l'historique pour chauds / froids
    etoiles_chaudes: Plage = None             # parmi les 3 étoiles les plus sorties
    etoiles_froides: Plage = None
    etoiles_dernier: Plage = None             # étoiles reprises du dernier tirage (0 à 2)
    etoile_retard_min: Plage = None           # retard de chaque étoile (min, max) ; un entier = au moins
    petite_etoile: str = "indifferent"        # indifferent, oui, non : la plus petite étoile du tirage précédent
    # 2 bis. corrélation
    optimum: Optional[O.ReglesOptimum] = None        # délais de retour des groupes et limites par mois
    motifs: Dict[str, K.RegleMotif] = field(default_factory=dict)   # 2 paires, triplet, 5 éléments
    correl: Optional[ReglesCorrel] = None
    correl_sources: Optional[SourcesTirage] = None
    correl_nums: Plage = None                 # numéros corrélés (sur 5)
    correl_etoiles: Plage = None              # étoiles corrélées (sur 2)
    correl_total: Plage = None                # éléments corrélés (sur 7)
    # 3. imposés ou exclus
    imposes: List[int] = field(default_factory=list)
    exclus: List[int] = field(default_factory=list)
    etoiles_imposees: List[int] = field(default_factory=list)
    etoiles_exclues: List[int] = field(default_factory=list)
    # 4. réglages de la génération
    nombre: int = 5
    candidates: int = 200000
    max_communs_entre: Optional[int] = 2
    max_etoiles_communes_entre: Optional[int] = None
    paires_etoiles_differentes: bool = True
    max_utilisations: Optional[int] = None
    tri: str = "indifferent"                  # indifferent, rarete, popularite, mixte
    graine: Optional[int] = None

    def __post_init__(self):
        """Accepte encore une valeur seule (anciens réglages) et la change en intervalle (min, max)."""
        def norm(v, mode):
            if v is None or isinstance(v, tuple) or isinstance(v, list):
                return tuple(v) if isinstance(v, list) else v
            v = int(v)
            return {"exact": (v, v), "max": (None, v), "min": (v, None)}[mode]
        for nom in ("pairs", "bas", "etoiles_paires", "etoiles_basses", "nb_consecutifs"):
            setattr(self, nom, norm(getattr(self, nom), "exact"))
        for nom in ("popularite_max", "popularite_etoiles_max", "max_par_dizaine", "max_meme_finale", "max_triplets", "max_paires", "max_paire_etoiles"):
            setattr(self, nom, norm(getattr(self, nom), "max"))
        self.etoile_retard_min = norm(self.etoile_retard_min, "min")

    def resume(self) -> List[str]:
        r = []
        def plage(nom, v):
            if v:
                r.append(f"{nom} : {texte_plage(v)}")
        plage("popularité estimée (sur 100)", self.popularite_max)
        plage("popularité des étoiles (sur 100)", self.popularite_etoiles_max)
        plage("numéros de 1 à 31", self.nb_dates)
        plage("multiples de 5", self.nb_multiples_5)
        if self.suite_reguliere == "sans":
            r.append("pas de suite régulière de 4 numéros")
        elif self.suite_reguliere == "avec":
            r.append("au moins une suite régulière de 4 numéros")
        plage("numéros pairs", self.pairs)
        if self.consecutifs == "aucun":
            r.append("aucun numéro qui se suit")
        elif self.consecutifs == "au_moins_un":
            r.append("au moins une paire de numéros qui se suivent")
        elif self.consecutifs == "exactement":
            r.append(f"paires de numéros qui se suivent : {texte_plage(self.nb_consecutifs)}")
        plage("numéros bas (1 à 25)", self.bas)
        plage("dizaines couvertes", self.dizaines)
        plage("somme des numéros", self.somme)
        plage("numéros dans une même dizaine (maximum)", self.max_par_dizaine)
        plage("numéros avec le même dernier chiffre (maximum)", self.max_meme_finale)
        plage("écart entre le plus petit et le plus grand numéro", self.amplitude)
        plage("étoiles paires", self.etoiles_paires)
        plage("étoiles basses (1 à 6)", self.etoiles_basses)
        plage("somme des étoiles", self.somme_etoiles)
        if self.etoiles_consecutives in ("oui", "non"):
            r.append("étoiles qui se suivent" if self.etoiles_consecutives == "oui" else "étoiles qui ne se suivent pas")
        if self.rarete is not None and self.rarete.actives:
            r += [f"rareté : {x}" for x in self.rarete.resume()]
        for k, v in sorted(self.nb_niveau.items(), reverse=True):
            r.append(f"tirages à {k} bon{'s' if k > 1 else ''} élément{'s' if k > 1 else ''} : {texte_plage(v)}")
        plage("triplets déjà sortis", self.max_triplets)
        plage("cumul des paires", self.max_paires)
        plage("paire d'étoiles déjà sortie (fois)", self.max_paire_etoiles)
        if self.optimum is not None:
            r += self.optimum.resume()
        r += K.resume(self.motifs)
        if self.repris_derniers:
            r.append(f"numéros sortis dans {'le dernier tirage' if self.nb_derniers == 1 else f'les {self.nb_derniers} derniers tirages'}"
                     f" : {texte_plage(self.repris_derniers)}")
        plage("numéros chauds", self.nb_chauds)
        plage("numéros froids", self.nb_froids)
        plage("numéros en retard", self.nb_en_retard)
        plage("étoiles chaudes", self.etoiles_chaudes)
        plage("étoiles froides", self.etoiles_froides)
        plage("étoiles reprises du dernier tirage", self.etoiles_dernier)
        plage("retard de chaque étoile (tirages)", self.etoile_retard_min)
        if self.petite_etoile in ("oui", "non"):
            r.append("avec la plus petite étoile du tirage précédent" if self.petite_etoile == "oui"
                     else "sans la plus petite étoile du tirage précédent")
        if self.correl_actif:
            plage("numéros corrélés (sur 5)", self.correl_nums)
            plage("étoiles corrélées (sur 2)", self.correl_etoiles)
            plage("éléments corrélés (sur 7)", self.correl_total)
            r.append(f"corrélation : {self.correl.resume()}")
        if self.imposes:
            r.append("numéros imposés : " + ", ".join(map(str, sorted(self.imposes))))
        if self.exclus:
            r.append("numéros exclus : " + ", ".join(map(str, sorted(self.exclus))))
        if self.etoiles_imposees:
            r.append("étoiles imposées : " + ", ".join(map(str, sorted(self.etoiles_imposees))))
        if self.etoiles_exclues:
            r.append("étoiles exclues : " + ", ".join(map(str, sorted(self.etoiles_exclues))))
        if self.max_utilisations is not None:
            r.append(f"chaque numéro au plus {self.max_utilisations} fois dans l'ensemble des grilles")
        r_tri = {"rarete": "ordre de choix : les plus rares d'abord", "popularite": "ordre de choix : les moins jouées d'abord",
                 "mixte": "ordre de choix : mélange rareté et popularité"}.get(self.tri)
        if r_tri:
            r.append(r_tri)
        return r or ["aucun filtre (tout sur « Indifférent »)"]

    @property
    def correl_actif(self) -> bool:
        return self.correl is not None and self.correl_sources is not None and (
            bool(self.correl_nums) or bool(self.correl_etoiles) or bool(self.correl_total))


def texte_plage(v) -> str:
    a, b = v
    if a is not None and a == b:
        return f"exactement {a}"
    if a is not None and b is not None:
        return f"entre {a} et {b}"
    return f"au moins {a}" if a is not None else f"au plus {b}"


def dans_plage(x, v):
    ok = np.ones(np.shape(x), dtype=bool)
    if v[0] is not None:
        ok &= x >= v[0]
    if v[1] is not None:
        ok &= x <= v[1]
    return ok


def suite_reguliere(g: np.ndarray, longueur: int = 4) -> np.ndarray:
    """Vrai si la grille contient `longueur` numéros à intervalles réguliers (ex. 5-10-15-20 ou 7-8-9-10)."""
    o = np.zeros((len(g), 51 + 50 * longueur), dtype=bool)
    np.put_along_axis(o, np.asarray(g, dtype=np.int64), True, axis=1)
    res = np.zeros(len(g), dtype=bool)
    for pas in range(1, 17):
        for depart in range(1, 51 - pas * (longueur - 1)):
            m = o[:, depart]
            for k in range(1, longueur):
                m = m & o[:, depart + k * pas]
            res |= m
    return res


def groupes_numeros(h: HistoriqueEM, regles: ReglesEM, taille: int = 10,
                    derniers: Optional[int] = None) -> Dict[str, List[int]]:
    """Numéros les plus sortis, les moins sortis, absents depuis le plus longtemps (sur tout l'historique
    ou les `derniers` tirages)."""
    hh = h if not derniers else h.tranche(max(0, len(h) - derniers), len(h))
    tous = list(range(1, regles.numeros_total + 1))
    freq = hh.onehot.sum(0) if len(hh) else np.zeros(51)
    dernier = {n: -1 for n in tous}
    for n in tous:
        s = np.nonzero(h.onehot[:, n])[0]
        dernier[n] = int(s[-1]) if len(s) else -1
    return {"chauds": sorted(tous, key=lambda n: (-freq[n], n))[:taille],
            "froids": sorted(tous, key=lambda n: (freq[n], n))[:taille],
            "en_retard": sorted(tous, key=lambda n: (dernier[n], n))[:taille]}


def groupes_etoiles(h: HistoriqueEM, regles: ReglesEM, taille: int = 3,
                    derniers: Optional[int] = None) -> Dict[str, List[int]]:
    """Étoiles les plus et les moins sorties, rapportées au nombre de tirages où elles existaient."""
    hh = h if not derniers else h.tranche(max(0, len(h) - derniers), len(h))
    tous = list(range(1, regles.etoiles_max + 1))
    part = {}
    for e in tous:
        n = int((hh.nb_et >= e).sum())
        part[e] = float(hh.onehot_e[:, e].sum()) / n if n else 0.0
    return {"chaudes": sorted(tous, key=lambda e: (-part[e], e))[:taille],
            "froides": sorted(tous, key=lambda e: (part[e], e))[:taille]}


def retards_etoiles(h: HistoriqueEM, regles: ReglesEM) -> Dict[int, int]:
    out = {0: len(h)}
    for e in range(1, regles.etoiles_max + 1):
        s = np.nonzero(h.onehot_e[:, e])[0]
        out[e] = int(len(h) - 1 - s[-1]) if len(s) else len(h)
    return out


@dataclass
class GrilleProposee:
    numeros: List[int]
    etoiles: List[int]
    triplets: int
    paires: int
    paire_etoiles: int
    popularite: int


@dataclass
class ResultatGeneration:
    grilles: List[GrilleProposee]
    candidates: int
    valides: int
    eliminees: Dict[str, int]
    message: str = ""
    filtres: List[str] = field(default_factory=list)


def _candidates(c: CriteresEM, regles: ReglesEM, rng) -> Tuple[np.ndarray, np.ndarray]:
    imposes = sorted({int(n) for n in c.imposes})
    exclus = {int(n) for n in c.exclus}
    if len(imposes) > 5:
        raise ValueError("5 numéros imposés au maximum")
    if exclus & set(imposes):
        raise ValueError("Un numéro est à la fois imposé et exclu")
    e_imp = sorted({int(e) for e in c.etoiles_imposees})
    e_exc = {int(e) for e in c.etoiles_exclues}
    if len(e_imp) > 2:
        raise ValueError("2 étoiles imposées au maximum")
    if e_exc & set(e_imp):
        raise ValueError("Une étoile est à la fois imposée et exclue")
    pool = np.array([n for n in range(1, regles.numeros_total + 1) if n not in exclus and n not in imposes])
    manque = 5 - len(imposes)
    if len(pool) < manque:
        raise ValueError("Trop de numéros exclus : impossible de compléter une grille")
    pool_e = np.array([e for e in range(1, regles.etoiles_max + 1) if e not in e_exc and e not in e_imp])
    manque_e = 2 - len(e_imp)
    if len(pool_e) < manque_e:
        raise ValueError("Trop d'étoiles exclues : impossible de compléter une grille")
    m = int(c.candidates)
    if manque:
        tirage = pool[np.argsort(rng.random((m, len(pool))), axis=1)[:, :manque]]
        g = np.concatenate([np.tile(imposes, (m, 1)), tirage], axis=1) if imposes else tirage
    else:
        g = np.tile(imposes, (m, 1))
    if manque_e:
        te = pool_e[np.argsort(rng.random((m, len(pool_e))), axis=1)[:, :manque_e]]
        et = np.concatenate([np.tile(e_imp, (m, 1)), te], axis=1) if e_imp else te
    else:
        et = np.tile(e_imp, (m, 1))
    g = np.sort(g, axis=1).astype(np.int16)
    et = np.sort(et, axis=1).astype(np.int16)
    cle = np.concatenate([g, et], axis=1)
    _, uniques = np.unique(cle, axis=0, return_index=True)
    uniques.sort()
    return g[uniques], et[uniques]


def masques_simples(h: HistoriqueEM, c: CriteresEM, regles: ReglesEM, g: np.ndarray, et: np.ndarray,
                    tables: Optional[TablesRarete] = None):
    """Filtres rapides : nom -> booléen par grille. Renvoie aussi (triplets, cumul des paires, paire d'étoiles)."""
    masques: Dict[str, np.ndarray] = {}
    s = structures(g)
    se = structures_etoiles(et)
    dernier = h.numeros(len(h) - 1) if len(h) else None
    if c.popularite_max:
        masques["Popularité de la combinaison"] = dans_plage(popularite(g, dernier, et), c.popularite_max)
    if c.popularite_etoiles_max:
        masques["Popularité des étoiles"] = dans_plage(popularite_etoiles(et), c.popularite_etoiles_max)
    if c.nb_dates:
        masques["Numéros de 1 à 31"] = dans_plage((g <= 31).sum(1), c.nb_dates)
    if c.nb_multiples_5:
        masques["Multiples de 5"] = dans_plage((g % 5 == 0).sum(1), c.nb_multiples_5)
    if c.suite_reguliere in ("sans", "avec"):
        sr = suite_reguliere(g, 4)
        masques["Suite régulière"] = ~sr if c.suite_reguliere == "sans" else sr
    if c.pairs:
        masques["Pairs / impairs"] = dans_plage(s["pairs"], c.pairs)
    if c.consecutifs == "aucun":
        masques["Numéros qui se suivent"] = s["consecutifs"] == 0
    elif c.consecutifs == "au_moins_un":
        masques["Numéros qui se suivent"] = s["consecutifs"] >= 1
    elif c.consecutifs == "exactement":
        masques["Numéros qui se suivent"] = dans_plage(s["consecutifs"], c.nb_consecutifs)
    if c.bas:
        masques["Numéros bas / hauts"] = dans_plage(s["bas"], c.bas)
    if c.dizaines:
        masques["Dizaines couvertes"] = dans_plage(s["dizaines"], c.dizaines)
    if c.somme:
        masques["Somme des numéros"] = dans_plage(s["somme"], c.somme)
    if c.max_par_dizaine:
        masques["Numéros par dizaine"] = dans_plage(s["max_dizaine"], c.max_par_dizaine)
    if c.max_meme_finale:
        masques["Même dernier chiffre"] = dans_plage(s["max_unite"], c.max_meme_finale)
    if c.amplitude:
        masques["Écart plus petit / plus grand"] = dans_plage(s["ecart"], c.amplitude)
    if c.etoiles_paires:
        masques["Étoiles paires / impaires"] = dans_plage(se["paires_pairs"], c.etoiles_paires)
    if c.etoiles_basses:
        masques["Étoiles basses / hautes"] = dans_plage(se["basses"], c.etoiles_basses)
    if c.somme_etoiles:
        masques["Somme des étoiles"] = dans_plage(se["somme"], c.somme_etoiles)
    if c.etoiles_consecutives in ("oui", "non"):
        masques["Étoiles qui se suivent"] = se["consecutives"] == (1 if c.etoiles_consecutives == "oui" else 0)
    if len(h):
        def compte(ensemble):
            m = np.zeros(regles.numeros_total + 1, dtype=bool)
            m[list(ensemble)] = True
            return m[g].sum(1)

        def compte_e(ensemble):
            m = np.zeros(regles.etoiles_max + 1, dtype=bool)
            m[list(ensemble)] = True
            return m[et].sum(1)
        if c.repris_derniers:
            recents = {int(x) for i in range(max(0, len(h) - c.nb_derniers), len(h)) for x in h.numeros(i)}
            masques["Numéros des derniers tirages"] = dans_plage(compte(recents), c.repris_derniers)
        if c.nb_chauds or c.nb_froids or c.nb_en_retard:
            grp = groupes_numeros(h, regles, c.taille_groupes, c.nb_derniers_stats)
            for nom, cle, v in (("Numéros chauds", "chauds", c.nb_chauds), ("Numéros froids", "froids", c.nb_froids),
                                ("Numéros en retard", "en_retard", c.nb_en_retard)):
                if v:
                    masques[nom] = dans_plage(compte(grp[cle]), v)
        if c.etoiles_chaudes or c.etoiles_froides:
            ge = groupes_etoiles(h, regles, 3, c.nb_derniers_stats)
            if c.etoiles_chaudes:
                masques["Étoiles chaudes"] = dans_plage(compte_e(ge["chaudes"]), c.etoiles_chaudes)
            if c.etoiles_froides:
                masques["Étoiles froides"] = dans_plage(compte_e(ge["froides"]), c.etoiles_froides)
        if c.etoiles_dernier:
            masques["Étoiles du dernier tirage"] = dans_plage(compte_e(h.etoiles_de(len(h) - 1)), c.etoiles_dernier)
        if c.etoile_retard_min:
            ret = retards_etoiles(h, regles)
            r = np.array([ret.get(e, 0) for e in range(regles.etoiles_max + 1)])
            masques["Retard des étoiles"] = dans_plage(r[et], c.etoile_retard_min).all(1)
        if c.petite_etoile in ("oui", "non"):
            p = int(h.etoiles[-1].min())
            a = (et == p).any(1)
            masques["Plus petite étoile du tirage précédent"] = a if c.petite_etoile == "oui" else ~a
    if c.correl_actif:
        nb, ne, tot = compter(g, et, c.correl_sources, c.correl)
        if c.correl_nums:
            masques["Corrélation : numéros corrélés"] = dans_plage(nb, c.correl_nums)
        if c.correl_etoiles:
            masques["Corrélation : étoiles corrélées"] = dans_plage(ne, c.correl_etoiles)
        if c.correl_total:
            masques["Corrélation : éléments corrélés"] = dans_plage(tot, c.correl_total)
    tables = tables or TablesRarete.depuis(h)
    tri, pai, pe = tables.mesure(g, et)
    if c.max_triplets:
        masques["Triplets déjà sortis"] = dans_plage(tri, c.max_triplets)
    if c.max_paires:
        masques["Cumul des paires"] = dans_plage(pai, c.max_paires)
    if c.max_paire_etoiles:
        masques["Paire d'étoiles déjà sortie"] = dans_plage(pe, c.max_paire_etoiles)
    return masques, tri, pai, pe


def nom_niveau(k: int) -> str:
    return f"Tirages à {k} {'bons éléments' if k > 1 else 'bon élément'}"


def nom_niveau_moyenne(k: int) -> str:
    return f"Ma méthode : tirages à {k} {'bons éléments' if k > 1 else 'bon élément'} (normale des vrais tirages)"


def masques_passe(h: HistoriqueEM, c: CriteresEM, g: np.ndarray, et: np.ndarray, reference: date,
                  morceau: int = 20000) -> Dict[str, np.ndarray]:
    """Filtres sur les tirages passés : une entrée par règle de rareté activée (case par case) et par
    contrainte « nombre de tirages à k bons éléments »."""
    out: Dict[str, np.ndarray] = {}
    rr = c.rarete if c.rarete is not None and c.rarete.actives else None
    if len(h) and len(g) and c.optimum is not None and c.optimum.actives:
        out.update(O.masques(h, c.optimum, g, et, reference))
    mot = {m: r for m, r in (c.motifs or {}).items() if r is not None and r.active}
    if mot and len(h) and len(g):
        zm = zones_motifs(h, reference)
        a_m = K.a_motif(g)
        if K.CINQ in mot:
            has5 = np.zeros(len(g), dtype=bool)
            for d0 in range(0, len(g), morceau):
                cd = codes_communs(h, g[d0:d0 + morceau], et[d0:d0 + morceau])
                has5[d0:d0 + morceau] = np.isin(cd, CODES_CINQ).any(axis=1)
            a_m[K.CINQ] = has5
        out.update(K.masques(mot, zm, a_m))
    if not len(h) or not len(g) or (rr is None and not c.nb_niveau):
        return out
    a = ages(h, reference)[None, :]
    noms_cases = []
    if rr is not None:
        for (k, s), v in rr.cases.items():
            noms_cases.append((f"Rareté : {nom_case(k, s)}", 3 * k + s, v == "rejeter", rr.jours(v) or 0))
            out[noms_cases[-1][0]] = np.ones(len(g), dtype=bool)
    for k in c.nb_niveau:
        out[nom_niveau(k)] = np.ones(len(g), dtype=bool)
    niv = tuple(rr.niveaux) if rr is not None else ()
    zn = zones_niveaux(h) if niv else None
    for k in niv:
        out[nom_niveau_moyenne(k)] = np.ones(len(g), dtype=bool)
    for d0 in range(0, len(g), morceau):
        sl = slice(d0, d0 + morceau)
        codes = codes_communs(h, g[sl], et[sl])
        for nom, code, rejet, jours in noms_cases:
            m = codes == code
            if not rejet:
                m &= a < jours
            out[nom][sl] = ~m.any(axis=1)
        if c.nb_niveau or niv:
            cm = elements_depuis_codes(codes)
            for k, v in c.nb_niveau.items():
                out[nom_niveau(k)][sl] = dans_plage((cm == k).sum(axis=1), v)
            for k in niv:
                bas, haut, _ = zn.zone(len(h), k)
                n = (cm == k).sum(axis=1)
                out[nom_niveau_moyenne(k)][sl] = (n >= bas) & (n <= haut)
    return out


CODES_CINQ = (3 * 5 + 0, 3 * 4 + 1, 3 * 3 + 2)          # 5 éléments : 5+0, 4+1, 3+2
_CACHE_MOTIFS: dict = {}


def _p_cinq(nb_et: int) -> float:
    from math import comb
    return sum(comb(5, a) * comb(45, 5 - a) / comb(50, 5) * comb(2, 5 - a) * comb(nb_et - 2, a - 3) / comb(nb_et, 2)
               for a in (3, 4, 5))


def zones_motifs(h: HistoriqueEM, reference: date) -> Dict[str, Optional[K.ZoneEcarts]]:
    """Écarts entre vrais tirages à 2 paires, à triplet et à 5 éléments communs, sur les tirages d'avant la date."""
    fin = h.avant(reference) if len(h) else 0
    cle = (id(h), len(h), fin, h.dates[fin - 1] if fin else None)
    if cle not in _CACHE_MOTIFS:
        if len(_CACHE_MOTIFS) > 8:
            hz0 = _CACHE_MOTIFS.get("hz")
            _CACHE_MOTIFS.clear()
            if hz0 is not None:
                _CACHE_MOTIFS["hz"] = hz0
        a = K.a_motif(h.nums[:fin])
        el = np.concatenate([np.asarray(h.nums[:fin], dtype=np.int64),
                             np.asarray(h.etoiles[:fin], dtype=np.int64) + 50], axis=1)
        a[K.CINQ] = K.evenements_cinq(el, 63)
        if "hz" not in _CACHE_MOTIFS:
            _CACHE_MOTIFS["hz"] = K.hasard_moyen(toutes_les_grilles_n(50))
        hz = dict(_CACHE_MOTIFS["hz"])
        # au hasard : le tirage i a 5 éléments communs avec l'un des i tirages d'avant avec la probabilité
        # 1 - (1 - p)^i ; écart moyen attendu = tirages / nombre de cas attendus sur tout l'historique
        if fin > 1:
            pc = {n: _p_cinq(n) for n in set(int(x) for x in h.nb_et[:fin])}
            p = np.array([pc[int(x)] for x in h.nb_et[:fin]])
            attendus = float((1 - (1 - p) ** np.arange(fin)).sum())
            hz[K.CINQ] = fin / attendus if attendus else None
        _CACHE_MOTIFS[cle] = {m: K.zone_ecarts(v, h.dates, fin, hz.get(m)) for m, v in a.items()}
    return _CACHE_MOTIFS[cle]


def toutes_les_grilles_n(n: int) -> np.ndarray:
    if n not in _TOUTES:
        from itertools import combinations
        _TOUTES[n] = np.fromiter((x for c in combinations(range(1, n + 1), 5) for x in c),
                                 dtype=np.int16).reshape(-1, 5)
    return _TOUTES[n]


def generer(h: HistoriqueEM, c: CriteresEM, regles: ReglesEM, reference: date,
            tables: Optional[TablesRarete] = None) -> ResultatGeneration:
    rng = np.random.default_rng(c.graine)
    g, et = _candidates(c, regles, rng)
    n = len(g)
    masques, tri, pai, pe = masques_simples(h, c, regles, g, et, tables)
    simples = np.ones(n, dtype=bool)
    for m in masques.values():
        simples &= m
    eliminees = {k: int((~m).sum()) for k, m in masques.items()}
    rest = np.nonzero(simples)[0]
    ok_passe = np.ones(len(rest), dtype=bool)
    for nom, m in masques_passe(h, c, g[rest], et[rest], reference).items():
        eliminees[nom] = int((~m).sum())
        ok_passe &= m
    valides = rest[ok_passe]
    filtres = c.resume()
    if not len(valides):
        trop = sorted(eliminees.items(), key=lambda kv: -kv[1])
        noms = [f"{k} ({v:,} candidates éliminées)".replace(",", " ") for k, v in trop if v]
        msg = ("Aucune candidate ne respecte tous les filtres activés. Les plus stricts : "
               + "; ".join(noms[:4]) + ". Assouplissez-les vous-même : l'application ne le fait jamais.")
        return ResultatGeneration([], n, 0, eliminees, msg, filtres)
    dernier = h.numeros(len(h) - 1) if len(h) else None
    if c.tri == "rarete":
        ordre = valides[np.lexsort((pe[valides], pai[valides], tri[valides]))]
    elif c.tri == "popularite":
        pv = popularite(g[valides], dernier, et[valides])
        ordre = valides[np.lexsort((pai[valides], tri[valides], pv))]
    elif c.tri == "mixte":
        pv = popularite(g[valides], dernier, et[valides])
        r_rare = np.empty(len(valides))
        r_rare[np.lexsort((pe[valides], pai[valides], tri[valides]))] = np.arange(len(valides))
        r_pop = np.empty(len(valides))
        r_pop[np.argsort(pv, kind="stable")] = np.arange(len(valides))
        ordre = valides[np.lexsort((r_rare, r_rare + r_pop))]
    else:
        ordre = valides[rng.permutation(len(valides))]
    utilisations: Dict[int, int] = {}
    choisies: List[int] = []
    paires_prises: set = set()
    nb_paires_possibles = len({(int(a), int(b)) for a, b in et[valides]})
    for i in ordre:
        if len(choisies) >= c.nombre:
            break
        pe_i = (int(et[i][0]), int(et[i][1]))
        if c.paires_etoiles_differentes and pe_i in paires_prises and len(paires_prises) < nb_paires_possibles:
            continue
        if c.max_communs_entre is not None and any(
                len(set(g[i].tolist()) & set(g[j].tolist())) > c.max_communs_entre for j in choisies):
            continue
        if c.max_etoiles_communes_entre is not None and any(
                len(set(et[i].tolist()) & set(et[j].tolist())) > c.max_etoiles_communes_entre for j in choisies):
            continue
        if c.max_utilisations is not None and any(utilisations.get(int(x), 0) >= c.max_utilisations for x in g[i]):
            continue
        for x in g[i]:
            utilisations[int(x)] = utilisations.get(int(x), 0) + 1
        choisies.append(int(i))
        paires_prises.add(pe_i)
    grilles = []
    for i in choisies:
        p = int(popularite(g[i:i + 1], dernier, et[i:i + 1])[0])
        grilles.append(GrilleProposee([int(x) for x in g[i]], [int(x) for x in et[i]], int(tri[i]), int(pai[i]),
                                      int(pe[i]), p))
    msg = ""
    if len(grilles) < c.nombre:
        msg = (f"Seulement {len(grilles)} grille(s) sur {c.nombre} : la diversification "
               f"(au plus {c.max_communs_entre} numéros communs entre deux grilles"
               + (f", chaque numéro au plus {c.max_utilisations} fois" if c.max_utilisations is not None else "")
               + ") ne permet pas d'en trouver davantage parmi les candidates valides.")
    return ResultatGeneration(grilles, n, int(len(valides)), eliminees, msg, filtres)


# --- contrôle d'une grille (rubrique Analyser une grille) ---------------------------------------

THEMES = {"popularite": "Popularité", "forme": "1. Forme de la grille et étoiles",
          "passe": "2. Passé de la grille", "correl": "2 bis. Corrélation avec les tirages précédents",
          "numeros": "3. Numéros et étoiles imposés ou exclus"}

NON_APPLICABLES = [
    ("Nombre de grilles à générer", "on analyse une seule grille, déjà choisie"),
    ("Candidates tirées", "sert à tirer des milliers de grilles au hasard avant de filtrer"),
    ("Numéros ou étoiles communs entre deux grilles", "compare plusieurs grilles proposées entre elles"),
    ("Paires d'étoiles toutes différentes", "concerne un lot de plusieurs grilles"),
    ("Couverture (chaque numéro au plus X fois)", "concerne un lot de plusieurs grilles"),
    ("Ordre de choix", "sert à choisir parmi les grilles qui passent les filtres"),
    ("Graine aléatoire", "sert à refaire exactement le même tirage au sort de grilles"),
]


@dataclass
class LigneControle:
    critere: str
    valeur: str
    condition: str
    ok: Optional[bool]
    theme: str = ""
    repere: str = ""


def grilles_hasard(n: int, regles: ReglesEM, graine: int = 97531) -> Tuple[np.ndarray, np.ndarray]:
    from .etude import grilles_au_hasard
    return grilles_au_hasard(n, graine, regles.etoiles_max, regles.numeros_total)


def repere(v, dist) -> str:
    dist = np.asarray(dist)
    if not len(dist):
        return ""
    if dist.dtype == bool:
        p = float(dist.mean())
        return f"{100 * p:.0f} % des grilles au hasard sont dans ce cas".replace(".", ",")
    queue = min(float((dist <= v).mean()), float((dist >= v).mean()))
    lab = "rare" if queue < 0.05 else ("peu fréquent" if queue < 0.2 else "habituel")
    if len(np.unique(dist)) <= 9:
        part = float((dist == v).mean())
        return f"{lab} · {100 * part:.0f} % des grilles au hasard ont aussi {v}".replace(".", ",")
    q10, q90 = np.percentile(dist, [10, 90])
    return f"{lab} · 8 grilles au hasard sur 10 entre {q10:.0f} et {q90:.0f}"


def controler_grille(h: HistoriqueEM, c: CriteresEM, regles: ReglesEM, numeros, etoiles, reference: date,
                     tables: Optional[TablesRarete] = None,
                     hasard: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> List[LigneControle]:
    """Passe une grille au crible de tous les critères du générateur : une ligne par critère, rangée par thème,
    avec la valeur de la grille, la condition demandée (ou « indifférent »), le résultat et un repère au hasard."""
    g = np.array([sorted(int(n) for n in numeros)], dtype=np.int16)
    et = np.array([sorted(int(e) for e in etoiles)], dtype=np.int16)
    nums, ets = [int(x) for x in g[0]], [int(x) for x in et[0]]
    tables = tables or TablesRarete.depuis(h)
    simples, tri, pai, pe = masques_simples(h, c, regles, g, et, tables)
    passe = masques_passe(h, c, g, et, reference)
    ok = {k: bool(v[0]) for k, v in {**simples, **passe}.items()}
    s = {k: int(v[0]) for k, v in structures(g).items()}
    se = {k: int(v[0]) for k, v in structures_etoiles(et).items()}
    dernier = h.numeros(len(h) - 1) if len(h) else None
    gh, eh = hasard if hasard is not None else (np.zeros((0, 5), dtype=np.int16), np.zeros((0, 2), dtype=np.int16))
    gp, ep = gh[:4000], eh[:4000]
    sh = structures(gh) if len(gh) else {}
    seh = structures_etoiles(eh) if len(eh) else {}
    lignes: List[LigneControle] = []

    def ajoute(nom, critere, valeur, condition, theme, dist=None, v=None):
        lignes.append(LigneControle(critere, str(valeur), condition if nom in ok else "indifférent", ok.get(nom),
                                    theme, repere(valeur if v is None else v, dist) if dist is not None and len(gh) else ""))

    def pl(v):
        return texte_plage(v) if v else ""

    def compte_h(ensemble, arr, taille):
        m = np.zeros(taille + 1, dtype=bool)
        m[list(ensemble)] = True
        return m[arr].sum(1)

    # popularité
    ajoute("Popularité de la combinaison", "Popularité estimée de la combinaison (sur 100)",
           int(popularite(g, dernier, et)[0]), pl(c.popularite_max),
           "popularite", popularite(gh, dernier, eh) if len(gh) else None)
    ajoute("Popularité des étoiles", "Popularité estimée des étoiles (sur 100)", int(popularite_etoiles(et)[0]),
           pl(c.popularite_etoiles_max), "popularite",
           popularite_etoiles(eh) if len(eh) else None)
    ajoute("Numéros de 1 à 31", "Numéros de 1 à 31 (les dates)", sum(1 for x in nums if x <= 31), pl(c.nb_dates),
           "popularite", (gh <= 31).sum(1))
    ajoute("Multiples de 5", "Multiples de 5", sum(1 for x in nums if x % 5 == 0), pl(c.nb_multiples_5),
           "popularite", (gh % 5 == 0).sum(1))
    sr = bool(suite_reguliere(g, 4)[0])
    ajoute("Suite régulière", "Suite régulière de 4 numéros", "oui" if sr else "non",
           {"sans": "sans", "avec": "avec"}.get(c.suite_reguliere, ""), "popularite",
           suite_reguliere(gh, 4) if len(gh) else None)
    if len(gh):
        lignes[-1].repere = lignes[-1].repere.replace("sont dans ce cas", "en ont une")
    # forme
    ajoute("Pairs / impairs", "Numéros pairs", s["pairs"], pl(c.pairs), "forme", sh.get("pairs"))
    ajoute("Numéros qui se suivent", "Paires de numéros qui se suivent", s["consecutifs"],
           {"aucun": "aucune", "au_moins_un": "au moins une",
            "exactement": pl(c.nb_consecutifs)}.get(c.consecutifs, ""), "forme", sh.get("consecutifs"))
    ajoute("Numéros bas / hauts", "Numéros bas (1 à 25)", s["bas"], pl(c.bas), "forme", sh.get("bas"))
    ajoute("Dizaines couvertes", "Dizaines couvertes", s["dizaines"], pl(c.dizaines), "forme", sh.get("dizaines"))
    ajoute("Somme des numéros", "Somme des 5 numéros", s["somme"], pl(c.somme), "forme", sh.get("somme"))
    ajoute("Numéros par dizaine", "Maximum de numéros dans une même dizaine", s["max_dizaine"],
           pl(c.max_par_dizaine), "forme", sh.get("max_dizaine"))
    ajoute("Même dernier chiffre", "Maximum de numéros avec le même dernier chiffre", s["max_unite"],
           pl(c.max_meme_finale), "forme", sh.get("max_unite"))
    ajoute("Écart plus petit / plus grand", "Écart entre le plus petit et le plus grand numéro", s["ecart"],
           pl(c.amplitude), "forme", sh.get("ecart"))
    ajoute("Étoiles paires / impaires", "Étoiles paires", se["paires_pairs"], pl(c.etoiles_paires),
           "forme", seh.get("paires_pairs"))
    ajoute("Étoiles basses / hautes", "Étoiles basses (1 à 6)", se["basses"], pl(c.etoiles_basses),
           "forme", seh.get("basses"))
    ajoute("Somme des étoiles", "Somme des 2 étoiles", se["somme"], pl(c.somme_etoiles), "forme", seh.get("somme"))
    ajoute("Étoiles qui se suivent", "Étoiles qui se suivent", "oui" if se["consecutives"] else "non",
           {"oui": "oui", "non": "non"}.get(c.etoiles_consecutives, ""), "forme",
           seh["consecutives"].astype(bool) if len(eh) else None)
    # passé
    th = tables.mesure(gp, ep) if len(gp) else (None, None, None)
    ajoute("Triplets déjà sortis", "Triplets déjà sortis ensemble (sur 10)", int(tri[0]), pl(c.max_triplets),
           "passe", th[0])
    ajoute("Cumul des paires", "Cumul des 10 paires (fois sorties ensemble)", int(pai[0]), pl(c.max_paires),
           "passe", th[1])
    ajoute("Paire d'étoiles déjà sortie", "Paire d'étoiles déjà sortie (fois)", int(pe[0]),
           pl(c.max_paire_etoiles), "passe", th[2])
    if len(h):
        recents = {int(x) for i in range(max(0, len(h) - c.nb_derniers), len(h)) for x in h.numeros(i)}
        ajoute("Numéros des derniers tirages",
               f"Numéros sortis dans {'le dernier tirage' if c.nb_derniers == 1 else f'les {c.nb_derniers} derniers tirages'}",
               len(set(nums) & recents), pl(c.repris_derniers), "passe",
               compte_h(recents, gh, 50) if len(gh) else None)
        grp = groupes_numeros(h, regles, c.taille_groupes, c.nb_derniers_stats)
        for nom, cle, v in (("Numéros chauds", "chauds", c.nb_chauds), ("Numéros froids", "froids", c.nb_froids),
                            ("Numéros en retard", "en_retard", c.nb_en_retard)):
            ajoute(nom, f"{nom} ({', '.join(map(str, sorted(grp[cle])))})", len(set(nums) & set(grp[cle])), pl(v),
                   "passe", compte_h(grp[cle], gh, 50) if len(gh) else None)
        ge = groupes_etoiles(h, regles, 3, c.nb_derniers_stats)
        for nom, cle, v in (("Étoiles chaudes", "chaudes", c.etoiles_chaudes),
                            ("Étoiles froides", "froides", c.etoiles_froides)):
            ajoute(nom, f"{nom} ({', '.join(map(str, sorted(ge[cle])))})", len(set(ets) & set(ge[cle])), pl(v),
                   "passe", compte_h(ge[cle], eh, 12) if len(eh) else None)
        der = h.etoiles_de(len(h) - 1)
        ajoute("Étoiles du dernier tirage", f"Étoiles reprises du dernier tirage ({' et '.join(map(str, der))})",
               len(set(ets) & set(der)), pl(c.etoiles_dernier), "passe", compte_h(der, eh, 12) if len(eh) else None)
        ret = retards_etoiles(h, regles)
        ajoute("Retard des étoiles", "Retard des étoiles (tirages depuis leur dernière sortie)",
               " et ".join(f"★{e} : {ret[e]}" for e in ets),
               ("chacune " + pl(c.etoile_retard_min)) if c.etoile_retard_min else "", "passe")
        p = int(h.etoiles[-1].min())
        ajoute("Plus petite étoile du tirage précédent", f"Contient la plus petite étoile du dernier tirage (★{p})",
               "oui" if p in ets else "non", {"oui": "oui", "non": "non"}.get(c.petite_etoile, ""), "passe",
               (eh == p).any(1) if len(eh) else None)
        if len(eh):
            lignes[-1].repere = lignes[-1].repere.replace("sont dans ce cas", "la contiennent")
        codes = codes_communs(h, g, et)[0]
        el = elements_depuis_codes(codes)
        codes_h = codes_communs(h, gp, ep) if len(gp) else None
        el_h = elements_depuis_codes(codes_h) if codes_h is not None else None
        for k in range(7, -1, -1):
            nom = nom_niveau(k)
            ajoute(nom, f"Tirages passés à {k} bon{'s' if k > 1 else ''} élément{'s' if k > 1 else ''}",
                   int((el == k).sum()), texte_plage(c.nb_niveau[k]) if k in c.nb_niveau else "", "passe",
                   (el_h == k).sum(1) if el_h is not None else None)
        rr = c.rarete
        if rr is not None and rr.niveaux:
            zn = zones_niveaux(h)
            for k in rr.niveaux:
                bas, haut, moy = zn.zone(len(h), k)
                nom = nom_niveau_moyenne(k)
                cond = ("pas assez de tirages" if haut >= SANS_LIMITE else
                        f"entre {bas} et {haut} (moyenne des vrais tirages {moy:.1f})".replace(".", ","))
                ajoute(nom, nom, int((el == k).sum()), cond, "passe",
                       (el_h == k).sum(1) if el_h is not None else None)
        # méthode optimum : délais de retour des groupes et limites par mois
        mo = O.mesures(h, g, et, reference)
        moh = O.mesures(h, gp, ep, reference) if len(gp) else None
        plages = c.optimum.plages(O.calculer_zones(h, reference)) if c.optimum is not None else {}
        for k in O.TAILLES:
            nom = O.nom_critere_delai(k)
            v = float(mo[("delai", k)][0])
            val = "aucun groupe déjà sorti" if np.isnan(v) else f"{v:.0f} jours"
            cond = f"de {plages[k][0]} à {plages[k][1]} jours (ou aucun groupe déjà sorti)" if k in plages else ""
            dist = moh[("delai", k)] if moh is not None else None
            ajoute(nom, nom, val, cond, "passe", dist[~np.isnan(dist)] if dist is not None else None,
                   0 if np.isnan(v) else v)
            if np.isnan(v) and dist is not None:
                lignes[-1].repere = f"{100 * float(np.isnan(dist).mean()):.0f} % des grilles au hasard n'ont aucun " \
                                    f"groupe de {k} {'éléments' if k == 5 else 'numéros'} déjà sorti"
        for k in O.LIMITES_MOIS:
            nom = O.nom_critere_mois(k)
            lim = c.optimum.mois.get(k) if c.optimum is not None else None
            ajoute(nom, nom, int(mo[("mois", k)][0]), f"au plus {lim}" if lim is not None else "", "passe",
                   moh[("mois", k)] if moh is not None else None)
        # motifs : 2 paires, triplet, 5 éléments communs
        zm = zones_motifs(h, reference)
        am = K.a_motif(g)
        am[K.CINQ] = np.isin(codes, CODES_CINQ)
        amh = K.a_motif(gp) if len(gp) else None
        for m in (K.CINQ, *K.FORMES):
            r = (c.motifs or {}).get(m)
            nom = K.nom_critere(m)
            z = zm.get(m)
            val = "oui" if bool(am[m].any()) else "non"
            cond = r.texte(m, z) if r is not None and r.active else ""
            lignes.append(LigneControle(nom, val, cond or "indifférent", ok.get(nom), "passe" if m == K.CINQ else "forme",
                                        (f"dernier vrai tirage avec ce motif il y a {z.depuis - 1} tirage(s) ; écart "
                                         f"moyen {z.moyenne:.0f}, tranche la plus chargée {z.tranche[0]} à "
                                         f"{z.tranche[1]}") if z is not None else ""))
            if amh is not None and m != K.CINQ:
                lignes[-1].repere += f" · {100 * float(amh[m].mean()):.1f} % des grilles au hasard l'ont".replace(".", ",")
        a = ages(h, reference)
        actives = dict(rr.cases) if rr is not None else {}
        for k, s_ in CASES:
            if k + s_ < 4 and (k, s_) not in actives:
                continue
            nom = f"Rareté : {nom_case(k, s_)}"
            m = codes == 3 * k + s_
            nb = int(m.sum())
            recent = int(a[m].min()) if nb else None
            valeur = f"{nb} tirage(s)" + (f", le plus récent il y a {recent} jours" if nb else "")
            ajoute(nom, nom, valeur, rr.texte_case(k, s_) if (k, s_) in actives else "", "passe")
            if codes_h is not None:
                lignes[-1].repere = repere(True, (codes_h == 3 * k + s_).any(1)).replace(
                    "sont dans ce cas", "ont au moins un tirage dans ce cas")
    # corrélation
    if c.correl is not None and c.correl_sources is not None:
        nb, ne, tot = (int(x[0]) for x in compter(g, et, c.correl_sources, c.correl))
        nbh, neh, toth = compter(gh, eh, c.correl_sources, c.correl) if len(gh) else (None, None, None)
        ajoute("Corrélation : numéros corrélés", "Numéros corrélés aux tirages précédents (sur 5)", nb,
               pl(c.correl_nums), "correl", nbh)
        ajoute("Corrélation : étoiles corrélées", "Étoiles corrélées aux tirages précédents (sur 2)", ne,
               pl(c.correl_etoiles), "correl", neh)
        ajoute("Corrélation : éléments corrélés", "Éléments corrélés aux tirages précédents (sur 7)", tot,
               pl(c.correl_total), "correl", toth)
    # imposés ou exclus
    for titre, val, imp, exc in (("Numéros", nums, c.imposes, c.exclus), ("Étoiles", ets, c.etoiles_imposees,
                                                                           c.etoiles_exclues)):
        manque = sorted(set(int(x) for x in imp) - set(val))
        lignes.append(LigneControle(f"{titre} imposés" if titre == "Numéros" else "Étoiles imposées",
                                    ", ".join(map(str, sorted(set(val) & set(imp)))) or "aucun",
                                    ("tous : " + ", ".join(map(str, sorted(imp)))) if imp else "indifférent",
                                    (not manque) if imp else None, "numeros"))
        dedans = sorted(set(int(x) for x in exc) & set(val))
        lignes.append(LigneControle(f"{titre} exclus" if titre == "Numéros" else "Étoiles exclues",
                                    ", ".join(map(str, dedans)) or "aucun",
                                    ("aucun de : " + ", ".join(map(str, sorted(exc)))) if exc else "indifférent",
                                    (not dedans) if exc else None, "numeros"))
    return lignes


def controler_lot(h: HistoriqueEM, c: CriteresEM, regles: ReglesEM, g: np.ndarray, et: np.ndarray,
                  reference: date, tables: Optional[TablesRarete] = None) -> Dict[str, Tuple[int, int]]:
    """Grille multiple : pour chaque critère réglé, (grilles simples qui le respectent, total)."""
    simples, _, _, _ = masques_simples(h, c, regles, g, et, tables)
    passe = masques_passe(h, c, g, et, reference)
    out = {k: (int(v.sum()), len(v)) for k, v in {**simples, **passe}.items()}
    if c.imposes:
        m = np.isin(g, list(c.imposes)).sum(1) == len(set(c.imposes))
        out["Numéros imposés"] = (int(m.sum()), len(g))
    if c.exclus:
        out["Numéros exclus"] = (int((~np.isin(g, list(c.exclus)).any(1)).sum()), len(g))
    if c.etoiles_imposees:
        m = np.isin(et, list(c.etoiles_imposees)).sum(1) == len(set(c.etoiles_imposees))
        out["Étoiles imposées"] = (int(m.sum()), len(g))
    if c.etoiles_exclues:
        out["Étoiles exclues"] = (int((~np.isin(et, list(c.etoiles_exclues)).any(1)).sum()), len(g))
    return out


# --- nombre exact de combinaisons restantes ------------------------------------------------------

_TOUTES: Dict[int, np.ndarray] = {}


def toutes_les_grilles(regles: ReglesEM) -> np.ndarray:
    """Les 2 118 760 combinaisons de 5 numéros sur 50, triées (calculées une fois)."""
    n = regles.numeros_total
    if n not in _TOUTES:
        from itertools import combinations
        _TOUTES[n] = np.fromiter((x for c in combinations(range(1, n + 1), 5) for x in c),
                                 dtype=np.int16).reshape(-1, 5)
    return _TOUTES[n]


@dataclass
class Restantes:
    total: int                      # toutes les combinaisons (5 numéros + 2 étoiles)
    restantes: int                  # celles qui respectent tous les critères activés
    eliminees: Dict[str, int]       # par critère : combinaisons écartées par ce critère (parmi celles qui restaient)

    @property
    def part(self) -> float:
        return self.restantes / self.total if self.total else 0.0


ETOILES_SEULES = ("Popularité des étoiles", "Étoiles paires / impaires", "Étoiles basses / hautes",
                  "Somme des étoiles", "Étoiles qui se suivent", "Étoiles chaudes", "Étoiles froides",
                  "Étoiles du dernier tirage", "Retard des étoiles", "Plus petite étoile du tirage précédent",
                  "Corrélation : étoiles corrélées", "Paire d'étoiles déjà sortie")
NUMEROS_ET_ETOILES = ("Popularité de la combinaison", "Corrélation : éléments corrélés")


def _comptes_codes(nc: np.ndarray, he: np.ndarray, paires: np.ndarray, ks=range(6)) -> np.ndarray:
    """Pour chaque grille de numéros (nc : numéros communs avec chaque tirage) et chaque paire d'étoiles :
    nombre de tirages par couple (numéros communs k, étoiles communes s), code 3k+s. (grilles, paires, 18)."""
    n_t = nc.shape[1]
    oe = np.zeros((n_t, 13), dtype=np.float32)
    oe[np.arange(n_t)[:, None], he] = 1
    op = np.zeros((n_t, len(paires)), dtype=np.float32)
    hs = np.sort(he, axis=1)
    ix = np.full((13, 13), -1, dtype=np.int64)
    ix[paires[:, 0], paires[:, 1]] = np.arange(len(paires))
    j = ix[hs[:, 0], hs[:, 1]]
    op[np.nonzero(j >= 0)[0], j[j >= 0]] = 1
    out = np.zeros((len(nc), len(paires), 18), dtype=np.int32)
    s1, s2 = paires[:, 0], paires[:, 1]
    for k in ks:                                             # numéros communs utiles seulement
        m = (nc == k).astype(np.float32)
        nk = m.sum(1)[:, None]
        ce = m @ oe                                          # (grilles, 13) : tirages à k numéros contenant l'étoile
        cp = m @ op                                          # (grilles, paires) : tirages à k numéros avec cette paire
        un = ce[:, s1] + ce[:, s2]
        out[:, :, 3 * k + 2] = np.rint(cp)
        out[:, :, 3 * k + 1] = np.rint(un - 2 * cp)
        out[:, :, 3 * k] = np.rint(nk - un + cp)
    return out


def compter_restantes(h: HistoriqueEM, c: CriteresEM, regles: ReglesEM, reference: date,
                      tables: Optional[TablesRarete] = None, morceau: int = 20000, progression=None) -> Restantes:
    """Compte exactement les combinaisons (5 numéros + 2 étoiles) qui respectent tous les critères activés, sur
    TOUTES les combinaisons possibles (aucun tirage au sort). Les critères qui ne regardent que les numéros sont
    calculés une fois par combinaison de 5 numéros, ceux qui ne regardent que les étoiles une fois par paire
    d'étoiles ; le passé de la grille (éléments communs, groupes de 5 éléments) est compté pour les 66 paires d'un
    coup."""
    from dataclasses import replace as _replace
    from itertools import combinations
    tout = toutes_les_grilles(regles)
    em = regles.etoiles_max
    toutes_paires = np.array(list(combinations(range(1, em + 1), 2)), dtype=np.int16)
    total = len(tout) * len(toutes_paires)
    tables = tables or TablesRarete.depuis(h)
    elim: Dict[str, int] = {}
    # 1. les étoiles seules (une fois par paire)
    ok_p = np.ones(len(toutes_paires), dtype=bool)
    if c.etoiles_imposees:
        ok_p &= np.isin(toutes_paires, list(c.etoiles_imposees)).sum(1) == len(set(c.etoiles_imposees))
    if c.etoiles_exclues:
        ok_p &= ~np.isin(toutes_paires, list(c.etoiles_exclues)).any(1)
    if c.etoiles_imposees or c.etoiles_exclues:
        elim["Étoiles imposées ou exclues"] = int((~ok_p).sum()) * len(tout)
    g_bidon = np.tile(np.arange(1, 6, dtype=np.int16), (len(toutes_paires), 1))
    m_e, _, _, _ = masques_simples(h, c, regles, g_bidon, toutes_paires, tables)
    for nom, m in m_e.items():
        if nom in ETOILES_SEULES:
            elim[nom] = elim.get(nom, 0) + int((ok_p & ~m).sum()) * len(tout)
            ok_p &= m
    paires = toutes_paires[ok_p]
    P = len(paires)
    # 2. les numéros seuls
    ok_n = np.ones(len(tout), dtype=bool)
    if c.imposes:
        ok_n &= np.isin(tout, list(c.imposes)).sum(1) == len(set(c.imposes))
    if c.exclus:
        ok_n &= ~np.isin(tout, list(c.exclus)).any(1)
    if c.imposes or c.exclus:
        elim["Numéros imposés ou exclus"] = int((~ok_n).sum()) * P
    g_all = tout[ok_n]
    rr = c.rarete if c.rarete is not None and c.rarete.actives else None
    lent = rr is not None and any(v != "rejeter" for v in rr.cases.values())
    mot = {m: r for m, r in (c.motifs or {}).items() if r is not None and r.active}
    zm = zones_motifs(h, reference) if mot and len(h) else {}
    mot_num = {m: r for m, r in mot.items() if m != K.CINQ and not r.accepte(zm.get(m))}
    cinq = K.CINQ in mot and len(h) > 0 and not mot[K.CINQ].accepte(zm.get(K.CINQ))   # grilles à 5 éléments écartées
    c_sans_opt = _replace(c, optimum=None, motifs={K.CINQ: mot[K.CINQ]} if cinq else {})
    opt = c.optimum if c.optimum is not None and c.optimum.actives else None
    plages = opt.plages(O.calculer_zones(h, reference)) if opt is not None else {}
    fin = h.avant(reference)
    sorties = O.sorties_avant(h, fin) if 5 in plages else None
    niv = tuple(rr.niveaux) if rr is not None else ()
    zn = zones_niveaux(h) if niv else None
    reste = 0

    def compte(nom, ok, m, poids=1):
        elim[nom] = elim.get(nom, 0) + int((ok & ~m).sum()) * poids
        return ok & m

    for d0 in range(0, len(g_all), morceau):
        if not P:
            break
        g = g_all[d0:d0 + morceau]
        m_s, _, _, _ = masques_simples(h, c, regles, g, np.tile(paires[0], (len(g), 1)), tables)
        ok = np.ones(len(g), dtype=bool)
        for nom, m in m_s.items():
            if nom not in ETOILES_SEULES and nom not in NUMEROS_ET_ETOILES:
                ok = compte(nom, ok, m, P)
        if mot_num:                                          # 2 paires, triplet : seulement les numéros
            for nom, m in K.masques(mot_num, zm, K.a_motif(g)).items():
                ok = compte(nom, ok, m, P)
        idx = np.nonzero(ok)[0]
        for tailles in ((4, 3, 2), ("mois",)):          # délais d'abord, limites par mois sur ce qui reste
            if len(idx) and opt is not None:
                ok2 = np.ones(len(idx), dtype=bool)
                for nom, m in O.masques(h, opt, g[idx], None, reference, tailles=tailles).items():
                    ok2 = compte(nom, ok2, m, P)
                idx = idx[ok2]
        gi = g[idx]
        if not len(gi):
            if progression is not None:
                progression(min(1.0, (d0 + morceau) / max(len(g_all), 1)))
            continue
        # 3. critères qui dépendent des numéros ET des étoiles : (grilles, paires)
        okgp = np.ones((len(gi), P), dtype=bool)
        conds = []
        if "Popularité de la combinaison" in m_s:            # numéros + étoiles // 5, plafonné à 100
            dernier = h.numeros(len(h) - 1) if len(h) else None
            v = np.minimum(popularite(gi, dernier, None).astype(np.int64)[:, None]
                           + (popularite_etoiles(paires) // 5)[None, :], 100)
            conds.append(("Popularité de la combinaison", dans_plage(v, c.popularite_max)))
        if "Corrélation : éléments corrélés" in m_s:         # numéros corrélés + étoiles corrélées
            nb_, ne_, _ = compter(gi, np.tile(paires[0], (len(gi), 1)), c.correl_sources, c.correl)
            _, ne_p, _ = compter(np.tile(gi[:1], (P, 1)), paires, c.correl_sources, c.correl)
            conds.append(("Corrélation : éléments corrélés",
                          dans_plage(np.asarray(nb_)[:, None] + np.asarray(ne_p)[None, :], c.correl_total)))
        for nom, mm in conds:
            elim[nom] = elim.get(nom, 0) + int((okgp & ~mm).sum())
            okgp &= mm
        if len(h) and (rr is not None or c.nb_niveau or cinq):
            if lent:
                for j in range(P):
                    for nom, mm in masques_passe(h, c_sans_opt, gi, np.tile(paires[j], (len(gi), 1)),
                                                 reference).items():
                        elim[nom] = elim.get(nom, 0) + int((okgp[:, j] & ~mm).sum())
                        okgp[:, j] &= mm
            else:
                nc = numeros_communs_brut(h, gi)
                ks = range(6) if (c.nb_niveau or niv) else sorted({k for k, _ in (rr.cases if rr is not None else {})}
                                                                   | ({3, 4, 5} if cinq else set()))
                cc = _comptes_codes(nc, np.asarray(h.etoiles, dtype=np.int64), paires.astype(np.int64), ks)
                conds = []
                if rr is not None:
                    for (k, s_), v in rr.cases.items():
                        conds.append((f"Rareté : {nom_case(k, s_)}", cc[:, :, 3 * k + s_] == 0))
                if c.nb_niveau or niv:
                    par_el = np.zeros((len(gi), P, 8), dtype=np.int32)
                    for k in range(6):
                        for s_ in range(3):
                            par_el[:, :, k + s_] += cc[:, :, 3 * k + s_]
                    for k, v in c.nb_niveau.items():
                        conds.append((nom_niveau(k), dans_plage(par_el[:, :, k], v)))
                    for k in niv:
                        bas, haut, _ = zn.zone(len(h), k)
                        n = par_el[:, :, k]
                        conds.append((nom_niveau_moyenne(k), (n >= bas) & (n <= haut)))
                if cinq:
                    has5 = (cc[:, :, 15] + cc[:, :, 13] + cc[:, :, 11]) > 0
                    conds.append((K.nom_critere(K.CINQ), ~has5))
                for nom, mm in conds:
                    elim[nom] = elim.get(nom, 0) + int((okgp & ~mm).sum())
                    okgp &= mm
        if 5 in plages:
            a, b = plages[5]
            nc5 = numeros_communs_brut(h, gi, fin)
            d5 = O.delai5_toutes_paires(sorties, h, fin, gi, nc5, paires.astype(np.int64), reference.toordinal())
            mm = np.isnan(d5) | ((d5 >= a) & (d5 <= b))
            nom = O.nom_critere_delai(5)
            elim[nom] = elim.get(nom, 0) + int((okgp & ~mm).sum())
            okgp &= mm
        reste += int(okgp.sum())
        if progression is not None:
            progression(min(1.0, (d0 + morceau) / max(len(g_all), 1)))
    return Restantes(total, reste, {k: v for k, v in elim.items() if v})


def numeros_communs_brut(h: HistoriqueEM, g: np.ndarray, fin: Optional[int] = None) -> np.ndarray:
    """Numéros communs (grilles, tirages) en entiers 8 bits, produit de matrices en virgule flottante."""
    fin = len(h) if fin is None else fin
    o = np.zeros((len(g), 51), dtype=np.float32)
    o[np.arange(len(g))[:, None], np.asarray(g, dtype=np.int64)] = 1
    return (o @ h.onehot_f[:fin].T).astype(np.int8)

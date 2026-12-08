"""Générateur de grilles EuroDreams (section 6.5).

1. Tirer un grand nombre de candidates au hasard (200 000 par défaut).
2. Ne garder que celles qui respectent tous les filtres activés, sur l'historique complet.
3. Classer les valides par rareté (triplets déjà sortis, puis cumul des paires).
4. Retenir les meilleures en les diversifiant.
Une grille qui viole un filtre activé n'est jamais proposée, et aucun filtre n'est assoupli
automatiquement : si rien ne passe, le résultat nomme les filtres trop stricts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from keno import motifs as K

from . import optimum as O
from .analyses import popularite, structures
from .config import ReglesED
from .correlation import ReglesCorrel, SourcesTirage, compter
from .moteur import (HistoriqueED, ReglesRarete, TablesRarete, ages, codes_communs, elements_depuis_codes,
                     nom_case, SANS_LIMITE, zones_niveaux)


@dataclass
class CriteresED:
    # 1. forme de la grille (None = indifférent)
    pairs: int | None = None
    consecutifs: str = "indifferent"          # indifferent, aucun, au_moins_un, exactement
    nb_consecutifs: int = 1
    bas: int | None = None                    # nombre de numéros de 1 à 20
    dizaines: tuple[int, int] | None = None
    somme: tuple[int, int] | None = None
    dreams_imposes: list[int] = field(default_factory=list)   # vide = libre
    dreams_exclus: list[int] = field(default_factory=list)
    popularite_max: int | None = None
    max_par_dizaine: int | None = None        # au plus X numéros dans une même dizaine
    max_meme_finale: int | None = None        # au plus X numéros finissant par le même chiffre
    amplitude: tuple[int, int] | None = None  # écart entre le plus petit et le plus grand numéro
    nb_dates: tuple[int, int] | None = None   # numéros de 1 à 31 (les dates, très joués)
    nb_multiples_5: tuple[int, int] | None = None
    suite_reguliere: str = "indifferent"      # indifferent, sans, avec (4 numéros à intervalles réguliers)
    # 2. passé de la grille
    rarete: ReglesRarete | None = None        # None = bloc désactivé
    nb_niveau: dict[int, tuple[int | None, int | None]] = field(default_factory=dict)
    max_triplets: int | None = None
    max_paires: int | None = None
    repris_derniers: tuple[int, int] | None = None   # numéros présents dans les N derniers tirages
    nb_derniers: int = 1
    nb_chauds: tuple[int, int] | None = None         # parmi les 10 numéros les plus sortis
    nb_froids: tuple[int, int] | None = None         # parmi les 10 numéros les moins sortis
    nb_en_retard: tuple[int, int] | None = None      # parmi les 10 numéros absents depuis le plus longtemps
    dream_dernier: str = "indifferent"               # indifferent, different, identique (au dernier tiré)
    dream_retard_min: int | None = None              # N°Dream absent depuis au moins N tirages
    optimum: O.ReglesOptimum | None = None           # délais de retour des groupes et limites par mois
    motifs: dict = field(default_factory=dict)       # 2 paires, triplet (règles K.RegleMotif)
    # corrélation avec les tirages précédents (EuroDreams, EuroMillions, Loto) : None = indifférent
    correl: ReglesCorrel | None = None
    correl_sources: SourcesTirage | None = None      # tirages précédents du tirage visé
    correl_nums: tuple[int | None, int | None] | None = None    # numéros corrélés (sur 6) : (min, max)
    correl_dream: str = "indifferent"                # indifferent, oui, non
    correl_total: tuple[int | None, int | None] | None = None   # éléments corrélés (sur 7) : (min, max)
    # 3. numéros imposés ou exclus
    imposes: list[int] = field(default_factory=list)
    exclus: list[int] = field(default_factory=list)
    # 4. réglages de la génération
    nombre: int = 5
    candidates: int = 200000
    max_communs_entre: int | None = 2
    dreams_differents: bool = True
    max_utilisations: int | None = None      # chaque numéro au plus X fois dans l'ensemble des grilles
    tri: str = "rarete"                      # indifferent, rarete, popularite ou mixte
    graine: int | None = None

    def resume(self) -> list[str]:
        r = []
        if self.pairs is not None:
            r.append(f"numéros pairs : {texte_plage(borne(self.pairs))}")
        if self.consecutifs == "aucun":
            r.append("aucun numéro qui se suit")
        elif self.consecutifs == "au_moins_un":
            r.append("au moins une paire de numéros qui se suivent")
        elif self.consecutifs in ("exactement", "plage"):
            r.append(f"paires de numéros qui se suivent : {texte_plage(borne(self.nb_consecutifs))}")
        if self.bas is not None:
            r.append(f"numéros bas (1 à 20) : {texte_plage(borne(self.bas))}")
        if self.dizaines:
            r.append(f"de {self.dizaines[0]} à {self.dizaines[1]} dizaines couvertes")
        if self.somme:
            r.append(f"somme de {self.somme[0]} à {self.somme[1]}")
        if self.dreams_imposes:
            r.append("N°Dream parmi " + ", ".join(map(str, self.dreams_imposes)))
        if self.dreams_exclus:
            r.append("N°Dream exclus : " + ", ".join(map(str, self.dreams_exclus)))
        if self.popularite_max is not None:
            r.append(f"popularité estimée (sur 100) : {texte_plage(borne(self.popularite_max, 'max'))}")
        if self.max_par_dizaine is not None:
            r.append(f"numéros dans une même dizaine (maximum) : {texte_plage(borne(self.max_par_dizaine, 'max'))}")
        if self.max_meme_finale is not None:
            r.append(f"numéros avec le même dernier chiffre (maximum) : "
                     f"{texte_plage(borne(self.max_meme_finale, 'max'))}")
        for nom, v in (("écart entre le plus petit et le plus grand numéro", self.amplitude),
                       ("numéros de 1 à 31", self.nb_dates), ("multiples de 5", self.nb_multiples_5)):
            if v:
                r.append(f"{nom} : de {v[0]} à {v[1]}")
        if self.suite_reguliere == "sans":
            r.append("pas de suite régulière de 4 numéros")
        elif self.suite_reguliere == "avec":
            r.append("au moins une suite régulière de 4 numéros")
        if self.rarete is not None:
            r += self.rarete.resume()
        for k, (a, b) in sorted(self.nb_niveau.items(), reverse=True):
            if a is not None and a == b:
                r.append(f"exactement {a} tirage(s) à {k} {'bons éléments' if k > 1 else 'bon élément'}")
            elif a is not None and b is not None:
                r.append(f"entre {a} et {b} tirage(s) à {k} {'bons éléments' if k > 1 else 'bon élément'}")
            else:
                r.append(f"{k} {'bons éléments' if k > 1 else 'bon élément'} : " + (f"au moins {a} " if a is not None else "")
                         + (f"au plus {b} " if b is not None else "") + "tirage(s)")
        if self.optimum is not None:
            r += self.optimum.resume()
        r += K.resume(self.motifs)
        if self.max_triplets is not None:
            r.append(f"triplets déjà sortis : {texte_plage(borne(self.max_triplets, 'max'))}")
        if self.max_paires is not None:
            r.append(f"cumul des paires : {texte_plage(borne(self.max_paires, 'max'))}")
        if self.repris_derniers:
            r.append(f"numéros sortis dans {'le dernier tirage' if self.nb_derniers == 1 else f'les {self.nb_derniers} derniers tirages'}"
                     f" : de {self.repris_derniers[0]} à {self.repris_derniers[1]}")
        for nom, v in (("numéros chauds (10 plus sortis)", self.nb_chauds),
                       ("numéros froids (10 moins sortis)", self.nb_froids),
                       ("numéros en retard (10 absents depuis le plus longtemps)", self.nb_en_retard)):
            if v:
                r.append(f"{nom} : de {v[0]} à {v[1]}")
        if self.dream_dernier == "different":
            r.append("N°Dream différent du dernier tiré")
        elif self.dream_dernier == "identique":
            r.append("N°Dream identique au dernier tiré")
        if self.dream_retard_min is not None:
            r.append(f"N°Dream absent depuis (tirages) : {texte_plage(borne(self.dream_retard_min, 'min'))}")
        if self.correl_actif:
            for nom, v in (("numéros corrélés aux tirages précédents (sur 6)", self.correl_nums),
                           ("éléments corrélés aux tirages précédents (sur 7)", self.correl_total)):
                if v:
                    r.append(f"{nom} : {texte_plage(v)}")
            if self.correl_dream in ("oui", "non"):
                r.append("N°Dream " + ("corrélé" if self.correl_dream == "oui" else "non corrélé")
                         + " aux tirages précédents")
            r.append(f"corrélation : {self.correl.resume()}")
        if self.max_utilisations is not None:
            r.append(f"chaque numéro au plus {self.max_utilisations} fois dans l'ensemble des grilles")
        r_tri = {"indifferent": "ordre de choix : au hasard", "popularite": "ordre de choix : les moins jouées d'abord",
                 "mixte": "ordre de choix : mélange rareté et popularité"}.get(self.tri)
        if r_tri:
            r.append(r_tri)
        if self.imposes:
            r.append("numéros imposés : " + ", ".join(map(str, sorted(self.imposes))))
        if self.exclus:
            r.append("numéros exclus : " + ", ".join(map(str, sorted(self.exclus))))
        return r or ["aucun filtre"]

    @property
    def correl_actif(self) -> bool:
        return self.correl is not None and self.correl_sources is not None and (
            bool(self.correl_nums) or bool(self.correl_total) or self.correl_dream in ("oui", "non"))


def texte_plage(v: tuple[int | None, int | None]) -> str:
    """(min, max) -> « exactement 3 », « au moins 2 », « au plus 4 », « entre 2 et 5 »."""
    a, b = v
    if a is not None and a == b:
        return f"exactement {a}"
    if a is not None and b is not None:
        return f"entre {a} et {b}"
    return f"au moins {a}" if a is not None else f"au plus {b}"


def borne(v, sens: str = "eq"):
    """Valeur unique (ancien format) ou (min, max) -> (min, max). sens : eq (exactement), max (au plus), min (au moins)."""
    if v is None or isinstance(v, tuple):
        return v
    v = int(v)
    return {"eq": (v, v), "max": (None, v), "min": (v, None)}[sens]


def dans_plage(x, v):
    ok = np.ones(np.shape(x), dtype=bool)
    if v[0] is not None:
        ok &= x >= v[0]
    if v[1] is not None:
        ok &= x <= v[1]
    return ok


def suite_reguliere(g: np.ndarray, longueur: int = 4) -> np.ndarray:
    """Vrai si la grille contient `longueur` numéros à intervalles réguliers (ex. 5-10-15-20 ou 3-4-5-6)."""
    o = np.zeros((len(g), 41 + 40 * longueur), dtype=bool)
    np.put_along_axis(o, g.astype(np.int64), True, axis=1)
    res = np.zeros(len(g), dtype=bool)
    for pas in range(1, 14):
        for depart in range(1, 41 - pas * (longueur - 1)):
            m = o[:, depart]
            for k in range(1, longueur):
                m = m & o[:, depart + k * pas]
            res |= m
    return res


def numeros_chauds_froids(h: HistoriqueED, regles: ReglesED, taille: int = 10) -> dict[str, list[int]]:
    """Sur tout l'historique : 10 numéros les plus sortis, 10 les moins sortis, 10 absents depuis le plus longtemps."""
    tous = list(range(1, regles.numeros_total + 1))
    freq = {n: 0 for n in tous}
    dernier = {n: -1 for n in tous}
    for i in range(len(h)):
        for x in h.numeros(i):
            freq[int(x)] += 1
            dernier[int(x)] = i
    return {"chauds": sorted(tous, key=lambda n: (-freq[n], n))[:taille],
            "froids": sorted(tous, key=lambda n: (freq[n], n))[:taille],
            "en_retard": sorted(tous, key=lambda n: (dernier[n], n))[:taille]}


def retards_dream(h: HistoriqueED, regles: ReglesED) -> dict[int, int]:
    """Nombre de tirages depuis la dernière sortie de chaque N°Dream (0 = sorti au dernier tirage)."""
    out = {}
    for d in range(0, regles.dreams_total + 1):
        idx = [i for i in range(len(h)) if int(h.dreams[i]) == d]
        out[d] = len(h) - 1 - idx[-1] if idx else len(h)
    return out


@dataclass
class GrilleProposee:
    numeros: list[int]
    dream: int
    triplets: int
    paires: int
    popularite: int


@dataclass
class ResultatGeneration:
    grilles: list[GrilleProposee]
    candidates: int
    valides: int
    eliminees: dict[str, int]          # filtre -> nombre de candidates qu'il élimine à lui seul
    message: str = ""
    filtres: list[str] = field(default_factory=list)


def _candidates(c: CriteresED, regles: ReglesED, rng) -> tuple[np.ndarray, np.ndarray]:
    imposes = sorted({int(n) for n in c.imposes})
    exclus = {int(n) for n in c.exclus}
    if len(imposes) > 6:
        raise ValueError("6 numéros imposés au maximum")
    if exclus & set(imposes):
        raise ValueError("Un numéro est à la fois imposé et exclu")
    pool = np.array([n for n in range(1, regles.numeros_total + 1) if n not in exclus and n not in imposes])
    manque = 6 - len(imposes)
    if len(pool) < manque:
        raise ValueError("Trop de numéros exclus : impossible de compléter une grille")
    dreams = [d for d in range(1, regles.dreams_total + 1)
              if (not c.dreams_imposes or d in c.dreams_imposes) and d not in c.dreams_exclus]
    if not dreams:
        raise ValueError("Aucun N°Dream possible avec ces choix")
    m = int(c.candidates)
    if manque:
        tirage = pool[np.argsort(rng.random((m, len(pool))), axis=1)[:, :manque]]
        g = np.concatenate([np.tile(imposes, (m, 1)), tirage], axis=1) if imposes else tirage
    else:
        g = np.tile(imposes, (m, 1))
    g = np.sort(g, axis=1).astype(np.int16)
    dr = np.array(dreams, dtype=np.int16)[rng.integers(0, len(dreams), m)]
    # dédoublonnage
    cle = np.concatenate([g, dr[:, None]], axis=1)
    _, uniques = np.unique(cle, axis=0, return_index=True)
    uniques.sort()
    return g[uniques], dr[uniques]


def masques_simples(h: HistoriqueED, c: CriteresED, regles: ReglesED, g: np.ndarray, dr: np.ndarray,
                    tables: TablesRarete | None = None) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Filtres rapides (forme, popularité, triplets, chauds/froids, N°Dream...) : nom -> booléen par grille.
    Renvoie aussi (triplets déjà sortis, cumul des paires)."""
    masques: dict[str, np.ndarray] = {}
    s = structures(g)
    if c.pairs is not None:
        masques["Pairs / impairs"] = dans_plage(s["pairs"], borne(c.pairs))
    if c.consecutifs == "aucun":
        masques["Numéros qui se suivent"] = s["consecutifs"] == 0
    elif c.consecutifs == "au_moins_un":
        masques["Numéros qui se suivent"] = s["consecutifs"] >= 1
    elif c.consecutifs in ("exactement", "plage"):
        masques["Numéros qui se suivent"] = dans_plage(s["consecutifs"], borne(c.nb_consecutifs))
    if c.bas is not None:
        masques["Numéros bas / hauts"] = dans_plage(s["bas"], borne(c.bas))
    if c.dizaines:
        masques["Dizaines couvertes"] = (s["dizaines"] >= c.dizaines[0]) & (s["dizaines"] <= c.dizaines[1])
    if c.somme:
        masques["Somme des numéros"] = (s["somme"] >= c.somme[0]) & (s["somme"] <= c.somme[1])
    if c.popularite_max is not None:
        dernier = h.numeros(len(h) - 1) if len(h) else None
        masques["Popularité"] = dans_plage(popularite(g, dernier), borne(c.popularite_max, "max"))
    def entre(x, v):
        return (x >= v[0]) & (x <= v[1])

    if c.max_par_dizaine is not None:
        diz = np.minimum(g // 10, 3)
        cnt = np.stack([(diz == k).sum(1) for k in range(4)], 1)
        masques["Numéros par dizaine"] = dans_plage(cnt.max(1), borne(c.max_par_dizaine, "max"))
    if c.max_meme_finale is not None:
        fin = g % 10
        cnt = np.stack([(fin == k).sum(1) for k in range(10)], 1)
        masques["Même dernier chiffre"] = dans_plage(cnt.max(1), borne(c.max_meme_finale, "max"))
    if c.amplitude:
        masques["Écart plus petit / plus grand"] = entre(g.max(1) - g.min(1), c.amplitude)
    if c.nb_dates:
        masques["Numéros de 1 à 31"] = entre((g <= 31).sum(1), c.nb_dates)
    if c.nb_multiples_5:
        masques["Multiples de 5"] = entre((g % 5 == 0).sum(1), c.nb_multiples_5)
    if c.suite_reguliere in ("sans", "avec"):
        sr = suite_reguliere(g, 4)
        masques["Suite régulière"] = ~sr if c.suite_reguliere == "sans" else sr
    if len(h):
        def compte(ensemble):
            m = np.zeros(regles.numeros_total + 1, dtype=bool)
            m[list(ensemble)] = True
            return m[g].sum(1)
        if c.repris_derniers:
            recents = {int(x) for i in range(max(0, len(h) - c.nb_derniers), len(h)) for x in h.numeros(i)}
            masques["Numéros des derniers tirages"] = entre(compte(recents), c.repris_derniers)
        groupes = numeros_chauds_froids(h, regles)
        for nom, cle, v in (("Numéros chauds", "chauds", c.nb_chauds), ("Numéros froids", "froids", c.nb_froids),
                            ("Numéros en retard", "en_retard", c.nb_en_retard)):
            if v:
                masques[nom] = entre(compte(groupes[cle]), v)
        if c.dream_dernier == "different":
            masques["N°Dream différent du dernier"] = dr != int(h.dreams[-1])
        elif c.dream_dernier == "identique":
            masques["N°Dream identique au dernier"] = dr == int(h.dreams[-1])
        if c.dream_retard_min is not None:
            ret = retards_dream(h, regles)
            masques["Retard du N°Dream"] = dans_plage(
                np.array([ret[int(d)] for d in range(regles.dreams_total + 1)])[dr], borne(c.dream_retard_min, "min"))
    if c.correl_actif:
        nb, d, tot = compter(g, dr, c.correl_sources, c.correl)
        if c.correl_nums:
            masques["Corrélation : numéros corrélés"] = dans_plage(nb, c.correl_nums)
        if c.correl_dream in ("oui", "non"):
            masques["Corrélation : N°Dream corrélé"] = d if c.correl_dream == "oui" else ~d
        if c.correl_total:
            masques["Corrélation : éléments corrélés"] = dans_plage(tot, c.correl_total)
    tables = tables or TablesRarete.depuis(h)
    tri, pai = tables.mesure(g)
    if c.max_triplets is not None:
        masques["Triplets déjà sortis"] = dans_plage(tri, borne(c.max_triplets, "max"))
    if c.max_paires is not None:
        masques["Cumul des paires"] = dans_plage(pai, borne(c.max_paires, "max"))
    return masques, tri, pai


def nom_niveau_moyenne(k: int) -> str:
    return f"Ma méthode : tirages à {k} {'bons éléments' if k > 1 else 'bon élément'} (normale des vrais tirages)"


def masques_passe(h: HistoriqueED, c: CriteresED, g: np.ndarray, dr: np.ndarray, reference: date,
                  morceau: int = 20000) -> dict[str, np.ndarray]:
    """Filtres sur les tirages passés : une entrée par règle de rareté activée (case par case) et par
    contrainte « nombre de tirages à k bons éléments ». Booléen = la grille respecte la règle."""
    out: dict[str, np.ndarray] = {}
    rr = c.rarete if c.rarete is not None and c.rarete.actives else None
    if len(h) and len(g) and c.optimum is not None and c.optimum.actives:
        out.update(O.masques(h, c.optimum, g, reference))
    mot = {m: r for m, r in (c.motifs or {}).items() if r is not None and r.active}
    if len(h) and len(g) and mot:
        out.update(K.masques(mot, zones_motifs(h, reference), K.a_motif(g, 3)))
    if not len(h) or not len(g) or (rr is None and not c.nb_niveau):
        return out
    a = ages(h, reference)[None, :]
    noms_cases = []
    if rr is not None:
        for (k, d), v in rr.cases.items():
            code = 2 * k + int(d)
            jours = rr.jours(v)
            noms_cases.append((f"Rareté : {nom_case(k, d)}", code, v == "rejeter", jours or 0))
            out[noms_cases[-1][0]] = np.ones(len(g), dtype=bool)
    for k in c.nb_niveau:
        out[f"Tirages à {k} {'bons éléments' if k > 1 else 'bon élément'}"] = np.ones(len(g), dtype=bool)
    niv = tuple(rr.niveaux) if rr is not None else ()
    zn = zones_niveaux(h) if niv else None
    for k in niv:
        out[nom_niveau_moyenne(k)] = np.ones(len(g), dtype=bool)
    for d0 in range(0, len(g), morceau):
        sl = slice(d0, d0 + morceau)
        codes = codes_communs(h, g[sl], dr[sl])
        for nom, code, rejet, jours in noms_cases:
            m = codes == code
            if not rejet:
                m &= a < jours
            out[nom][sl] = ~m.any(axis=1)
        if niv:
            cm = elements_depuis_codes(codes)
            for k in niv:
                bas, haut, _ = zn.zone(len(h), k)
                n = (cm == k).sum(axis=1)
                out[nom_niveau_moyenne(k)][sl] = (n >= bas) & (n <= haut)
        if c.nb_niveau:
            cm = elements_depuis_codes(codes)
            for k, (mini, maxi) in c.nb_niveau.items():
                nb = (cm == k).sum(axis=1)
                ok = np.ones(len(nb), dtype=bool)
                if mini is not None:
                    ok &= nb >= mini
                if maxi is not None:
                    ok &= nb <= maxi
                out[f"Tirages à {k} {'bons éléments' if k > 1 else 'bon élément'}"][sl] = ok
    return out


def generer(h: HistoriqueED, c: CriteresED, regles: ReglesED, reference: date) -> ResultatGeneration:
    rng = np.random.default_rng(c.graine)
    g, dr = _candidates(c, regles, rng)
    n = len(g)
    masques, tri, pai = masques_simples(h, c, regles, g, dr)
    simples = np.ones(n, dtype=bool)
    for m in masques.values():
        simples &= m
    eliminees = {k: int((~m).sum()) for k, m in masques.items()}
    # filtres sur le passé (plus coûteux) : calculés sur les candidates qui passent les autres
    rest = np.nonzero(simples)[0]
    ok_passe = np.ones(len(rest), dtype=bool)
    for nom, m in masques_passe(h, c, g[rest], dr[rest], reference).items():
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

    # classement par rareté puis diversification
    dernier = h.numeros(len(h) - 1) if len(h) else None
    if c.tri == "indifferent":
        ordre = valides[rng.permutation(len(valides))]
    elif c.tri == "popularite":
        pv = popularite(g[valides], dernier)
        ordre = valides[np.lexsort((pai[valides], tri[valides], pv))]
    elif c.tri == "mixte":
        pv = popularite(g[valides], dernier)
        r_rare = np.empty(len(valides))
        r_rare[np.lexsort((pai[valides], tri[valides]))] = np.arange(len(valides))
        r_pop = np.empty(len(valides))
        r_pop[np.argsort(pv, kind="stable")] = np.arange(len(valides))
        ordre = valides[np.lexsort((r_rare, r_rare + r_pop))]
    else:
        ordre = valides[np.lexsort((pai[valides], tri[valides]))]
    pop = popularite(g[ordre[:5000]], dernier)
    utilisations: dict[int, int] = {}
    choisies: list[int] = []
    dreams_pris: set[int] = set()
    nb_dreams_possibles = len(set(dr[valides].tolist()))
    for rang, i in enumerate(ordre):
        if len(choisies) >= c.nombre:
            break
        if c.dreams_differents and int(dr[i]) in dreams_pris and len(dreams_pris) < nb_dreams_possibles:
            continue
        if c.max_communs_entre is not None and any(
                len(set(g[i].tolist()) & set(g[j].tolist())) > c.max_communs_entre for j in choisies):
            continue
        if c.max_utilisations is not None and any(utilisations.get(int(x), 0) >= c.max_utilisations for x in g[i]):
            continue
        for x in g[i]:
            utilisations[int(x)] = utilisations.get(int(x), 0) + 1
        choisies.append(int(i))
        dreams_pris.add(int(dr[i]))
        if c.dreams_differents and len(dreams_pris) >= nb_dreams_possibles:
            dreams_pris = set()       # tous les N°Dream possibles ont servi : on recommence un tour
    grilles = []
    pos = {int(i): k for k, i in enumerate(ordre[:5000])}
    for i in choisies:
        p = int(pop[pos[i]]) if i in pos else int(popularite(g[i:i + 1])[0])
        grilles.append(GrilleProposee([int(x) for x in g[i]], int(dr[i]), int(tri[i]), int(pai[i]), p))
    msg = ""
    if len(grilles) < c.nombre:
        msg = (f"Seulement {len(grilles)} grille(s) sur {c.nombre} : la diversification "
               f"(au plus {c.max_communs_entre} numéros communs entre deux grilles"
               + (f", chaque numéro au plus {c.max_utilisations} fois" if c.max_utilisations is not None else "")
               + ") ne permet pas d'en trouver davantage parmi les candidates valides.")
    return ResultatGeneration(grilles, n, int(len(valides)), eliminees, msg, filtres)


# --- contrôle d'une grille (rubrique Analyser une grille) ---------------------------------------

THEMES = {"popularite": "Popularité", "forme": "1. Forme de la grille et N°Dream",
          "passe": "2. Passé de la grille", "correl": "2 bis. Corrélation avec les tirages précédents",
          "numeros": "3. Numéros imposés ou exclus"}

NON_APPLICABLES = [
    ("Nombre de grilles à générer", "on analyse une seule grille, déjà choisie"),
    ("Candidates tirées", "sert à tirer des milliers de grilles au hasard avant de filtrer"),
    ("Numéros communs entre deux grilles", "compare plusieurs grilles proposées entre elles"),
    ("N°Dream tous différents", "concerne un lot de plusieurs grilles"),
    ("Couverture (chaque numéro au plus X fois)", "concerne un lot de plusieurs grilles"),
    ("Ordre de choix", "sert à choisir parmi les grilles qui passent les filtres"),
    ("Graine aléatoire", "sert à refaire exactement le même tirage au sort de grilles"),
]


@dataclass
class LigneControle:
    critere: str
    valeur: str
    condition: str          # « indifférent » si le critère n'est pas activé
    ok: bool | None         # None = critère non activé (affiché pour information)
    theme: str = ""
    repere: str = ""        # où se situe la grille par rapport à des grilles au hasard


def grilles_hasard(n: int, regles: ReglesED, graine: int = 97531) -> tuple[np.ndarray, np.ndarray]:
    """Échantillon fixe de grilles au hasard, pour situer une grille (« habituel », « rare »...)."""
    rng = np.random.default_rng(graine)
    g = np.sort(np.argsort(rng.random((n, regles.numeros_total)), axis=1)[:, :6] + 1, axis=1).astype(np.int16)
    return g, rng.integers(1, regles.dreams_total + 1, n).astype(np.int16)


def repere(v, dist) -> str:
    """Situe la valeur v d'une grille dans la répartition `dist` obtenue sur des grilles au hasard."""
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


def controler_grille(h: HistoriqueED, c: CriteresED, regles: ReglesED, numeros, dream: int,
                     reference: date, tables: TablesRarete | None = None,
                     hasard: tuple[np.ndarray, np.ndarray] | None = None) -> list[LigneControle]:
    """Passe une grille au crible de tous les critères du générateur : une ligne par critère, rangée
    par thème, avec la valeur de la grille, la condition demandée (ou « indifférent »), le résultat et,
    si `hasard` est fourni, un repère par rapport à des grilles tirées au hasard."""
    g = np.array([sorted(int(n) for n in numeros)], dtype=np.int16)
    dr = np.array([int(dream)], dtype=np.int16)
    nums = [int(x) for x in g[0]]
    tables = tables or TablesRarete.depuis(h)
    simples, tri, pai = masques_simples(h, c, regles, g, dr, tables)
    passe = masques_passe(h, c, g, dr, reference)
    ok = {k: bool(v[0]) for k, v in {**simples, **passe}.items()}
    s = {k: int(v[0]) for k, v in structures(g).items()}
    dernier = h.numeros(len(h) - 1) if len(h) else None
    pop = int(popularite(g, dernier)[0])
    gh, dh = hasard if hasard is not None else (np.zeros((0, 6), dtype=np.int16), np.zeros(0, dtype=np.int16))
    gp, dp = gh[:4000], dh[:4000]          # échantillon réduit pour les calculs sur le passé
    sh = structures(gh) if len(gh) else {}
    lignes: list[LigneControle] = []

    def ajoute(nom, critere, valeur, condition, theme, dist=None, v=None):
        lignes.append(LigneControle(critere, str(valeur), condition if nom in ok else "indifférent", ok.get(nom),
                                    theme, repere(valeur if v is None else v, dist) if dist is not None and len(gh) else ""))

    def pl(v):
        return f"de {v[0]} à {v[1]}" if v else ""

    def tp(v, sens="eq"):
        return texte_plage(borne(v, sens)) if v is not None else ""

    def compte_h(ensemble):
        m = np.zeros(regles.numeros_total + 1, dtype=bool)
        m[list(ensemble)] = True
        return m[gh].sum(1)

    # popularité
    ajoute("Popularité", "Popularité estimée (sur 100)", pop,
           tp(c.popularite_max, "max"), "popularite",
           popularite(gh, dernier) if len(gh) else None)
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
    ajoute("Pairs / impairs", "Numéros pairs", s["pairs"], tp(c.pairs), "forme", sh.get("pairs"))
    ajoute("Numéros qui se suivent", "Paires de numéros qui se suivent", s["consecutifs"],
           {"aucun": "aucune", "au_moins_un": "au moins une",
            "exactement": tp(c.nb_consecutifs), "plage": tp(c.nb_consecutifs)}.get(c.consecutifs, ""), "forme", sh.get("consecutifs"))
    ajoute("Numéros bas / hauts", "Numéros bas (1 à 20)", s["bas"], tp(c.bas), "forme", sh.get("bas"))
    ajoute("Dizaines couvertes", "Dizaines couvertes", s["dizaines"], pl(c.dizaines), "forme", sh.get("dizaines"))
    ajoute("Somme des numéros", "Somme des numéros", s["somme"], pl(c.somme), "forme", sh.get("somme"))
    diz = [min(x // 10, 3) for x in nums]
    dzh = np.minimum(gh // 10, 3)
    ajoute("Numéros par dizaine", "Maximum de numéros dans une même dizaine", max(diz.count(k) for k in range(4)),
           tp(c.max_par_dizaine, "max"), "forme", np.stack([(dzh == k).sum(1) for k in range(4)], 1).max(1)
           if len(gh) else None)
    fins = [x % 10 for x in nums]
    ajoute("Même dernier chiffre", "Maximum de numéros avec le même dernier chiffre",
           max(fins.count(k) for k in range(10)), tp(c.max_meme_finale, "max"), "forme",
           np.stack([(gh % 10 == k).sum(1) for k in range(10)], 1).max(1) if len(gh) else None)
    ajoute("Écart plus petit / plus grand", "Écart entre le plus petit et le plus grand numéro",
           max(nums) - min(nums), pl(c.amplitude), "forme", gh.max(1) - gh.min(1) if len(gh) else None)
    bon = (not c.dreams_imposes or int(dream) in c.dreams_imposes) and int(dream) not in c.dreams_exclus
    cond = ("parmi " + ", ".join(map(str, c.dreams_imposes))) if c.dreams_imposes else \
        ("pas " + ", ".join(map(str, c.dreams_exclus))) if c.dreams_exclus else "indifférent"
    lignes.append(LigneControle("N°Dream imposé ou exclu", str(dream), cond,
                                bon if (c.dreams_imposes or c.dreams_exclus) else None, "forme"))
    # passé
    th = tables.mesure(gp) if len(gp) else (None, None)
    ajoute("Triplets déjà sortis", "Triplets déjà sortis ensemble", int(tri[0]), tp(c.max_triplets, "max"),
           "passe", th[0])
    ajoute("Cumul des paires", "Cumul des 15 paires (fois sorties ensemble)", int(pai[0]), tp(c.max_paires, "max"),
           "passe", th[1])
    if len(h):
        recents = {int(x) for i in range(max(0, len(h) - c.nb_derniers), len(h)) for x in h.numeros(i)}
        ajoute("Numéros des derniers tirages",
               f"Numéros sortis dans {'le dernier tirage' if c.nb_derniers == 1 else f'les {c.nb_derniers} derniers tirages'}",
               len(set(nums) & recents), pl(c.repris_derniers), "passe", compte_h(recents) if len(gh) else None)
        grp = numeros_chauds_froids(h, regles)
        for nom, cle, v in (("Numéros chauds", "chauds", c.nb_chauds), ("Numéros froids", "froids", c.nb_froids),
                            ("Numéros en retard", "en_retard", c.nb_en_retard)):
            ajoute(nom, f"{nom} ({', '.join(map(str, sorted(grp[cle])))})", len(set(nums) & set(grp[cle])), pl(v),
                   "passe", compte_h(grp[cle]) if len(gh) else None, len(set(nums) & set(grp[cle])))
        der = int(h.dreams[-1])
        ajoute("N°Dream différent du dernier" if c.dream_dernier != "identique" else "N°Dream identique au dernier",
               f"N°Dream par rapport au dernier tiré ({der})", "identique" if int(dream) == der else "différent",
               {"different": "différent", "identique": "identique"}.get(c.dream_dernier, ""), "passe")
        lignes[-1].repere = "1 grille au hasard sur 5 a le même N°Dream que le dernier tiré"
        ret = retards_dream(h, regles)
        ajoute("Retard du N°Dream", "N°Dream absent depuis (tirages)", ret[int(dream)],
               tp(c.dream_retard_min, "min"), "passe")
        lignes[-1].repere = "retards actuels : " + ", ".join(f"{d} → {ret[d]}" for d in range(1, regles.dreams_total + 1))
        codes = codes_communs(h, g, dr)[0]
        el = elements_depuis_codes(codes)
        codes_h = codes_communs(h, gp, dp) if len(gp) else None
        el_h = elements_depuis_codes(codes_h) if codes_h is not None else None
        for k in range(7, -1, -1):
            nom = f"Tirages à {k} {'bons éléments' if k > 1 else 'bon élément'}"
            cond = texte_plage(c.nb_niveau[k]) if k in c.nb_niveau else ""
            ajoute(nom, f"Tirages passés à {k} bon{'s' if k > 1 else ''} élément{'s' if k > 1 else ''}",
                   int((el == k).sum()), cond, "passe", (el_h == k).sum(1) if el_h is not None else None)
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
        mo = O.mesures(h, g, reference)
        moh = O.mesures(h, gp, reference) if len(gp) else None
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
                                    f"groupe de {k} déjà sorti"
        # motifs : 2 paires, triplet
        zm = zones_motifs(h, reference)
        am = K.a_motif(g, 3)
        amh = K.a_motif(gp, 3) if len(gp) else None
        for m in K.FORMES:
            r = (c.motifs or {}).get(m)
            nom = K.nom_critere(m)
            z = zm.get(m)
            cond = r.texte(m, z) if r is not None and r.active else ""
            lignes.append(LigneControle(nom, "oui" if bool(am[m].any()) else "non", cond or "indifférent", ok.get(nom),
                                        "forme",
                                        (f"dernier vrai tirage avec ce motif il y a {z.depuis - 1} tirage(s) ; écart "
                                         f"moyen {z.moyenne:.0f}, tranche la plus chargée {z.tranche[0]} à "
                                         f"{z.tranche[1]}") if z is not None else ""))
            if amh is not None:
                lignes[-1].repere += f" · {100 * float(amh[m].mean()):.1f} % des grilles au hasard l'ont".replace(".", ",")
        for k in O.LIMITES_MOIS:
            nom = O.nom_critere_mois(k)
            lim = c.optimum.mois.get(k) if c.optimum is not None else None
            ajoute(nom, nom, int(mo[("mois", k)][0]), f"au plus {lim}" if lim is not None else "", "passe",
                   moh[("mois", k)] if moh is not None else None)
        a = ages(h, reference)
        actives = dict(rr.cases) if rr is not None else {}
        for k, d in [(k, d) for k in range(6, -1, -1) for d in (True, False)]:
            if k < 3 and (k, d) not in actives:
                continue
            nom = f"Rareté : {nom_case(k, d)}"
            m = codes == 2 * k + int(d)
            nb = int(m.sum())
            recent = int(a[m].min()) if nb else None
            valeur = f"{nb} tirage(s)" + (f", le plus récent il y a {recent} jours" if nb else "")
            cond = rr.texte_case(k, d) if (k, d) in actives else ""
            ajoute(nom, f"Rareté : {nom_case(k, d)}", valeur, cond, "passe",
                   (codes_h == 2 * k + int(d)).any(1) if codes_h is not None else None)
            if codes_h is not None:
                lignes[-1].repere = repere(True, (codes_h == 2 * k + int(d)).any(1)).replace(
                    "sont dans ce cas", "ont au moins un tirage dans ce cas")
    # corrélation
    if c.correl is not None and c.correl_sources is not None:
        nb, d, tot = (int(x[0]) for x in compter(g, dr, c.correl_sources, c.correl))
        nbh, ddh, toth = compter(gh, dh, c.correl_sources, c.correl) if len(gh) else (None, None, None)
        ajoute("Corrélation : numéros corrélés", "Numéros corrélés aux tirages précédents (sur 6)", nb,
               texte_plage(c.correl_nums) if c.correl_nums else "", "correl", nbh)
        ajoute("Corrélation : N°Dream corrélé", "N°Dream corrélé aux tirages précédents", "oui" if d else "non",
               {"oui": "oui", "non": "non"}.get(c.correl_dream, ""), "correl", ddh)
        if ddh is not None:
            lignes[-1].repere = repere(True, ddh).replace("sont dans ce cas", "ont un N°Dream corrélé")
        ajoute("Corrélation : éléments corrélés", "Éléments corrélés aux tirages précédents (sur 7)", tot,
               texte_plage(c.correl_total) if c.correl_total else "", "correl", toth)
    # numéros imposés ou exclus
    manque = sorted(set(int(x) for x in c.imposes) - set(nums))
    lignes.append(LigneControle("Numéros imposés", ", ".join(map(str, sorted(set(nums) & set(c.imposes)))) or "aucun",
                                ("tous : " + ", ".join(map(str, sorted(c.imposes)))) if c.imposes else "indifférent",
                                (not manque) if c.imposes else None, "numeros"))
    dedans = sorted(set(int(x) for x in c.exclus) & set(nums))
    lignes.append(LigneControle("Numéros exclus", ", ".join(map(str, dedans)) or "aucun",
                                ("aucun de : " + ", ".join(map(str, sorted(c.exclus)))) if c.exclus else "indifférent",
                                (not dedans) if c.exclus else None, "numeros"))
    return lignes


def controler_lot(h: HistoriqueED, c: CriteresED, regles: ReglesED, g: np.ndarray, dr: np.ndarray,
                  reference: date, tables: TablesRarete | None = None) -> dict[str, tuple[int, int]]:
    """Grille multiple : pour chaque critère réglé, (grilles simples qui le respectent, total)."""
    simples, _, _ = masques_simples(h, c, regles, g, dr, tables)
    passe = masques_passe(h, c, g, dr, reference)
    out = {k: (int(v.sum()), len(v)) for k, v in {**simples, **passe}.items()}
    if c.imposes:
        m = np.isin(g, list(c.imposes)).sum(1) == len(set(c.imposes))
        out["Numéros imposés"] = (int(m.sum()), len(g))
    if c.exclus:
        m = ~np.isin(g, list(c.exclus)).any(1)
        out["Numéros exclus"] = (int(m.sum()), len(g))
    if c.dreams_imposes or c.dreams_exclus:
        m = np.array([(not c.dreams_imposes or int(d) in c.dreams_imposes) and int(d) not in c.dreams_exclus
                      for d in dr])
        out["N°Dream imposé ou exclu"] = (int(m.sum()), len(g))
    return out


# --- nombre exact de combinaisons restantes ------------------------------------------------------

_TOUTES: dict = {}
_CACHE_MOTIFS: dict = {}


def zones_motifs(h: HistoriqueED, reference: date) -> dict:
    """Écarts entre vrais tirages à 2 paires et à triplet, sur les tirages d'avant la date."""
    fin = h.avant(reference) if len(h) else 0
    cle = (id(h), len(h), fin, h.dates[fin - 1] if fin else None)
    if cle not in _CACHE_MOTIFS:
        if len(_CACHE_MOTIFS) > 8:
            hz0 = _CACHE_MOTIFS.get("hz")
            _CACHE_MOTIFS.clear()
            if hz0 is not None:
                _CACHE_MOTIFS["hz"] = hz0
        if "hz" not in _CACHE_MOTIFS:
            from itertools import combinations
            if 40 not in _TOUTES:
                _TOUTES[40] = np.fromiter((x for c in combinations(range(1, 41), 6) for x in c),
                                          dtype=np.int16).reshape(-1, 6)
            _CACHE_MOTIFS["hz"] = K.hasard_moyen(_TOUTES[40], 3)
        hz = _CACHE_MOTIFS["hz"]
        a = K.a_motif(h.nums[:fin], 3)
        _CACHE_MOTIFS[cle] = {m: K.zone_ecarts(v, h.dates, fin, hz.get(m)) for m, v in a.items()}
    return _CACHE_MOTIFS[cle]


def toutes_les_grilles(regles: ReglesED) -> np.ndarray:
    """Les 3 838 380 combinaisons de 6 numéros sur 40, triées (calculées une fois)."""
    n = regles.numeros_total
    if n not in _TOUTES:
        from itertools import combinations
        _TOUTES[n] = np.fromiter((x for c in combinations(range(1, n + 1), 6) for x in c), dtype=np.int16).reshape(-1, 6)
    return _TOUTES[n]


@dataclass
class Restantes:
    total: int                      # toutes les combinaisons (6 numéros + 1 N°Dream)
    restantes: int                  # celles qui respectent tous les critères activés
    eliminees: dict[str, int]       # par critère : combinaisons écartées par ce critère (parmi celles qui restaient)

    @property
    def part(self) -> float:
        return self.restantes / self.total if self.total else 0.0


DEPEND_DU_DREAM = ("N°Dream différent du dernier", "N°Dream identique au dernier", "Retard du N°Dream",
                   "Corrélation : N°Dream corrélé", "Corrélation : éléments corrélés")


def compter_restantes(h: HistoriqueED, c: CriteresED, regles: ReglesED, reference: date,
                      tables: TablesRarete | None = None, morceau: int = 250000, progression=None) -> Restantes:
    """Compte exactement les combinaisons (6 numéros + N°Dream) qui respectent tous les critères activés, sur
    TOUTES les combinaisons possibles (aucun tirage au sort). Les critères qui ne regardent que les numéros sont
    calculés une fois par combinaison de 6 numéros ; ceux qui dépendent du N°Dream, une fois par N°Dream."""
    from dataclasses import replace as _replace
    tout = toutes_les_grilles(regles)
    nd = regles.dreams_total
    total = len(tout) * nd
    tables = tables or TablesRarete.depuis(h)
    elim: dict[str, int] = {}
    ok_n = np.ones(len(tout), dtype=bool)
    if c.imposes:
        ok_n &= np.isin(tout, list(c.imposes)).sum(1) == len(set(c.imposes))
    if c.exclus:
        ok_n &= ~np.isin(tout, list(c.exclus)).any(1)
    if c.imposes or c.exclus:
        elim["Numéros imposés ou exclus"] = int((~ok_n).sum()) * nd
    dreams = [d for d in range(1, nd + 1)
              if (not c.dreams_imposes or d in c.dreams_imposes) and d not in c.dreams_exclus]
    g_all = tout[ok_n]
    if len(dreams) < nd:
        elim["N°Dream imposé ou exclu"] = len(g_all) * (nd - len(dreams))
    mot = {m: r for m, r in (c.motifs or {}).items() if r is not None and r.active}
    zm = zones_motifs(h, reference) if mot and len(h) else {}
    mot_num = {m: r for m, r in mot.items() if not r.accepte(zm.get(m))}
    c_sans_opt = _replace(c, optimum=None, motifs={})
    reste = 0

    def compte(nom, ok, m, poids=1):
        elim[nom] = elim.get(nom, 0) + int((ok & ~m).sum()) * poids
        return ok & m

    for d0 in range(0, len(g_all), morceau):
        g = g_all[d0:d0 + morceau]
        # 1. critères sur les numéros seuls (le N°Dream n'y change rien)
        m_s, _, _ = masques_simples(h, c, regles, g, np.full(len(g), dreams[0] if dreams else 1, dtype=np.int16), tables)
        ok = np.ones(len(g), dtype=bool)
        for nom, m in m_s.items():
            if nom not in DEPEND_DU_DREAM:
                ok = compte(nom, ok, m, len(dreams))
        idx = np.nonzero(ok)[0]
        if len(idx) and c.optimum is not None and c.optimum.actives:
            ok2 = np.ones(len(idx), dtype=bool)
            for nom, m in O.masques(h, c.optimum, g[idx], reference).items():
                ok2 = compte(nom, ok2, m, len(dreams))
            idx = idx[ok2]
        if len(idx) and mot_num:                             # 2 paires, triplet : seulement les numéros
            ok2 = np.ones(len(idx), dtype=bool)
            for nom, m in K.masques(mot_num, zm, K.a_motif(g[idx], 3)).items():
                ok2 = compte(nom, ok2, m, len(dreams))
            idx = idx[ok2]
        # 2. critères qui dépendent du N°Dream, et passé de la grille (éléments communs)
        gi = g[idx]
        for d in dreams:
            if not len(gi):
                break
            dr = np.full(len(gi), d, dtype=np.int16)
            ok3 = np.ones(len(gi), dtype=bool)
            if any(n in m_s for n in DEPEND_DU_DREAM):
                m_d, _, _ = masques_simples(h, c, regles, gi, dr, tables)
                for nom in DEPEND_DU_DREAM:
                    if nom in m_d:
                        ok3 = compte(nom, ok3, m_d[nom])
            j = np.nonzero(ok3)[0]
            if len(j):
                ok4 = np.ones(len(j), dtype=bool)
                for nom, m in masques_passe(h, c_sans_opt, gi[j], dr[j], reference).items():
                    ok4 = compte(nom, ok4, m)
                reste += int(ok4.sum())
        if progression is not None:
            progression(min(1.0, (d0 + morceau) / max(len(g_all), 1)))
    return Restantes(total, reste, {k: v for k, v in elim.items() if v})

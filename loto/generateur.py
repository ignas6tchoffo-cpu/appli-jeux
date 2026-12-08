"""Générateur de grilles Loto (cahier des charges, section 6).

1. Tirer des grilles candidates au hasard (200 000 par défaut, réglable).
2. Filtres de forme (rapides) : ils réduisent la liste avant le gros calcul.
3. Méthode de rareté (section 4) sur l'historique comparable, puis filtres des 3 éléments communs.
4. Filtre de corrélation, s'il est activé.
5. Classement par rareté (triplets, paires ou les deux) puis diversification (au plus 2 éléments communs
   entre deux grilles proposées, par défaut).
Tous les critères sont des intervalles (indifférent, exactement, au moins, au plus, entre) et sont sur
« Indifférent » par défaut. Aucun filtre n'est assoupli en silence : si trop peu de grilles passent, le résultat
nomme les filtres les plus stricts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np

from keno import motifs as K

from .analyses import NOMS_STRUCTURES, structures
from . import optimum as O
from .config import ReglesLoto, moins
from .correlation import ReglesCorrel, SourcesTirage, compter
from .moteur import (HistoriqueLoto, ReglesMethode, TablesRarete, elements_communs, elements_grilles, evaluer,
                     hist_methode, mesures_trois)

Plage = Optional[Tuple[Optional[int], Optional[int]]]
FORMES = ["pairs", "bas", "somme", "consecutifs", "max_dizaine", "dizaines", "dates", "max_unite", "ecart"]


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


@dataclass
class CriteresLoto:
    # méthode de rareté et 3 éléments communs
    methode: Optional[ReglesMethode] = None          # None = indifférent
    trois_bande: Plage = None                         # tirages ayant exactement 3 éléments communs
    trois_anciennete: Plage = None                    # âge (mois) du plus récent tirage à 3 éléments
    nb_niveau: Dict[int, Tuple[Optional[int], Optional[int]]] = field(default_factory=dict)
    max_triplets: Plage = None                        # triplets d'éléments déjà sortis (sur 20)
    max_paires: Plage = None                          # cumul des 15 paires d'éléments
    optimum: Optional[O.ReglesOptimum] = None         # délais de retour des groupes et limites par mois
    motifs: Dict[str, K.RegleMotif] = field(default_factory=dict)   # 2 paires, triplet
    # forme de la grille (intervalle par forme)
    formes: Dict[str, Tuple[Optional[int], Optional[int]]] = field(default_factory=dict)
    # Numéro Chance
    chances_autorisees: List[int] = field(default_factory=list)     # vide = toutes
    chances_exclues: List[int] = field(default_factory=list)
    # numéros imposés ou exclus
    imposes: List[int] = field(default_factory=list)
    exclus: List[int] = field(default_factory=list)
    # corrélation
    correl: Optional[ReglesCorrel] = None
    correl_sources: Optional[SourcesTirage] = None
    correl_nums: Plage = None                         # numéros corrélés (sur 5)
    correl_chance: Plage = None                       # Chance corrélé (0 ou 1)
    correl_total: Plage = None                        # éléments corrélés (sur 6)
    # génération
    nombre: int = 6
    candidates: int = 200000
    max_communs_entre: Optional[int] = 2              # éléments communs (numéros + Chance) entre deux grilles
    classement: str = "les_deux"                      # triplets, paires, les_deux, hasard
    graine: Optional[int] = None

    @property
    def correl_actif(self) -> bool:
        return self.correl is not None and self.correl_sources is not None and (
            bool(self.correl_nums) or bool(self.correl_chance) or bool(self.correl_total))

    def resume(self, T: Optional[date] = None) -> List[str]:
        r = []
        if self.methode is not None and self.methode.actives:
            r += [f"méthode : {x}" for x in self.methode.resume(T)]
        if self.trois_bande:
            r.append(f"tirages à exactement 3 éléments communs : {texte_plage(self.trois_bande)}")
        if self.trois_anciennete:
            r.append(f"âge du plus récent tirage à 3 éléments (mois) : {texte_plage(self.trois_anciennete)}")
        for k, v in sorted(self.nb_niveau.items(), reverse=True):
            r.append(f"tirages à {k} élément{'s' if k > 1 else ''} communs : {texte_plage(v)}")
        if self.max_triplets:
            r.append(f"triplets d'éléments déjà sortis : {texte_plage(self.max_triplets)}")
        if self.max_paires:
            r.append(f"cumul des paires d'éléments : {texte_plage(self.max_paires)}")
        if self.optimum is not None and self.optimum.actives:
            r += [f"optimum : {x}" for x in self.optimum.resume()]
        r += K.resume(self.motifs)
        for cle in FORMES:
            if self.formes.get(cle):
                r.append(f"{NOMS_STRUCTURES[cle].lower()} : {texte_plage(self.formes[cle])}")
        if self.chances_autorisees:
            r.append("Numéro Chance parmi : " + ", ".join(map(str, sorted(self.chances_autorisees))))
        if self.chances_exclues:
            r.append("Numéro Chance exclu : " + ", ".join(map(str, sorted(self.chances_exclues))))
        if self.imposes:
            r.append("numéros imposés : " + ", ".join(map(str, sorted(self.imposes))))
        if self.exclus:
            r.append("numéros exclus : " + ", ".join(map(str, sorted(self.exclus))))
        if self.correl_actif:
            if self.correl_nums:
                r.append(f"numéros corrélés (sur 5) : {texte_plage(self.correl_nums)}")
            if self.correl_chance:
                r.append(f"Chance corrélé (0 ou 1) : {texte_plage(self.correl_chance)}")
            if self.correl_total:
                r.append(f"éléments corrélés (sur 6) : {texte_plage(self.correl_total)}")
            r.append(f"corrélation : {self.correl.resume()}")
        return r or ["aucun filtre (tout sur « Indifférent »)"]


@dataclass
class GrilleProposee:
    numeros: List[int]
    chance: int
    triplets: int
    paires: int
    nb_trois: int
    age_trois: int


@dataclass
class ResultatGeneration:
    grilles: List[GrilleProposee]
    candidates: int
    valides: int
    eliminees: Dict[str, int]
    message: str = ""
    filtres: List[str] = field(default_factory=list)


def chances_possibles(c: CriteresLoto, regles: ReglesLoto) -> List[int]:
    ok = [x for x in range(1, regles.chance_total + 1)
          if (not c.chances_autorisees or x in c.chances_autorisees) and x not in c.chances_exclues]
    if not ok:
        raise ValueError("Aucun Numéro Chance possible avec ces réglages (liste autorisée et exclusions)")
    return ok


def _candidates(c: CriteresLoto, regles: ReglesLoto, rng) -> Tuple[np.ndarray, np.ndarray]:
    imposes = sorted({int(n) for n in c.imposes})
    exclus = {int(n) for n in c.exclus}
    if len(imposes) > 5:
        raise ValueError("5 numéros imposés au maximum")
    if exclus & set(imposes):
        raise ValueError("Un numéro est à la fois imposé et exclu")
    pool = np.array([n for n in range(1, regles.numeros_total + 1) if n not in exclus and n not in imposes])
    manque = 5 - len(imposes)
    if len(pool) < manque:
        raise ValueError("Trop de numéros exclus : impossible de compléter une grille")
    chs = np.array(chances_possibles(c, regles))
    m = int(c.candidates)
    if manque:
        tirage = pool[np.argsort(rng.random((m, len(pool))), axis=1)[:, :manque]]
        g = np.concatenate([np.tile(imposes, (m, 1)), tirage], axis=1) if imposes else tirage
    else:
        g = np.tile(imposes, (m, 1))
    ch = chs[rng.integers(0, len(chs), size=m)]
    g = np.sort(g, axis=1).astype(np.int16)
    cle = np.concatenate([g, ch[:, None]], axis=1)
    _, uniques = np.unique(cle, axis=0, return_index=True)
    uniques.sort()
    return g[uniques], ch[uniques].astype(np.int16)


def masques_simples(c: CriteresLoto, g: np.ndarray, ch: np.ndarray) -> Dict[str, np.ndarray]:
    """Filtres rapides (forme, Chance, corrélation) : nom -> booléen par grille."""
    out: Dict[str, np.ndarray] = {}
    s = structures(g)
    for cle in FORMES:
        v = c.formes.get(cle)
        if v:
            out[NOMS_STRUCTURES[cle]] = dans_plage(s[cle], v)
    if c.chances_autorisees:
        out["Numéro Chance autorisé"] = np.isin(ch, c.chances_autorisees)
    if c.chances_exclues:
        out["Numéro Chance exclu"] = ~np.isin(ch, c.chances_exclues)
    if c.correl_actif:
        nb, nc, tot = compter(g, ch, c.correl_sources, c.correl)
        if c.correl_nums:
            out["Corrélation : numéros corrélés"] = dans_plage(nb, c.correl_nums)
        if c.correl_chance:
            out["Corrélation : Chance corrélé"] = dans_plage(nc, c.correl_chance)
        if c.correl_total:
            out["Corrélation : éléments corrélés"] = dans_plage(tot, c.correl_total)
    return out


NOM_METHODE = "Méthode de rareté (6, 5 et 4 éléments)"


def masques_passe(h: HistoriqueLoto, c: CriteresLoto, elems: np.ndarray, T: date,
                  tables: TablesRarete) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Méthode de rareté, filtres des 3 éléments, nombre de tirages par niveau, triplets et paires.
    Renvoie aussi (triplets, paires, nombre de tirages à 3 éléments, âge du plus récent) pour le classement."""
    out: Dict[str, np.ndarray] = {}
    n = len(elems)
    if c.methode is not None and c.methode.actives and n:
        out[NOM_METHODE] = evaluer(h, elems, T, c.methode)
    if c.optimum is not None and c.optimum.actives and n and len(h):
        out.update(O.masques(h, c.optimum, elems[:, :5], T))     # tirages principaux seulement
    mot = {m: r for m, r in (c.motifs or {}).items() if r is not None and r.active}
    if mot and n and len(h):
        out.update(K.masques(mot, zones_motifs(h, T), K.a_motif(elems[:, :5])))
    h = hist_methode(h, c.methode)               # éléments communs : 2nd tirages compris si la case est cochée
    nb3, age3 = mesures_trois(h, elems, T) if n else (np.zeros(0, dtype=int), np.zeros(0, dtype=int))
    if c.trois_bande:
        out["3 éléments : nombre de tirages"] = dans_plage(nb3, c.trois_bande)
    if c.trois_anciennete:
        a, b = c.trois_anciennete
        m = np.ones(n, dtype=bool)
        jours_T = T.toordinal()
        if a is not None:
            m &= (age3 < 0) | (age3 >= jours_T - moins(T, 0, int(a)).toordinal())
        if b is not None:
            m &= (age3 >= 0) & (age3 <= jours_T - moins(T, 0, int(b)).toordinal())
        out["3 éléments : ancienneté du plus récent"] = m
    if c.nb_niveau and n:
        fin = h.avant(T)
        for d0 in range(0, n, 20000):
            k = elements_communs(h, elems[d0:d0 + 20000], fin)
            for niv, v in c.nb_niveau.items():
                nom = f"Tirages à {niv} élément{'s' if niv > 1 else ''} communs"
                out.setdefault(nom, np.ones(n, dtype=bool))[d0:d0 + 20000] = dans_plage((k == niv).sum(1), v)
    tri, pai = tables.mesure(elems) if n else (np.zeros(0, dtype=int), np.zeros(0, dtype=int))
    if c.max_triplets:
        out["Triplets déjà sortis"] = dans_plage(tri, c.max_triplets)
    if c.max_paires:
        out["Cumul des paires"] = dans_plage(pai, c.max_paires)
    return out, tri, pai, nb3, age3


def generer(h: HistoriqueLoto, c: CriteresLoto, regles: ReglesLoto, T: date,
            tables: Optional[TablesRarete] = None) -> ResultatGeneration:
    rng = np.random.default_rng(c.graine)
    g, ch = _candidates(c, regles, rng)
    n = len(g)
    simples = masques_simples(c, g, ch)
    ok = np.ones(n, dtype=bool)
    for m in simples.values():
        ok &= m
    eliminees = {k: int((~m).sum()) for k, m in simples.items()}
    rest = np.nonzero(ok)[0]
    elems = elements_grilles(g[rest], ch[rest])
    tables = tables or TablesRarete.depuis(h, h.avant(T))
    passe, tri, pai, nb3, age3 = masques_passe(h, c, elems, T, tables)
    ok_p = np.ones(len(rest), dtype=bool)
    for nom, m in passe.items():
        eliminees[nom] = int((~m).sum())
        ok_p &= m
    val = np.nonzero(ok_p)[0]                 # indices dans `rest`
    filtres = c.resume(T)
    if not len(val):
        trop = sorted(eliminees.items(), key=lambda kv: -kv[1])
        noms = [f"{k} ({v:,} candidates éliminées)".replace(",", " ") for k, v in trop if v]
        msg = ("Aucune candidate ne respecte tous les filtres activés. Les plus stricts : " + "; ".join(noms[:4])
               + ". Augmentez le nombre de candidates ou assouplissez un filtre vous-même : "
                 "l'application ne le fait jamais.")
        return ResultatGeneration([], n, 0, eliminees, msg, filtres)
    if c.classement == "triplets":
        ordre = val[np.lexsort((pai[val], tri[val]))]
    elif c.classement == "paires":
        ordre = val[np.lexsort((tri[val], pai[val]))]
    elif c.classement == "les_deux":
        r_t = np.empty(len(val)); r_t[np.argsort(tri[val], kind="stable")] = np.arange(len(val))
        r_p = np.empty(len(val)); r_p[np.argsort(pai[val], kind="stable")] = np.arange(len(val))
        ordre = val[np.lexsort((pai[val], tri[val], r_t + r_p))]
    else:
        ordre = val[rng.permutation(len(val))]
    choisies: List[int] = []
    for i in ordre:
        if len(choisies) >= c.nombre:
            break
        if c.max_communs_entre is not None and any(
                len(set(elems[i].tolist()) & set(elems[j].tolist())) > c.max_communs_entre for j in choisies):
            continue
        choisies.append(int(i))
    grilles = [GrilleProposee([int(x) for x in elems[i, :5]], int(elems[i, 5] - 49), int(tri[i]), int(pai[i]),
                              int(nb3[i]), int(age3[i])) for i in choisies]
    msg = ""
    if len(grilles) < c.nombre:
        msg = (f"Seulement {len(grilles)} grille(s) sur {c.nombre} : {len(val)} candidate(s) passent les filtres, "
               f"et la diversification (au plus {c.max_communs_entre} éléments communs entre deux grilles) "
               "ne permet pas d'en retenir davantage. Augmentez le nombre de candidates ou assouplissez un filtre.")
    return ResultatGeneration(grilles, n, int(len(val)), eliminees, msg, filtres)


# --- contrôle d'une grille (Analyser une grille) -------------------------------------------------

THEMES = {"methode": "1. Méthode de rareté", "optimum": "1 bis. Méthode optimum (délais de retour, limites par mois)",
          "trois": "2. Trois éléments communs et rareté",
          "forme": "3. Forme de la grille", "chance": "4. Numéro Chance, numéros imposés ou exclus",
          "correl": "5. Corrélation avec les tirages précédents"}


@dataclass
class LigneControle:
    critere: str
    valeur: str
    condition: str
    ok: Optional[bool]
    theme: str = ""
    repere: str = ""


def repere(v, dist) -> str:
    dist = np.asarray(dist)
    if not len(dist):
        return ""
    queue = min(float((dist <= v).mean()), float((dist >= v).mean()))
    lab = "rare" if queue < 0.05 else ("peu fréquent" if queue < 0.2 else "habituel")
    if len(np.unique(dist)) <= 9:
        part = float((dist == v).mean())
        return f"{lab} · {100 * part:.0f} % des grilles au hasard ont aussi {v}"
    q10, q90 = np.percentile(dist, [10, 90])
    return f"{lab} · 8 grilles au hasard sur 10 entre {q10:.0f} et {q90:.0f}"


def controler_grille(h: HistoriqueLoto, c: CriteresLoto, regles: ReglesLoto, numeros, chance, T: date,
                     tables: Optional[TablesRarete] = None, hasard: Optional[np.ndarray] = None) -> List[LigneControle]:
    """Passe une grille au crible de tous les critères du générateur : une ligne par critère, rangée par thème,
    avec la valeur de la grille, la condition demandée (ou « indifférent »), le résultat et un repère au hasard."""
    g = np.array([sorted(int(n) for n in numeros)], dtype=np.int16)
    ch = np.array([int(chance)], dtype=np.int16)
    e = elements_grilles(g, ch)
    tables = tables or TablesRarete.depuis(h, h.avant(T))
    simples = masques_simples(c, g, ch)
    passe, tri, pai, nb3, age3 = masques_passe(h, c, e, T, tables)
    h = hist_methode(h, c.methode)
    ok = {k: bool(v[0]) for k, v in {**simples, **passe}.items()}
    hz = hasard if hasard is not None else np.zeros((0, 6), dtype=np.int64)
    hz = hz[:3000]
    sh = structures(hz[:, :5]) if len(hz) else {}
    lignes: List[LigneControle] = []

    def ajoute(nom, critere, valeur, condition, theme, dist=None, v=None):
        lignes.append(LigneControle(critere, str(valeur), condition if nom in ok else "indifférent", ok.get(nom),
                                    theme, repere(valeur if v is None else v, dist) if dist is not None and len(hz) else ""))

    pl = lambda v: texte_plage(v) if v else ""
    # méthode
    if c.methode is not None and c.methode.actives:
        ajoute(NOM_METHODE, NOM_METHODE, "acceptée" if ok[NOM_METHODE] else "rejetée",
               "règles de la méthode (détail plus haut)", "methode")
    else:
        lignes.append(LigneControle(NOM_METHODE, "non appliquée", "indifférent", None, "methode"))
    # méthode optimum (tirages principaux seulement)
    if len(h):
        hp = O.principal(h)
        mo = O.mesures(hp, g, T)
        moh = O.mesures(hp, hz[:, :5], T) if len(hz) else None
        plages = c.optimum.plages(O.calculer_zones(hp, T)) if c.optimum is not None else {}
        for kk in O.TAILLES:
            nom = O.nom_critere_delai(kk)
            v = float(mo[("delai", kk)][0])
            val = "aucun groupe déjà sorti" if np.isnan(v) else f"{v:.0f} jours"
            cond = f"de {plages[kk][0]} à {plages[kk][1]} jours (ou aucun groupe déjà sorti)" if kk in plages else ""
            dist = moh[("delai", kk)] if moh is not None else None
            ajoute(nom, nom, val, cond, "optimum", dist[~np.isnan(dist)] if dist is not None else None,
                   0 if np.isnan(v) else v)
            if np.isnan(v) and dist is not None:
                lignes[-1].repere = f"{100 * float(np.isnan(dist).mean()):.0f} % des grilles au hasard n'ont aucun " \
                                    f"groupe de {kk} numéros déjà sorti"
        for kk in O.LIMITES_MOIS:
            nom = O.nom_critere_mois(kk)
            lim = c.optimum.mois.get(kk) if c.optimum is not None else None
            ajoute(nom, nom, int(mo[("mois", kk)][0]), f"au plus {lim}" if lim is not None else "", "optimum",
                   moh[("mois", kk)] if moh is not None else None)
        # motifs : 2 paires, triplet (tirages principaux)
        zm = zones_motifs(h, T)
        am = K.a_motif(g)
        amh = K.a_motif(hz[:, :5]) if len(hz) else None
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
    # 3 éléments
    if len(hz):
        nb3h, age3h = mesures_trois(h, hz, T)
        trih, paih = tables.mesure(hz)
    else:
        nb3h = age3h = trih = paih = None
    ajoute("3 éléments : nombre de tirages", "Tirages ayant exactement 3 éléments communs", int(nb3[0]),
           pl(c.trois_bande), "trois", nb3h)
    mois_txt = "aucun" if age3[0] < 0 else f"{age3[0]} jours (≈ {age3[0] / 30.44:.1f} mois)"
    ajoute("3 éléments : ancienneté du plus récent", "Âge du plus récent tirage à 3 éléments", mois_txt,
           (pl(c.trois_anciennete) + " mois") if c.trois_anciennete else "", "trois")
    fin = h.avant(T)
    k = elements_communs(h, e, fin)[0] if fin else np.zeros(0, dtype=int)
    for niv in sorted(c.nb_niveau, reverse=True):
        nom = f"Tirages à {niv} élément{'s' if niv > 1 else ''} communs"
        ajoute(nom, nom, int((k == niv).sum()), texte_plage(c.nb_niveau[niv]), "trois")
    ajoute("Triplets déjà sortis", "Triplets d'éléments déjà sortis ensemble (sur 20)", int(tri[0]),
           pl(c.max_triplets), "trois", trih)
    ajoute("Cumul des paires", "Cumul des 15 paires d'éléments (fois sorties ensemble)", int(pai[0]),
           pl(c.max_paires), "trois", paih)
    # forme
    s = {kk: int(v[0]) for kk, v in structures(g).items()}
    for cle in FORMES:
        ajoute(NOMS_STRUCTURES[cle], NOMS_STRUCTURES[cle], s[cle], pl(c.formes.get(cle)), "forme", sh.get(cle))
    # Chance, imposés, exclus
    ajoute("Numéro Chance autorisé", "Numéro Chance dans la liste autorisée", int(chance),
           ("parmi " + ", ".join(map(str, sorted(c.chances_autorisees)))) if c.chances_autorisees else "", "chance")
    ajoute("Numéro Chance exclu", "Numéro Chance exclu", int(chance),
           ("aucun de " + ", ".join(map(str, sorted(c.chances_exclues)))) if c.chances_exclues else "", "chance")
    nums = [int(x) for x in g[0]]
    manque = sorted(set(int(x) for x in c.imposes) - set(nums))
    lignes.append(LigneControle("Numéros imposés", ", ".join(map(str, sorted(set(nums) & set(c.imposes)))) or "aucun",
                                ("tous : " + ", ".join(map(str, sorted(c.imposes)))) if c.imposes else "indifférent",
                                (not manque) if c.imposes else None, "chance"))
    dedans = sorted(set(int(x) for x in c.exclus) & set(nums))
    lignes.append(LigneControle("Numéros exclus", ", ".join(map(str, dedans)) or "aucun",
                                ("aucun de : " + ", ".join(map(str, sorted(c.exclus)))) if c.exclus else "indifférent",
                                (not dedans) if c.exclus else None, "chance"))
    # corrélation
    if c.correl is not None and c.correl_sources is not None:
        nb, nc, tot = (int(x[0]) for x in compter(g, ch, c.correl_sources, c.correl))
        if len(hz):
            nbh, nch, toth = compter(hz[:, :5], hz[:, 5] - 49, c.correl_sources, c.correl)
        else:
            nbh = nch = toth = None
        ajoute("Corrélation : numéros corrélés", "Numéros corrélés aux tirages précédents (sur 5)", nb,
               pl(c.correl_nums), "correl", nbh)
        ajoute("Corrélation : Chance corrélé", "Chance corrélé (0 ou 1)", nc, pl(c.correl_chance), "correl", nch)
        ajoute("Corrélation : éléments corrélés", "Éléments corrélés (sur 6)", tot, pl(c.correl_total), "correl", toth)
    return lignes


# --- nombre exact de combinaisons restantes (bouton « Compter ») -----------------------------------

_TOUTES: dict = {}
_CACHE_MOTIFS: dict = {}


def zones_motifs(h: HistoriqueLoto, T: date) -> Dict[str, Optional[K.ZoneEcarts]]:
    """Écarts entre vrais tirages principaux à 2 paires et à triplet, sur les tirages d'avant la date."""
    hp = O.principal(h)
    fin = hp.avant(T) if len(hp) else 0
    cle = (len(hp), fin, hp.dates[0] if len(hp) else None, hp.dates[fin - 1] if fin else None)
    if cle not in _CACHE_MOTIFS:
        if len(_CACHE_MOTIFS) > 8:
            hz0 = _CACHE_MOTIFS.get("hz")
            _CACHE_MOTIFS.clear()
            if hz0 is not None:
                _CACHE_MOTIFS["hz"] = hz0
        if "hz" not in _CACHE_MOTIFS:
            from itertools import combinations
            if 49 not in _TOUTES:
                _TOUTES[49] = np.fromiter((x for c in combinations(range(1, 50), 5) for x in c),
                                          dtype=np.int16).reshape(-1, 5)
            _CACHE_MOTIFS["hz"] = K.hasard_moyen(_TOUTES[49])
        hz = _CACHE_MOTIFS["hz"]
        a = K.a_motif(hp.nums[:fin])
        _CACHE_MOTIFS[cle] = {m: K.zone_ecarts(v, hp.dates, fin, hz.get(m)) for m, v in a.items()}
    return _CACHE_MOTIFS[cle]


def toutes_les_grilles(regles: ReglesLoto) -> np.ndarray:
    """Toutes les combinaisons de 5 numéros (1 906 884 pour 5/49), gardées en mémoire."""
    n = regles.numeros_total
    if n not in _TOUTES:
        from itertools import combinations
        _TOUTES[n] = np.fromiter((x for c in combinations(range(1, n + 1), 5) for x in c),
                                 dtype=np.int16).reshape(-1, 5)
    return _TOUTES[n]


@dataclass
class Restantes:
    total: int                      # toutes les combinaisons (5 numéros + Numéro Chance)
    restantes: int                  # celles qui respectent tous les critères activés
    eliminees: Dict[str, int]       # par critère : combinaisons écartées par ce critère (parmi celles qui restaient)

    @property
    def part(self) -> float:
        return self.restantes / self.total if self.total else 0.0


CHANCE_SEULE = ("Numéro Chance autorisé", "Numéro Chance exclu", "Corrélation : Chance corrélé")
NUMEROS_ET_CHANCE = ("Corrélation : éléments corrélés",)


def _onehot_nums(nums: np.ndarray) -> np.ndarray:
    nums = np.asarray(nums, dtype=np.int64).reshape(-1, 5)
    o = np.zeros((len(nums), 50), dtype=np.float32)
    if len(nums):
        o[np.arange(len(nums))[:, None], nums] = 1
    return o


def comptes_niveaux(nc: np.ndarray, chances_tirages: np.ndarray, chs: np.ndarray) -> np.ndarray:
    """Pour chaque grille de numéros (nc : numéros communs avec chaque tirage) et chaque Numéro Chance de `chs` :
    nombre de tirages ayant exactement L éléments communs (numéros + Chance), L = 0 à 6. (grilles, chances, 7)."""
    oc = (np.asarray(chances_tirages)[:, None] == np.asarray(chs)[None, :]).astype(np.float32)   # (tirages, C)
    out = np.zeros((len(nc), len(chs), 7), dtype=np.int32)
    A_prec = np.zeros((len(nc), len(chs)), dtype=np.float32)
    for L in range(7):
        if L <= 5:
            m = (nc == L).astype(np.float32)
            nk = m.sum(1)[:, None]
            A = m @ oc                       # tirages à L numéros communs dont la Chance est celle de la grille
        else:
            nk, A = 0.0, 0.0
        out[:, :, L] = np.rint(nk - A + A_prec)
        A_prec = A if L <= 5 else A_prec
    return out


from itertools import combinations as _comb
PAIRES_NUM = list(_comb(range(5), 2))
TRIPLETS_NUM = list(_comb(range(5), 3))


def compter_restantes(h: HistoriqueLoto, c: CriteresLoto, regles: ReglesLoto, T: date,
                      tables: Optional[TablesRarete] = None, morceau: int = 10000, progression=None) -> Restantes:
    """Compte exactement les combinaisons (5 numéros + Numéro Chance) qui respectent tous les critères activés, sur
    TOUTES les combinaisons possibles (aucun tirage au sort). Les critères qui ne regardent que les numéros sont
    calculés une fois par combinaison de 5 numéros, ceux qui ne regardent que le Numéro Chance une fois par Chance ;
    les éléments communs avec les tirages passés sont comptés pour les 10 Numéros Chance d'un coup. Les fenêtres de
    la méthode d'origine, l'ancienneté des 3 éléments, les triplets et les paires sont calculés grille par grille sur
    ce qui reste (plus long)."""
    from dataclasses import replace as _replace
    from .moteur import zones_niveaux
    tout = toutes_les_grilles(regles)
    chs_all = np.arange(1, regles.chance_total + 1, dtype=np.int16)
    total = len(tout) * len(chs_all)
    elim: Dict[str, int] = {}
    # 1. le Numéro Chance seul
    ok_c = np.ones(len(chs_all), dtype=bool)
    m_c = masques_simples(c, np.tile(tout[0], (len(chs_all), 1)), chs_all)
    for nom, m in m_c.items():
        if nom in CHANCE_SEULE:
            elim[nom] = elim.get(nom, 0) + int((ok_c & ~m).sum()) * len(tout)
            ok_c &= m
    chs = chs_all[ok_c]
    C = len(chs)
    # 2. numéros imposés ou exclus
    ok_n = np.ones(len(tout), dtype=bool)
    if c.imposes:
        ok_n &= np.isin(tout, list(c.imposes)).sum(1) == len(set(c.imposes))
    if c.exclus:
        ok_n &= ~np.isin(tout, list(c.exclus)).any(1)
    if c.imposes or c.exclus:
        elim["Numéros imposés ou exclus"] = int((~ok_n).sum()) * C
    g_all = tout[ok_n]
    rm = c.methode if c.methode is not None and c.methode.actives else None
    rm_vect = rm if rm is not None and not rm.fenetres_actives else None
    opt = c.optimum if c.optimum is not None and c.optimum.actives else None
    mot = {m: r for m, r in (c.motifs or {}).items() if r is not None and r.active}
    zm = zones_motifs(h, T) if mot and len(h) else {}
    mot_num = {m: r for m, r in mot.items() if not r.accepte(zm.get(m))}
    hm = hist_methode(h, c.methode)
    fin = hm.avant(T)
    vect = fin > 0 and (rm_vect is not None or bool(c.nb_niveau) or bool(c.trois_bande) or bool(c.trois_anciennete))
    zn = zones_niveaux(hm) if rm_vect is not None and rm_vect.moyenne_active else None
    on = _onehot_nums(hm.nums[:fin]) if vect else None
    # critères calculés grille par grille (sur ce qui reste)
    m_lent = rm if rm is not None and rm.fenetres_actives else (
        _replace(c.methode, rejet_k=(), mode="indifferent") if c.methode is not None else None)
    c_lent = _replace(c, methode=m_lent, nb_niveau={}, trois_bande=None, trois_anciennete=None, max_triplets=None,
                      max_paires=None, optimum=None, motifs={}, formes={}, chances_autorisees=[], chances_exclues=[], imposes=[],
                      exclus=[], correl=None, correl_sources=None)
    lent = m_lent is not None and m_lent.actives
    if (lent or c.max_triplets or c.max_paires) and tables is None:
        tables = TablesRarete.depuis(h, h.avant(T))
    if c.trois_anciennete:
        jours_T = T.toordinal()
        a_, b_ = c.trois_anciennete
        age_min = jours_T - moins(T, 0, int(a_)).toordinal() if a_ is not None else None
        age_max = jours_T - moins(T, 0, int(b_)).toordinal() if b_ is not None else None
        chd = np.asarray(hm.chances[:fin], dtype=np.int64)
        col_ch = np.where((chd >= 1) & (chd <= 10), chd, 0)           # 0 : 2nd tirage, sans Chance
        jours_h = np.asarray(hm.jours[:fin], dtype=np.int64)
    reste = 0

    def compte(nom, ok, m, poids=1):
        elim[nom] = elim.get(nom, 0) + int((ok & ~m).sum()) * poids
        return ok & m

    for d0 in range(0, len(g_all), morceau):
        if not C:
            break
        g = g_all[d0:d0 + morceau]
        m_s = masques_simples(c, g, np.full(len(g), chs[0], dtype=np.int16))
        ok = np.ones(len(g), dtype=bool)
        for nom, m in m_s.items():
            if nom not in CHANCE_SEULE and nom not in NUMEROS_ET_CHANCE:
                ok = compte(nom, ok, m, C)
        idx = np.nonzero(ok)[0]
        for tailles in ((4, 3, 2), ("mois",)):          # délais d'abord, limites par mois sur ce qui reste
            if len(idx) and opt is not None and len(h):
                ok2 = np.ones(len(idx), dtype=bool)
                for nom, m in O.masques(h, opt, g[idx], T, tailles=tailles).items():
                    ok2 = compte(nom, ok2, m, C)
                idx = idx[ok2]
        if len(idx) and mot_num:                             # 2 paires, triplet : seulement les numéros
            ok2 = np.ones(len(idx), dtype=bool)
            for nom, m in K.masques(mot_num, zm, K.a_motif(g[idx])).items():
                ok2 = compte(nom, ok2, m, C)
            idx = idx[ok2]
        gi = g[idx]
        if len(gi):
            # 3. critères qui dépendent des numéros ET du Numéro Chance : (grilles, chances)
            okgc = np.ones((len(gi), C), dtype=bool)
            conds = []
            if "Corrélation : éléments corrélés" in m_s:
                nb_, _, _ = compter(gi, np.full(len(gi), chs[0], dtype=np.int16), c.correl_sources, c.correl)
                _, nc_c, _ = compter(np.tile(gi[:1], (C, 1)), chs, c.correl_sources, c.correl)
                conds.append(("Corrélation : éléments corrélés",
                              dans_plage(np.asarray(nb_)[:, None] + np.asarray(nc_c)[None, :], c.correl_total)))
            if vect:
                nc = (_onehot_nums(gi) @ on.T).astype(np.int8)
                cn = comptes_niveaux(nc, np.asarray(hm.chances[:fin]), chs)
                if rm_vect is not None:
                    mm = np.ones((len(gi), C), dtype=bool)
                    for L in rm_vect.rejet_k:
                        mm &= cn[:, :, int(L)] == 0
                    if zn is not None:
                        for niv in rm_vect.niveaux:
                            mm &= (cn[:, :, niv] >= zn.bas[niv, fin]) & (cn[:, :, niv] <= zn.haut[niv, fin])
                    conds.append((NOM_METHODE, mm))
                if c.trois_bande:
                    conds.append(("3 éléments : nombre de tirages", dans_plage(cn[:, :, 3], c.trois_bande)))
                if c.trois_anciennete:
                    # plus récent tirage à exactement 3 éléments : 3 numéros et une autre Chance, ou 2 numéros et la
                    # même Chance (le plus grand indice de tirage, par grille et par Chance du tirage)
                    der = {}
                    for kk in (3, 2):
                        gg, tt = np.nonzero(nc == kk)
                        d = np.full((len(gi), 11), -1, dtype=np.int64)
                        np.maximum.at(d, (gg, col_ch[tt]), tt)
                        der[kk] = d
                    dern = np.full((len(gi), C), -1, dtype=np.int64)
                    for j, cj in enumerate(chs):
                        autres_cols = [x for x in range(11) if x != int(cj)]
                        dern[:, j] = np.maximum(der[3][:, autres_cols].max(1), der[2][:, int(cj)])
                    age3 = np.where(dern >= 0, jours_T - jours_h[np.maximum(dern, 0)], -1)
                    mm = np.ones((len(gi), C), dtype=bool)
                    if age_min is not None:
                        mm &= (age3 < 0) | (age3 >= age_min)
                    if age_max is not None:
                        mm &= (age3 >= 0) & (age3 <= age_max)
                    conds.append(("3 éléments : ancienneté du plus récent", mm))
                for niv, v in c.nb_niveau.items():
                    conds.append((f"Tirages à {niv} élément{'s' if niv > 1 else ''} communs",
                                  dans_plage(cn[:, :, niv], v)))
            if c.max_triplets or c.max_paires:
                ge = np.sort(np.asarray(gi, dtype=np.int64), axis=1)
                ce = (np.asarray(chs, dtype=np.int64) + 49)[None, :]
                if c.max_triplets:
                    tri = np.zeros(len(gi), dtype=np.int32)
                    for i_, j_, k_ in TRIPLETS_NUM:
                        tri += tables.triplets[ge[:, i_], ge[:, j_], ge[:, k_]] > 0
                    tri = tri[:, None] + sum((tables.triplets[ge[:, i_][:, None], ge[:, j_][:, None], ce] > 0)
                                             .astype(np.int32) for i_, j_ in PAIRES_NUM)
                    conds.append(("Triplets déjà sortis", dans_plage(tri, c.max_triplets)))
                if c.max_paires:
                    pai = np.zeros(len(gi), dtype=np.int64)
                    for i_, j_ in PAIRES_NUM:
                        pai += tables.paires[ge[:, i_], ge[:, j_]]
                    pai = pai[:, None] + sum(tables.paires[ge[:, i_][:, None], ce] for i_ in range(5))
                    conds.append(("Cumul des paires", dans_plage(pai, c.max_paires)))
            for nom, mm in conds:
                elim[nom] = elim.get(nom, 0) + int((okgc & ~mm).sum())
                okgc &= mm
            if lent:
                ii, jj = np.nonzero(okgc)
                if len(ii):
                    passe, *_ = masques_passe(h, c_lent, elements_grilles(gi[ii], chs[jj]), T, tables)
                    ok3 = np.ones(len(ii), dtype=bool)
                    for nom, m in passe.items():
                        ok3 = compte(nom, ok3, m)
                    okgc[ii[~ok3], jj[~ok3]] = False
            reste += int(okgc.sum())
        if progression is not None:
            progression(min(1.0, (d0 + morceau) / max(len(g_all), 1)))
    return Restantes(total, reste, {k: v for k, v in elim.items() if v})

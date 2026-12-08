"""Générateur de combinaisons selon des critères (section 4.5).

Le générateur tire des grilles au hasard puis ne garde que celles qui respectent tous
les critères choisis, y compris les critères sur leur historique (calculé sur tous les
tirages connus). Ces critères décrivent le passé d'une grille : ils ne changent pas ses
chances au prochain tirage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from . import optimum as OK
from .analyses import structure
from .moteur import Historique, bons_numeros, comptes_par_bons, masque, numeros_de

TAILLE = 10


@dataclass
class Criteres:
    taille: int = TAILLE
    # structure
    pairs: int | None = None                 # nombre exact de numéros pairs (0 = que des impairs, taille = que des pairs)
    consecutifs: str = "indifferent"         # "aucun", "au_moins_un", "indifferent"
    bas: int | None = None                   # nombre exact de numéros entre 1 et 28
    dizaines_min: int | None = None          # nombre de dizaines couvertes (1-9, 10-19, ..., 50-56)
    dizaines_max: int | None = None
    somme_min: int | None = None
    somme_max: int | None = None
    exclus: list[int] = field(default_factory=list)
    imposes: list[int] = field(default_factory=list)
    # historique : {k: (minimum, maximum)} sur le nombre de tirages à k bons numéros
    nb_tirages_a: dict[int, tuple[int | None, int | None]] = field(default_factory=dict)
    max_bons_au_plus: int | None = None      # ex. 7 : jamais 8, 9 ou 10 bons numéros
    max_bons_au_moins: int | None = None     # ex. 5 : a eu au moins une fois 5 bons numéros ou plus
    # intervalles (bornes incluses ; None = pas de limite)
    pairs_min: int | None = None
    pairs_max: int | None = None
    bas_min: int | None = None
    bas_max: int | None = None
    consec_min: int | None = None            # nombre de paires de numéros qui se suivent
    consec_max: int | None = None
    deja_sortie: bool | None = None          # True : grille déjà sortie en entier ; False : jamais sortie
    optimum: OK.ReglesOptimumKeno | None = None   # Méthode optimum (formes rares, délais des groupes, mois)
    reference: date | None = None            # tirage visé (par défaut : le lendemain du dernier tirage connu)

    def ok_structure(self, nums: list[int]) -> bool:
        s = structure(nums)
        if self.pairs is not None and s["pairs"] != self.pairs:
            return False
        if self.consecutifs == "aucun" and s["consecutifs"] > 0:
            return False
        if self.consecutifs == "au_moins_un" and s["consecutifs"] == 0:
            return False
        if self.bas is not None and s["bas"] != self.bas:
            return False
        for cle, mini, maxi in (("pairs", self.pairs_min, self.pairs_max), ("bas", self.bas_min, self.bas_max),
                                ("consecutifs", self.consec_min, self.consec_max)):
            if mini is not None and s[cle] < mini or maxi is not None and s[cle] > maxi:
                return False
        if self.dizaines_min is not None and s["dizaines"] < self.dizaines_min:
            return False
        if self.dizaines_max is not None and s["dizaines"] > self.dizaines_max:
            return False
        if self.somme_min is not None and s["somme"] < self.somme_min:
            return False
        if self.somme_max is not None and s["somme"] > self.somme_max:
            return False
        return True


@dataclass
class ResultatGeneration:
    grilles: list[list[int]]
    essais: int
    message: str = ""


def _candidats(rng: np.random.Generator, c: Criteres, nombre: int,
               hist: Historique | None = None) -> list[list[int]]:
    if c.deja_sortie and hist is not None and len(hist):
        # Grilles déjà sorties : on les cherche directement parmi les numéros des tirages passés.
        resultat = []
        for i in rng.integers(0, len(hist), nombre):
            nums = [n for n in hist.numeros(int(i)) if n not in c.exclus]
            if not set(c.imposes) <= set(nums):
                continue
            autres = [n for n in nums if n not in c.imposes]
            reste = c.taille - len(c.imposes)
            if len(autres) >= reste:
                choix = rng.choice(autres, reste, replace=False)
                resultat.append(sorted(list(map(int, choix)) + list(c.imposes)))
        return resultat
    possibles = np.array([n for n in range(1, 57) if n not in c.exclus and n not in c.imposes])
    reste = c.taille - len(c.imposes)
    tirages = np.argsort(rng.random((nombre, len(possibles))), axis=1)[:, :reste]
    return [sorted(list(map(int, possibles[t])) + list(c.imposes)) for t in tirages]


def generer(hist: Historique, criteres: Criteres, nombre: int = 2, graine: int | None = None,
            essais_max: int = 400_000, lot: int = 20_000) -> ResultatGeneration:
    c = criteres
    if len(set(c.imposes)) > c.taille or set(c.imposes) & set(c.exclus):
        return ResultatGeneration([], 0, "Numéros imposés incompatibles avec la taille ou les exclusions")
    if c.pairs is not None and not 0 <= c.pairs <= c.taille:
        return ResultatGeneration([], 0, "Nombre de pairs impossible")
    rng = np.random.default_rng(graine)
    trouvees: list[list[int]] = []
    vues: set[int] = set()
    essais = 0
    while len(trouvees) < nombre and essais < essais_max:
        lot_nums = [g for g in _candidats(rng, c, lot, hist) if c.ok_structure(g)]
        essais += lot
        if not lot_nums:
            continue
        masques = np.array([masque(g) for g in lot_nums], dtype=np.uint64)
        if len(hist):
            bons = bons_numeros(masques, hist.masques)
            comptes = comptes_par_bons(bons, c.taille)
            maxi = bons.max(axis=1)
        else:
            comptes = np.zeros((len(lot_nums), c.taille + 1), dtype=np.int64)
            maxi = np.zeros(len(lot_nums), dtype=np.uint8)
        garde = np.ones(len(lot_nums), dtype=bool)
        for k, (mini, maxk) in c.nb_tirages_a.items():
            if mini is not None:
                garde &= comptes[:, k] >= mini
            if maxk is not None:
                garde &= comptes[:, k] <= maxk
        if c.max_bons_au_plus is not None:
            garde &= maxi <= c.max_bons_au_plus
        if c.max_bons_au_moins is not None:
            garde &= maxi >= c.max_bons_au_moins
        if c.deja_sortie is True:
            garde &= maxi == c.taille
        elif c.deja_sortie is False:
            garde &= maxi < c.taille
        if c.optimum is not None and c.optimum.actives and garde.any():
            idx = np.flatnonzero(garde)
            g_opt = np.array([lot_nums[i] for i in idx], dtype=np.int64)
            for m_ in OK.masques(hist, c.optimum, g_opt, reference(hist, c)).values():
                garde[idx[~m_]] = False
        for i in np.flatnonzero(garde):
            m = int(masques[i])
            if m not in vues:
                vues.add(m)
                trouvees.append(numeros_de(m))
                if len(trouvees) == nombre:
                    break
    message = "" if len(trouvees) == nombre else (
        f"Seulement {len(trouvees)} grille(s) trouvée(s) sur {nombre} après {essais:,} essais : "
        "les critères sont peut-être trop stricts ou contradictoires.".replace(",", " "))
    return ResultatGeneration(trouvees, essais, message)


def reference(hist: Historique, c: Criteres) -> date:
    if c.reference is not None:
        return c.reference
    return hist.dates[-1] + timedelta(days=1) if len(hist) else date.today()


def structure_vect(g: np.ndarray, c: Criteres) -> np.ndarray:
    """Même test que Criteres.ok_structure, pour beaucoup de grilles à la fois."""
    g = np.sort(np.asarray(g, dtype=np.int64), axis=1)
    pairs = (g % 2 == 0).sum(1)
    cons = (np.diff(g, axis=1) == 1).sum(1)
    bas = (g <= 28).sum(1)
    diz = 1 + (np.diff(g // 10, axis=1) != 0).sum(1)
    somme = g.sum(1)
    ok = np.ones(len(g), dtype=bool)
    if c.pairs is not None:
        ok &= pairs == c.pairs
    if c.consecutifs == "aucun":
        ok &= cons == 0
    elif c.consecutifs == "au_moins_un":
        ok &= cons > 0
    if c.bas is not None:
        ok &= bas == c.bas
    for v, mini, maxi in ((pairs, c.pairs_min, c.pairs_max), (bas, c.bas_min, c.bas_max),
                          (cons, c.consec_min, c.consec_max), (diz, c.dizaines_min, c.dizaines_max),
                          (somme, c.somme_min, c.somme_max)):
        if mini is not None:
            ok &= v >= mini
        if maxi is not None:
            ok &= v <= maxi
    return ok


@dataclass
class Estimation:
    total: int
    echantillon: int
    gardees: int

    @property
    def part(self) -> float:
        return self.gardees / self.echantillon if self.echantillon else 0.0

    @property
    def restantes(self) -> int:
        return int(round(self.part * self.total))

    @property
    def marge(self) -> int:
        """Demi-largeur de l'intervalle à 95 %."""
        p = self.part
        return int(round(1.96 * (p * (1 - p) / max(self.echantillon, 1)) ** 0.5 * self.total))


def estimer_restantes(hist: Historique, c: Criteres, echantillon: int = 200_000, graine: int = 0,
                      lot: int = 50_000) -> Estimation:
    """Estime le nombre de grilles de c.taille numéros qui respectent tous les filtres : on en tire `echantillon`
    au hasard parmi toutes les grilles possibles (numéros imposés compris, exclus écartés) et on compte."""
    from math import comb
    rng = np.random.default_rng(graine)
    possibles = np.array([n for n in range(1, 57) if n not in c.exclus and n not in c.imposes])
    reste = c.taille - len(set(c.imposes))
    if reste < 0 or reste > len(possibles):
        return Estimation(0, 0, 0)
    total = comb(len(possibles), reste)
    gardees = 0
    T = reference(hist, c)
    for d0 in range(0, echantillon, lot):
        n = min(lot, echantillon - d0)
        g = possibles[np.argsort(rng.random((n, len(possibles))), axis=1)[:, :reste]]
        if c.imposes:
            g = np.concatenate([g, np.tile(np.array(sorted(set(c.imposes))), (n, 1))], axis=1)
        g = np.sort(g, axis=1)
        ok = structure_vect(g, c)
        if len(hist) and ok.any():
            idx = np.flatnonzero(ok)
            m = (np.uint64(1) << g[idx].astype(np.uint64)).sum(axis=1, dtype=np.uint64)
            ok[idx] = _garde_historique(c, bons_numeros(m, hist.masques))
        if c.optimum is not None and c.optimum.actives and ok.any():
            idx = np.flatnonzero(ok)
            for m_ in OK.masques(hist, c.optimum, g[idx], T).values():
                ok[idx[~m_]] = False
        gardees += int(ok.sum())
    return Estimation(total, echantillon, gardees)


# --- avis de l'étude sur les filtres -------------------------------------------------

def a_des_filtres_evaluables(c: Criteres) -> bool:
    return any([c.pairs is not None, c.consecutifs != "indifferent", c.bas is not None,
                c.dizaines_min is not None, c.dizaines_max is not None, c.somme_min is not None,
                c.somme_max is not None, bool(c.nb_tirages_a), c.max_bons_au_plus is not None,
                c.max_bons_au_moins is not None, c.pairs_min is not None, c.pairs_max is not None,
                c.bas_min is not None, c.bas_max is not None, c.consec_min is not None, c.consec_max is not None,
                c.deja_sortie is not None])


def _garde_historique(c: Criteres, bons: np.ndarray) -> np.ndarray:
    comptes = comptes_par_bons(bons, c.taille)
    maxi = bons.max(axis=1) if bons.shape[1] else np.zeros(len(bons), dtype=np.uint8)
    garde = np.ones(len(bons), dtype=bool)
    for k, (mini, maxk) in c.nb_tirages_a.items():
        if mini is not None:
            garde &= comptes[:, k] >= mini
        if maxk is not None:
            garde &= comptes[:, k] <= maxk
    if c.max_bons_au_plus is not None:
        garde &= maxi <= c.max_bons_au_plus
    if c.max_bons_au_moins is not None:
        garde &= maxi >= c.max_bons_au_moins
    if c.deja_sortie is True:
        garde &= maxi == c.taille
    elif c.deja_sortie is False:
        garde &= maxi < c.taille
    return garde


def evaluer_filtres(hist: Historique, c: Criteres, par_tirage: int = 100, graine: int = 0) -> dict | None:
    """Les filtres choisis auraient-ils aidé dans le passé ?

    Pour chaque tirage, on prend des grilles de 10 numéros qui auraient gagné le jackpot ce jour-là
    (10 numéros parmi les 16 sortis) et autant de grilles au hasard. On regarde quelle part de chacune
    respectait tous les filtres, l'historique étant calculé uniquement avec les tirages précédents.
    Si les deux parts sont proches, les filtres ne donnaient aucun avantage.
    Les numéros imposés ou exclus ne sont pas évalués.
    """
    if len(hist) < 2 or not a_des_filtres_evaluables(c):
        return None
    import math
    rng = np.random.default_rng(graine)
    ok_g = ok_h = total = 0
    for j in range(1, len(hist)):
        tirage = np.array(hist.numeros(j))
        gagnantes = [sorted(map(int, rng.choice(tirage, c.taille, replace=False))) for _ in range(par_tirage)]
        hasard = [sorted(map(int, rng.choice(np.arange(1, 57), c.taille, replace=False))) for _ in range(par_tirage)]
        for grilles, est_g in ((gagnantes, True), (hasard, False)):
            struct = np.array([c.ok_structure(g) for g in grilles])
            masques = np.array([masque(g) for g in grilles], dtype=np.uint64)
            garde = struct & _garde_historique(c, bons_numeros(masques, hist.masques[:j]))
            if est_g:
                ok_g += int(garde.sum())
            else:
                ok_h += int(garde.sum())
        total += par_tirage
    p, q = ok_g / total, ok_h / total
    commun = (ok_g + ok_h) / (2 * total)
    et = math.sqrt(commun * (1 - commun) * 2 / total) if 0 < commun < 1 else 0.0
    pval = 1.0 if et == 0 else math.erfc(abs(p - q) / et / math.sqrt(2))
    return {"part_gagnantes": p, "part_hasard": q, "ecart": p - q, "p_valeur": pval,
            "nb_tirages": len(hist) - 1, "nb_grilles": total,
            "conclusion": ("aucun avantage mesuré : l'écart s'explique par le hasard" if pval >= 0.05
                           else ("les grilles gagnantes respectaient plus souvent ces filtres" if p > q else
                                 "les grilles gagnantes respectaient moins souvent ces filtres")
                           + " ; un tel écart arrive par chance environ une fois sur 20 essais de filtres, "
                             "à confirmer sur les prochains tirages")}


# --- contrôle d'une grille saisie (rubrique « Analyser une grille ») ---------------------------

@dataclass
class LigneControle:
    theme: str            # "forme" ou "passe"
    critere: str
    valeur: str           # la valeur pour la grille analysée
    repere: str           # ce que donnent des grilles prises au hasard
    reglage: str          # le réglage choisi (ou « Indifférent »)
    ok: bool | None       # None : critère sur Indifférent


def _fourchette(v: np.ndarray) -> str:
    a, b = np.percentile(v, [5, 95])
    moy = f"{v.mean():.1f}".replace(".", ",")
    return f"en moyenne {moy} · 9 grilles sur 10 entre {a:.0f} et {b:.0f}"


def _plage_txt(mini, maxi) -> str:
    if mini is not None and maxi is not None:
        return f"exactement {mini}" if mini == maxi else f"entre {mini} et {maxi}"
    if mini is not None:
        return f"au moins {mini}"
    if maxi is not None:
        return f"au plus {maxi}"
    return "Indifférent"


def controler_grille(hist: Historique, c: Criteres, grille, nb_hasard: int = 20_000,
                     graine: int = 0) -> list[LigneControle]:
    """Décrit une grille critère par critère (forme et passé), indique si elle respecte chaque réglage
    du générateur et donne le repère de grilles de même taille prises au hasard."""
    g = sorted(int(x) for x in grille)
    n = len(g)
    s = structure(g)
    rng = np.random.default_rng(graine)
    aleas = np.argsort(rng.random((nb_hasard, 56)), axis=1)[:, :n] + 1
    st_h = {"pairs": (aleas % 2 == 0).sum(axis=1), "bas": (aleas <= 28).sum(axis=1),
            "somme": aleas.sum(axis=1)}
    tri = np.sort(aleas, axis=1)
    st_h["consecutifs"] = (np.diff(tri, axis=1) == 1).sum(axis=1)
    diz = tri // 10
    st_h["dizaines"] = 1 + (np.diff(diz, axis=1) != 0).sum(axis=1)

    lignes: list[LigneControle] = []

    def ajoute(theme, critere, valeur, repere, reglage, ok):
        lignes.append(LigneControle(theme, critere, valeur, repere, reglage, ok))

    # forme
    def regle(exact, mini, maxi, valeur, txt_exact):
        """(réglage en texte, respecté ?) pour un critère réglé en valeur exacte ou en intervalle."""
        textes, oks = [], []
        if exact is not None:
            textes.append(txt_exact(exact))
            oks.append(valeur == exact)
        if mini is not None or maxi is not None:
            textes.append(_plage_txt(mini, maxi))
            oks.append((mini is None or valeur >= mini) and (maxi is None or valeur <= maxi))
        return (" et ".join(textes) or "Indifférent"), (all(oks) if oks else None)

    reg, ok = regle(c.pairs, c.pairs_min, c.pairs_max, s["pairs"],
                    lambda p: "uniquement pairs" if p == n else "uniquement impairs" if p == 0 else f"{p} pairs")
    if c.pairs_min is not None and c.pairs_min == n and c.pairs_max in (None, n):
        reg = "uniquement pairs"
    elif c.pairs_max == 0 and c.pairs_min in (None, 0):
        reg = "uniquement impairs"
    ajoute("forme", "Numéros pairs", f"{s['pairs']} pairs / {s['impairs']} impairs", _fourchette(st_h["pairs"]),
           reg, ok)
    reg_c = {"indifferent": None, "aucun": "aucune paire", "au_moins_un": "au moins une paire"}[c.consecutifs]
    ok_c = None if c.consecutifs == "indifferent" else (
        s["consecutifs"] == 0 if c.consecutifs == "aucun" else s["consecutifs"] > 0)
    reg, ok = regle(None, c.consec_min, c.consec_max, s["consecutifs"], str)
    if reg_c:
        reg = reg_c if ok is None else f"{reg_c} et {reg}"
        ok = ok_c if ok is None else (ok and ok_c)
    ajoute("forme", "Numéros qui se suivent (paires)", str(s["consecutifs"]), _fourchette(st_h["consecutifs"]), reg, ok)
    reg, ok = regle(c.bas, c.bas_min, c.bas_max, s["bas"], lambda b: f"{b} bas")
    ajoute("forme", "Numéros bas (1 à 28)", f"{s['bas']} bas / {s['hauts']} hauts", _fourchette(st_h["bas"]), reg, ok)
    actif = c.dizaines_min is not None or c.dizaines_max is not None
    ok = None if not actif else ((c.dizaines_min is None or s["dizaines"] >= c.dizaines_min)
                                 and (c.dizaines_max is None or s["dizaines"] <= c.dizaines_max))
    ajoute("forme", "Dizaines couvertes", str(s["dizaines"]), _fourchette(st_h["dizaines"]),
           _plage_txt(c.dizaines_min, c.dizaines_max), ok)
    actif = c.somme_min is not None or c.somme_max is not None
    ok = None if not actif else ((c.somme_min is None or s["somme"] >= c.somme_min)
                                 and (c.somme_max is None or s["somme"] <= c.somme_max))
    ajoute("forme", "Somme des numéros", str(s["somme"]), _fourchette(st_h["somme"]),
           _plage_txt(c.somme_min, c.somme_max), ok)

    # passé
    if len(hist):
        bons = bons_numeros(np.array([masque(g)], dtype=np.uint64), hist.masques)
        comptes = comptes_par_bons(bons, n)[0]
        maxi = int(bons.max())
        masques_h = (np.uint64(1) << aleas.astype(np.uint64)).sum(axis=1, dtype=np.uint64)
        bons_h = bons_numeros(masques_h, hist.masques)
        comptes_h = comptes_par_bons(bons_h, n)
        maxi_h = bons_h.max(axis=1)
    else:
        comptes, maxi = np.zeros(n + 1, dtype=np.int64), 0
        comptes_h, maxi_h = np.zeros((nb_hasard, n + 1), dtype=np.int64), np.zeros(nb_hasard)
    part = float(np.mean(maxi_h <= maxi))
    ajoute("passe", "Meilleur score (bons numéros sur un tirage)", f"{maxi} bons",
           f"{100 * part:.0f} % des grilles au hasard n'ont jamais dépassé {maxi}".replace(".", ","),
           _plage_txt(c.max_bons_au_moins, c.max_bons_au_plus),
           None if c.max_bons_au_plus is None and c.max_bons_au_moins is None else
           ((c.max_bons_au_plus is None or maxi <= c.max_bons_au_plus)
            and (c.max_bons_au_moins is None or maxi >= c.max_bons_au_moins)))
    deja = maxi == n
    ajoute("passe", f"Déjà sortie en entier ({n} bons numéros)", "oui" if deja else "non",
           f"{100 * float(np.mean(maxi_h == n)):.2f} % des grilles au hasard".replace(".", ","),
           {None: "Indifférent", True: "oui", False: "non"}[c.deja_sortie],
           None if c.deja_sortie is None else deja == c.deja_sortie)
    for k in range(n, -1, -1):
        mini, maxk = c.nb_tirages_a.get(k, (None, None))
        actif = mini is not None or maxk is not None
        v = int(comptes[k])
        ok = None if not actif else ((mini is None or v >= mini) and (maxk is None or v <= maxk))
        ajoute("passe", f"Tirages à {k} bon{'s' if k > 1 else ''} numéro{'s' if k > 1 else ''}", str(v),
               _fourchette(comptes_h[:, k]), _plage_txt(mini, maxk), ok)
    for k in c.nb_tirages_a:
        if k > n:  # réglage prévu pour une grille plus grande
            mini, maxk = c.nb_tirages_a[k]
            ajoute("passe", f"Tirages à {k} bons numéros", "impossible avec une grille de "
                   f"{n} numéros", "", _plage_txt(mini, maxk), (mini or 0) == 0)
    # Méthode optimum
    if len(hist):
        T = reference(hist, c)
        r = c.optimum
        g_ = np.array([g], dtype=np.int64)
        mo = OK.mesures(hist, g_, T)
        moh = OK.mesures(hist, np.sort(aleas[:3000], axis=1), T)
        s_ = OK.seuils_formes(n)
        val = ", ".join(f"{int(mo[k][0])} {OK.NOMS_FORMES[k]}" for k in ("suite", "dizaine", "finale"))
        ajoute("forme", "Optimum : formes rares (plus longue suite, plus grand groupe par dizaine, par finale)", val,
               f"{100 * float(moh['formes'].mean()):.0f} % des grilles au hasard ont une forme rare "
               f"({OK.texte_formes(n)})", "éliminées" if r is not None and r.formes else "Indifférent",
               None if r is None or not r.formes else not bool(mo["formes"][0]))
        for k in OK.TAILLES:
            v = float(mo[("delai", k)][0])
            dist = moh[("delai", k)]
            dist = dist[~np.isnan(dist)]
            choix, p = (r.delais.get(k, ("indifferent", None)) if r is not None else ("indifferent", None))
            actif = choix != "indifferent" and p is not None
            ajoute("passe", f"Optimum : délai moyen de retour des groupes de {k} (jours)",
                   "aucun groupe déjà sorti" if np.isnan(v) else f"{v:.0f}",
                   _fourchette(dist) if len(dist) else "", f"de {p[0]} à {p[1]} jours" if actif else "Indifférent",
                   None if not actif else bool(np.isnan(v) or p[0] <= v <= p[1]))
        for k in OK.niveaux_mois(n):
            v = int(mo[("mois", k)][0])
            lim = r.mois.get(k) if r is not None else None
            ajoute("passe", f"Optimum : tirages à {k} bons ou plus dans un même mois (le plus chargé)", str(v),
                   _fourchette(moh[("mois", k)]), f"au plus {lim}" if lim is not None else "Indifférent",
                   None if lim is None else v <= lim)
    return lignes

"""Générateur de grilles Crescendo, compteur exact des grilles restantes et rétro-test des réglages.

Rien ici n'augmente les chances : chaque grille a exactement la même probabilité de sortir. Les réglages servent
à choisir des grilles « comme les vrais tirages » et à limiter le nombre de grilles possibles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from . import config as CF
from . import criteres as K
from .moteur import Historique, gains_moyens, grilles_hasard, masques, popcount, toutes_les_grilles


@dataclass
class ResultatGeneration:
    grilles: List[List[int]]
    essais: int
    part: float              # part des grilles au hasard acceptées
    message: str = ""


def _cles(reg: K.Reglages) -> set:
    return reg.cles_utiles() | {"max"} if any(
        cm.choix != "indifferent" for k, cm in reg.motifs.items() if k in ("rep9", "rep8")) else reg.cles_utiles()


def generer(h: Historique, t: int, reg: K.Reglages, nb: int = 1, graine: Optional[int] = None,
            vr: Optional[K.ValeursReelles] = None, essais_max: int = 1_500_000, lot: int = 50_000) -> ResultatGeneration:
    rng = np.random.default_rng(graine)
    vr = vr or K.valeurs_reelles(h, t)
    vus = K.derniers_vus(h, t) if any(c in reg.cles_utiles() for c in ("g3", "g4", "g5")) else None
    cles = _cles(reg)
    trouvees: List[List[int]] = []
    deja = set()
    essais = acceptees = 0
    while len(trouvees) < nb and essais < essais_max:
        g = grilles_hasard(lot, rng)
        if reg.imposes:                       # place d'office les numéros imposés pour ne pas tout rejeter
            g = _avec_imposes(g, reg.imposes, reg.exclus, rng)
        F = K.mesurer(g, h, t, cles, vus)
        ok = K.filtrer(g, F, reg, vr)
        essais += lot
        acceptees += int(ok.sum())
        for row in g[ok]:
            key = tuple(int(x) for x in row)
            if key not in deja:
                deja.add(key)
                trouvees.append(list(key))
                if len(trouvees) >= nb:
                    break
    part = acceptees / essais if essais else 0.0
    msg = ""
    if len(trouvees) < nb:
        msg = (f"Seulement {len(trouvees)} grille(s) trouvée(s) sur {essais:,} essais : les réglages sont trop "
               "serrés. Desserre un ou deux critères.").replace(",", " ")
    return ResultatGeneration(trouvees, essais, part, msg)


def _avec_imposes(g: np.ndarray, imposes: List[int], exclus: List[int], rng) -> np.ndarray:
    imp = sorted(set(int(x) for x in imposes))[:10]
    reste = [n for n in range(1, 26) if n not in imp and n not in set(exclus)]
    k = 10 - len(imp)
    if k <= 0:
        return np.tile(np.array(imp[:10]), (len(g), 1))
    if len(reste) < k:
        return g
    idx = np.argsort(rng.random((len(g), len(reste))), axis=1)[:, :k]
    autres = np.array(reste)[idx]
    return np.sort(np.concatenate([np.tile(np.array(imp), (len(g), 1)), autres], axis=1), axis=1)


def controler(h: Historique, t: int, numeros: List[int], reg: K.Reglages,
              vr: Optional[K.ValeursReelles] = None) -> List[dict]:
    """Tableau critère par critère pour une grille : valeur, réglage, accepté ou non."""
    vr = vr or K.valeurs_reelles(h, t)
    g = np.array([sorted(numeros)])
    F = K.mesurer(g, h, t)
    ok, det = K.filtrer(g, F, reg, vr, detail=True)
    lignes = []
    for m in K.MESURES:
        ch = reg.choix(m.cle)
        v = F[m.cle][0]
        z = K.zone(vr, m.cle)
        lignes.append({"Critère": m.libelle, "Ta grille": K.fmt(v, m.entier),
                       "Vrais tirages": z.texte(m.unite) if z else "pas assez de tirages",
                       "Réglage": K.texte_choix(ch, vr, m.cle),
                       "": ("✅" if det.get(m.libelle, [True])[0] else "⛔") if ch.actif() else "·"})
    for mo in K.MOTIFS:
        cm = reg.motif(mo.cle)
        a = bool(mo.test(F)[0])
        att = K.attente_motif(vr, mo.cle)
        ec = K.ecarts_motif(vr, mo.cle)
        info = (f"{len(vr.motifs_idx[mo.cle])} vrais tirages, un tous les {np.mean(ec):.1f} tirages, dernier il y a "
                f"{att} tirage(s)".replace(".", ",") if ec else f"{len(vr.motifs_idx[mo.cle])} vrai(s) tirage(s)")
        reg_txt = K.CHOIX_MOTIF[cm.choix]
        if cm.choix == "delai" and ec:
            reg_txt += " : " + K.texte_choix(cm.delai, vr, mo.cle, np.array(ec, float))
        lignes.append({"Critère": mo.libelle, "Ta grille": "oui" if a else "non", "Vrais tirages": info,
                       "Réglage": reg_txt,
                       "": ("✅" if det.get(mo.libelle, [True])[0] else "⛔") if cm.choix != "indifferent" else "·"})
    return lignes


@dataclass
class Compte:
    restantes: int
    total: int = CF.NB_COMBINAISONS

    @property
    def part(self) -> float:
        return self.restantes / self.total


def compter(h: Historique, t: int, reg: K.Reglages, vr: Optional[K.ValeursReelles] = None,
            progression: Optional[Callable[[float], None]] = None, lot: int = 120_000) -> Compte:
    """Compte exact des grilles (sur 3 268 760) acceptées par le réglage pour le tirage visé."""
    vr = vr or K.valeurs_reelles(h, t)
    toutes = toutes_les_grilles()
    cles = _cles(reg)
    vus = K.derniers_vus(h, t) if any(c in cles for c in ("g3", "g4", "g5")) else None
    n = 0
    for s in range(0, len(toutes), lot):
        g = toutes[s:s + lot].astype(np.int64)
        if reg.exclus:
            g = g[~np.isin(g, reg.exclus).any(1)]
        if reg.imposes:
            g = g[np.isin(g, reg.imposes).sum(1) == len(set(reg.imposes))]
        if len(g):
            F = K.mesurer(g, h, t, cles, vus)
            n += int(K.filtrer(g, F, reg, vr).sum())
        if progression:
            progression(min(1.0, (s + lot) / len(toutes)))
    return Compte(n)


def estimer(h: Historique, t: int, reg: K.Reglages, vr: Optional[K.ValeursReelles] = None,
            n: int = 60_000, graine: int = 7) -> Compte:
    rng = np.random.default_rng(graine)
    vr = vr or K.valeurs_reelles(h, t)
    g = grilles_hasard(n, rng)
    cles = _cles(reg)
    vus = K.derniers_vus(h, t) if any(c in cles for c in ("g3", "g4", "g5")) else None
    F = K.mesurer(g, h, t, cles, vus)
    return Compte(int(round(K.filtrer(g, F, reg, vr).mean() * CF.NB_COMBINAISONS)))


# --- rétro-test ------------------------------------------------------------------------------------------------

@dataclass
class LigneRetro:
    nom: str
    part: float               # part moyenne des grilles acceptées
    bons: float               # bons numéros moyens
    sept: float               # part des grilles à 7 bons ou plus
    rendement: float          # gain moyen pour 1 € (lettre au hasard)
    marge: float              # ± marge d'erreur (95 %) du rendement
    rendement_19h: Optional[float]
    tirages: int


def retro_test(h: Historique, reglages: List[K.Reglages], nb_tirages: int = 150, grilles: int = 3000,
               heure: Optional[int] = None, graine: int = 11,
               progression: Optional[Callable[[float], None]] = None) -> List[LigneRetro]:
    """Pour chacun des derniers tirages : grilles au hasard, chaque réglage calculé avec les seuls tirages d'avant,
    puis les vrais gains de ce tirage. Le hasard sert de référence."""
    rng = np.random.default_rng(graine)
    G = gains_moyens(h)
    N = len(h)
    debut = max(K.MIN_TIRAGES + 20, N - nb_tirages)
    idx = [i for i in range(debut, N) if heure is None or int(h.heures[i]) == heure]
    acc = {r.nom: {"part": [], "bons": [], "sept": [], "gain": [], "g19": []} for r in reglages}
    acc["Hasard"] = {"part": [], "bons": [], "sept": [], "gain": [], "g19": []}
    cles = set().union(*[_cles(r) for r in reglages]) if reglages else set()
    for n_, t in enumerate(idx):
        vr = K.valeurs_reelles(h, t)
        g = grilles_hasard(grilles, rng)
        vus = K.derniers_vus(h, t) if any(c in cles for c in ("g3", "g4", "g5")) else None
        F = K.mesurer(g, h, t, cles, vus)
        bons = popcount(masques(g) & h.masques[t]).astype(np.int64)
        gain = G[t][bons]
        sets = {"Hasard": np.ones(len(g), bool)}
        for r in reglages:
            sets[r.nom] = K.filtrer(g, F, r, vr)
        for nom, s in sets.items():
            if not s.any():
                continue
            a = acc[nom]
            a["part"].append(s.mean())
            a["bons"].append(bons[s].mean())
            a["sept"].append((bons[s] >= 7).mean())
            a["gain"].append(gain[s].mean())
            if int(h.heures[t]) == 19:
                a["g19"].append(gain[s].mean())
        if progression:
            progression((n_ + 1) / max(len(idx), 1))
    out = []
    for nom in ["Hasard"] + [r.nom for r in reglages]:
        a = acc[nom]
        if not a["gain"]:
            out.append(LigneRetro(nom, 0, 0, 0, 0, 0, None, 0))
            continue
        gg = np.array(a["gain"])
        out.append(LigneRetro(nom, float(np.mean(a["part"])), float(np.mean(a["bons"])), float(np.mean(a["sept"])),
                              float(gg.mean()), float(1.96 * gg.std() / np.sqrt(len(gg))),
                              float(np.mean(a["g19"])) if a["g19"] else None, len(gg)))
    return out

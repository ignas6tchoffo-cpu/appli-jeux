"""« Notre méthode » : un modèle simple (numpy) qui estime, pour chaque cheval, la probabilité de gagner et
d'être dans les 5 premiers, en partant de la cote et en ajoutant des informations sur le cheval.

Modèle : logit conditionnel « éclaté » (Plackett-Luce) sur les 5 premières places, pénalité L2, appris sur les
courses 2016-2023 (réglable dans config/quinte.yaml). Chaque information n'utilise que des données d'AVANT la
course (pas de triche) : la forme du driver et de l'entraîneur est calculée avec notre propre historique de
Quinté+ jusqu'à la veille. Seule exception assumée : la cote utilisée est la dernière cote du PMU (au départ),
proche de celle qu'on voit 10 à 15 minutes avant.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import DONNEES, Regles, charger_regles

FICHIER_MODELE = DONNEES / "quinte_modele.json"

NOMS = {
    "log_p_marche": "Cote (probabilité du marché)",
    "mus_moy5": "Musique : place moyenne (5 dernières)",
    "mus_vict5": "Musique : victoires (5 dernières)",
    "mus_podium5": "Musique : podiums (5 dernières)",
    "mus_faute5": "Musique : disqualifié / arrêté / tombé (5 dernières)",
    "mus_derniere": "Musique : dernière place",
    "mus_nb": "Musique : nombre de courses connues",
    "repos": "Jours depuis son dernier Quinté+",
    "deja_vu": "Déjà couru un Quinté+",
    "driver_forme": "Forme du driver / jockey (30 jours)",
    "driver_long": "Réussite du driver / jockey (1 an)",
    "entraineur_forme": "Forme de l'entraîneur (30 jours)",
    "entraineur_long": "Réussite de l'entraîneur (1 an)",
    "driver_change": "Changement de driver / jockey",
    "deferre_4": "Déferré des 4 pieds",
    "deferre": "Déferré (au moins 2 pieds)",
    "deferre_change": "Ferrure changée depuis son dernier Quinté+",
    "oeilleres": "Œillères",
    "recul": "Recul au départ (trot, par 25 m)",
    "corde": "Place à la corde (galop)",
    "age": "Âge",
    "age2": "Âge (au carré)",
    "log_gains": "Gains en carrière (log)",
    "gains_course": "Gains par course (log)",
    "taux_vict": "Taux de victoires en carrière",
    "taux_place": "Taux de places en carrière",
    "femelle": "Jument / femelle",
    "poids_rel": "Poids par rapport à la moyenne (galop)",
    "avis_pos": "Avis de l'entraîneur positif",
    "avis_neg": "Avis de l'entraîneur négatif",
}
VARIABLES = list(NOMS)
COLS = ["f_" + v for v in VARIABLES]      # colonnes ajoutées à la table (préfixe f_ : pas de conflit)
RE_MUS = re.compile(r"(\d|[A-Za-z])([amphsc])", re.I)


def lire_musique(m: Optional[str], n: int = 5) -> List[int]:
    """« 2a1aDa(25)0a » -> [2, 1, 11, 10] : place (0 = au-delà de la 9e -> 10 ; D, A, T, R... -> 11)."""
    if not m:
        return []
    m = re.sub(r"\(\d+\)", "", str(m))
    out = []
    i = 0
    while i < len(m) and len(out) < n:
        c = m[i]
        if c.isdigit():
            v = int(c)
            out.append(10 if v == 0 else v)
            i += 2 if i + 1 < len(m) and m[i + 1].isalpha() else 1
        elif c.isalpha() and i + 1 < len(m) and m[i + 1].isalpha() and c.upper() in "DATRI":
            out.append(11)
            i += 2
        else:
            i += 1
    return out


def _taux(h: deque, jour: date, fenetre: int, a: float = 1.0, base: float = 0.3) -> Tuple[float, int]:
    """Taux de « top 5 » lissé (a pseudo-courses à base) des courses dans la fenêtre (jours), avant le jour."""
    while h and (jour - h[0][0]).days > 365:
        h.popleft()
    xs = [t for d, t in h if (jour - d).days <= fenetre]
    return (sum(xs) + a * base) / (len(xs) + a), len(xs)


def construire(df: pd.DataFrame, R: Optional[Regles] = None) -> pd.DataFrame:
    """Ajoute les variables du modèle à la table des partants (triée par date). Rien n'utilise la course elle-même
    ni les courses suivantes (sauf la cote finale)."""
    R = R or charger_regles()
    fen = int(R.valeur("modele", "forme_jours", defaut=30))
    df = df.sort_values(["date_course", "course_id", "num"]).reset_index(drop=True)
    n = len(df)
    out = {v: np.full(n, np.nan) for v in VARIABLES}
    hist_drv: Dict[str, deque] = defaultdict(deque)
    hist_ent: Dict[str, deque] = defaultdict(deque)
    dernier_vu: Dict[str, Tuple[date, Optional[str]]] = {}
    jours = pd.to_datetime(df["date_course"]).dt.date.values
    C = {k: df[k].tolist() for k in ("p_marche", "musique", "nom", "deferre", "driver", "entraineur", "driver_change",
                                     "oeilleres", "age", "gains_carriere", "nb_courses", "nb_victoires", "nb_places",
                                     "sexe", "avis_entraineur", "arrivee", "top5")}
    # on traite course par course ; les historiques ne sont mis à jour qu'après chaque JOUR complet
    en_attente: List[tuple] = []
    jour_courant = None
    for i in range(n):
        j = jours[i]
        if j != jour_courant:
            for (dj, drv, ent, nom, ferr, t5) in en_attente:
                if drv:
                    hist_drv[drv].append((dj, t5))
                if ent:
                    hist_ent[ent].append((dj, t5))
                if nom:
                    dernier_vu[nom] = (dj, ferr)
            en_attente = []
            jour_courant = j
        cote = C["p_marche"][i]
        out["log_p_marche"][i] = np.log(cote) if cote and cote > 0 else np.nan
        mus = lire_musique(C["musique"][i])
        if mus:
            out["mus_moy5"][i] = np.mean(mus)
            out["mus_vict5"][i] = sum(1 for x in mus if x == 1)
            out["mus_podium5"][i] = sum(1 for x in mus if x <= 3)
            out["mus_faute5"][i] = sum(1 for x in mus if x == 11)
            out["mus_derniere"][i] = mus[0]
        out["mus_nb"][i] = min(len(mus), 5)
        nom = C["nom"][i]
        ferr = C["deferre"][i]
        vu = dernier_vu.get(nom)
        if vu:
            out["repos"][i] = min((j - vu[0]).days, 365) / 30.0
            out["deja_vu"][i] = 1
            out["deferre_change"][i] = 1 if (vu[1] or "") != (ferr or "") else 0
        else:
            out["repos"][i] = 365 / 30.0
            out["deja_vu"][i] = 0
            out["deferre_change"][i] = 0
        drv, ent = C["driver"][i], C["entraineur"][i]
        out["driver_forme"][i] = _taux(hist_drv[drv], j, fen)[0] if drv else 0.3
        out["driver_long"][i] = _taux(hist_drv[drv], j, 365, a=3)[0] if drv else 0.3
        out["entraineur_forme"][i] = _taux(hist_ent[ent], j, fen)[0] if ent else 0.3
        out["entraineur_long"][i] = _taux(hist_ent[ent], j, 365, a=3)[0] if ent else 0.3
        dc = C["driver_change"][i]
        out["driver_change"][i] = dc if dc == dc and dc is not None else 0
        f = str(ferr or "")
        out["deferre_4"][i] = 1 if f == "DEFERRE_ANTERIEURS_POSTERIEURS" else 0
        out["deferre"][i] = 1 if f.startswith("DEFERRE") else 0
        oe = str(C["oeilleres"][i] or "")
        out["oeilleres"][i] = 1 if oe and oe != "SANS_OEILLERES" else 0
        age = C["age"][i]
        out["age"][i] = age if age == age and age is not None else np.nan
        g = C["gains_carriere"][i]
        nc = C["nb_courses"][i]
        out["log_gains"][i] = np.log1p(g) if g == g and g is not None else np.nan
        out["gains_course"][i] = np.log1p(g / nc) if g == g and g is not None and nc and nc == nc else np.nan
        nv, npl = C["nb_victoires"][i], C["nb_places"][i]
        out["taux_vict"][i] = nv / nc if nc and nc == nc and nv == nv else np.nan
        out["taux_place"][i] = npl / nc if nc and nc == nc and npl == npl else np.nan
        sexe = str(C["sexe"][i] or "")
        out["femelle"][i] = 1 if sexe.startswith("FEMELLE") or sexe.startswith("JUMENT") else 0
        avis = str(C["avis_entraineur"][i] or "")
        out["avis_pos"][i] = 1 if avis == "POSITIF" else 0
        out["avis_neg"][i] = 1 if avis == "NEGATIF" else 0
        if C["arrivee"][i]:
            en_attente.append((j, drv, ent, nom, ferr, int(C["top5"][i])))
    for v in VARIABLES:
        df["f_" + v] = out[v]
    df["f_age2"] = df["f_age"] ** 2
    g = df.groupby("course_id")
    # recul (trot) : distance en plus du départ le plus court, par 25 m
    hd = df["handicap_distance"].astype(float)
    df["f_recul"] = ((hd - hd.groupby(df["course_id"]).transform("min")) / 25.0).fillna(0)
    est_galop = df["discipline"].isin(["PLAT", "HAIE", "STEEPLECHASE", "CROSS"])
    corde = df["place_corde"].astype(float) / df["nb"].astype(float)
    df["f_corde"] = np.where(est_galop, corde, 0.0)
    df["f_corde"] = df["f_corde"].fillna(0)
    poids = df["poids"].astype(float)
    df["f_poids_rel"] = np.where(est_galop, poids - poids.groupby(df["course_id"]).transform("mean"), 0.0)
    df["f_poids_rel"] = df["f_poids_rel"].fillna(0)
    # valeurs manquantes : moyenne de la course, sinon moyenne générale
    for v in COLS:
        col = df[v].astype(float)
        col = col.fillna(col.groupby(df["course_id"]).transform("mean"))
        df[v] = col.fillna(col.mean() if col.notna().any() else 0.0)
    return df


# --- logit conditionnel « éclaté » ----------------------------------------------------------------------

@dataclass
class Modele:
    beta: np.ndarray
    moyenne: np.ndarray
    ecart: np.ndarray
    variables: List[str]
    periode: Tuple[str, str]
    nb_courses: int
    log_vraisemblance: float = 0.0

    def force(self, df: pd.DataFrame) -> np.ndarray:
        X = (df[self.variables].to_numpy(float) - self.moyenne) / self.ecart
        return X @ self.beta

    def sauver(self, chemin: Path = FICHIER_MODELE):
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(json.dumps({"beta": self.beta.tolist(), "moyenne": self.moyenne.tolist(),
                                      "ecart": self.ecart.tolist(), "variables": self.variables,
                                      "periode": list(self.periode), "nb_courses": self.nb_courses,
                                      "log_vraisemblance": self.log_vraisemblance}, ensure_ascii=False, indent=1))

    @staticmethod
    def charger(chemin: Path = FICHIER_MODELE) -> Optional["Modele"]:
        if not chemin.exists():
            return None
        d = json.loads(chemin.read_text())
        if d.get("variables") != COLS:
            return None
        return Modele(np.array(d["beta"]), np.array(d["moyenne"]), np.array(d["ecart"]), d["variables"],
                      tuple(d["periode"]), d["nb_courses"], d.get("log_vraisemblance", 0.0))

    def importance(self) -> pd.DataFrame:
        return pd.DataFrame({"Information": [NOMS.get(v[2:], v) for v in self.variables], "Poids": self.beta,
                             "Effet": ["augmente les chances" if b > 0.02 else "diminue les chances" if b < -0.02
                                       else "presque sans effet" for b in self.beta]}
                            ).sort_values("Poids", key=np.abs, ascending=False)


def _etapes(df: pd.DataFrame, places: int = 5):
    """Groupes de choix du modèle éclaté : pour chaque course et chaque place 1..5, les chevaux encore en lice."""
    lignes, groupes, choix = [], [], []
    gid = 0
    for cid, g in df.groupby("course_id", sort=False):
        idx = g.index.to_numpy()
        pl = g["place"].to_numpy()
        if not np.any(pl == 1):
            continue
        restant = np.ones(len(idx), bool)
        for s in range(1, places + 1):
            gagnant = np.where(pl == s)[0]
            if len(gagnant) != 1 or restant.sum() < 2:
                break
            sel = idx[restant]
            lignes.append(sel)
            groupes.append(np.full(len(sel), gid))
            choix.append(np.isin(sel, idx[gagnant]).astype(float))
            restant[gagnant[0]] = False
            gid += 1
    if not lignes:
        return None
    return np.concatenate(lignes), np.concatenate(groupes), np.concatenate(choix), gid


def entrainer(df: pd.DataFrame, debut: str, fin: str, R: Optional[Regles] = None) -> Modele:
    """Apprend le modèle sur les courses entre debut et fin (AAAA-MM-JJ), avec des cotes connues."""
    R = R or charger_regles()
    lam = float(R.valeur("modele", "regularisation", defaut=1.0))
    d = df[(df["date_course"] >= debut) & (df["date_course"] <= fin) & df["cote"].notna()]
    d = d[d.groupby("course_id")["cote"].transform("count") == d.groupby("course_id")["num"].transform("count")]
    X0 = d[COLS].to_numpy(float)
    mu, sd = X0.mean(0), X0.std(0)
    sd[sd < 1e-9] = 1.0
    et = _etapes(d.reset_index(drop=True))
    if et is None:
        raise ValueError("Pas assez de courses pour apprendre le modèle")
    lig, grp, y, ng = et
    X = (d.reset_index(drop=True)[COLS].to_numpy(float)[lig] - mu) / sd
    beta = np.zeros(X.shape[1])
    beta[COLS.index("f_log_p_marche")] = 1.0 * sd[COLS.index("f_log_p_marche")]   # départ : la cote seule
    ll = 0.0
    for _ in range(int(R.valeur("modele", "iterations", defaut=300))):
        s = X @ beta
        m = np.full(ng, -np.inf)
        np.maximum.at(m, grp, s)
        e = np.exp(s - m[grp])
        z = np.bincount(grp, e, ng)
        p = e / z[grp]
        ll = float(np.sum(y * (s - m[grp] - np.log(z[grp])))) - lam / 2 * beta @ beta
        grad = X.T @ (y - p) - lam * beta
        px = np.zeros((ng, X.shape[1]))
        np.add.at(px, grp, p[:, None] * X)
        H = (X * p[:, None]).T @ X - px.T @ px + lam * np.eye(X.shape[1])
        pas = np.linalg.solve(H, grad)
        beta = beta + pas
        if np.max(np.abs(pas)) < 1e-6:
            break
    return Modele(beta, mu, sd, list(COLS), (debut, fin), int(d["course_id"].nunique()), ll)


def probabilites(df: pd.DataFrame, force: np.ndarray, tirages: int = 2000, graine: int = 7) -> pd.DataFrame:
    """Probabilité de gagner (exacte) et d'être dans les 5 premiers (simulation Plackett-Luce) par cheval."""
    out = df[["course_id", "num"]].copy()
    out["force"] = force
    pw = np.zeros(len(df))
    p5 = np.zeros(len(df))
    rng = np.random.default_rng(graine)
    for cid, idx in out.groupby("course_id").indices.items():
        s = force[idx]
        e = np.exp(s - s.max())
        pw[idx] = e / e.sum()
        g = rng.gumbel(size=(tirages, len(idx))) + s
        rang = np.argsort(-g, axis=1)[:, :5]
        cpt = np.bincount(rang.ravel(), minlength=len(idx))
        p5[idx] = cpt / tirages
    out["p_gagne"] = pw
    out["p_top5"] = p5
    return out


def sous_cotes(p_gagne: np.ndarray, p_marche: np.ndarray, R: Optional[Regles] = None) -> np.ndarray:
    R = R or charger_regles()
    marge = float(R.valeur("modele", "marge_sous_cote", defaut=0.03))
    ratio = float(R.valeur("modele", "ratio_sous_cote", defaut=1.25))
    pm = np.nan_to_num(p_marche, nan=1.0)
    return (p_gagne - pm >= marge) & (p_gagne >= ratio * pm)

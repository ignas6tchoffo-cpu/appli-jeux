"""Interface web locale de l'application Keno.

Lancer :  python3 -m streamlit run app.py      (ou double-cliquer sur lancer.command)
"""
from __future__ import annotations

import sys
from pathlib import Path
from datetime import date, datetime, time, timedelta

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pour trouver le dossier keno


def _preparer_bases_en_ligne() -> None:
    """Version en ligne : les grosses bases (Quinté+, ancien Pick5) sont rangées compressées (.db.gz), car GitHub
    refuse les fichiers de plus de 100 Mo. On les décompresse au premier démarrage. Un verrou évite que deux
    visiteurs qui arrivent en même temps décompressent le même fichier ensemble."""
    import fcntl
    import gzip
    import os
    import shutil
    dossier = Path(__file__).resolve().parent / "donnees"
    if all(gz.with_suffix("").exists() for gz in dossier.glob("*.db.gz")):
        return
    with open(dossier / ".decompression.lock", "w") as verrou:
        fcntl.flock(verrou, fcntl.LOCK_EX)
        try:
            for gz in dossier.glob("*.db.gz"):
                cible = gz.with_suffix("")
                if cible.exists():
                    continue
                tmp = dossier / f"{cible.name}.{os.getpid()}.tmp"
                with gzip.open(gz, "rb") as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                os.replace(tmp, cible)
        finally:
            fcntl.flock(verrou, fcntl.LOCK_UN)


_preparer_bases_en_ligne()


def _recharger_si_modifie() -> None:
    """Après une mise à jour des fichiers, recharge les modules keno/, eurodreams/, euromillions/ et loto/ même si
    l'application était restée ouverte (sinon l'ancienne version reste affichée)."""
    racine = Path(__file__).resolve().parent
    fichiers = [*racine.glob("keno/*.py"), *racine.glob("eurodreams/*.py"), *racine.glob("euromillions/*.py"), *racine.glob("loto/*.py"),
                *racine.glob("quinte/*.py"), *racine.glob("crescendo/*.py"), *racine.glob("superpick5/*.py"),
                *racine.glob("config/*.yaml")]
    signature = max((f.stat().st_mtime for f in fichiers), default=0.0)
    ancienne = getattr(sys, "_signature_appli_keno", None)
    if ancienne is not None and ancienne != signature:
        for nom in [n for n in sys.modules if n.split(".")[0] in ("keno", "eurodreams", "euromillions", "loto", "quinte", "crescendo",
                                                                "superpick5")]:
            del sys.modules[nom]
        st.cache_data.clear()
        st.cache_resource.clear()
    sys._signature_appli_keno = signature


_recharger_si_modifie()

from keno import analyses as A
from keno import etude as E
from keno import export as X
from keno import historique as H
from keno import suivi as S
from keno import ui as U
from keno import bilan as B
from keno import reperes as RJ
from keno import optimum as OK
from keno.config import charger_regles
from keno.db import connecter
from keno.generateur import Criteres, controler_grille, estimer_restantes, evaluer_filtres, generer
from keno.moteur import analyser_grille, charger_historique

st.set_page_config(page_title="Keno – analyse et suivi", page_icon="🎱", layout="wide")
U.appliquer_style()


def _verifier_mot_de_passe() -> None:
    """Version en ligne : l'appli demande un mot de passe, rangé dans les « Secrets » de Streamlit Cloud
    (clé mot_de_passe). Sans secret configuré (sur un ordinateur), rien n'est demandé."""
    try:
        attendu = str(st.secrets.get("mot_de_passe", "") or "")
    except Exception:
        attendu = ""
    en_ligne = str(Path(__file__).resolve()).startswith("/mount/src")      # dossier des applis Streamlit Cloud
    if st.session_state.get("_acces_ok") or (not attendu and not en_ligne):
        return
    if not attendu:      # en ligne sans mot de passe configuré : on ferme plutôt que d'ouvrir à tout le monde
        st.error("Application fermée : aucun mot de passe n'est configuré (Settings > Secrets).")
        st.stop()
    import hmac
    st.title("🎱 Application Jeux")
    st.write("Cette application est privée. Entre le mot de passe qu'on t'a donné.")
    saisi = st.text_input("Mot de passe", type="password")
    if saisi:
        if hmac.compare_digest(saisi.strip(), attendu):
            st.session_state["_acces_ok"] = True
            st.rerun()
        st.error("Mot de passe incorrect.")
    st.stop()


_verifier_mot_de_passe()

R = charger_regles()
NOMS_STRUCTURE = {"pairs": "Numéros pairs", "bas": "Numéros bas (1 à 28)", "dizaines": "Dizaines couvertes",
                  "consecutifs": "Paires de numéros consécutifs", "somme": "Somme des numéros"}
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]


# --- outils ----------------------------------------------------------------------

def cnx():
    return connecter()


def euros(x: float) -> str:
    return f"{x:,.2f} €".replace(",", " ").replace(".", ",")


def pct(x: float, decimales: int = 1) -> str:
    return f"{100 * x:.{decimales}f} %".replace(".", ",")


def date_longue(d: date) -> str:
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"


def heure(h: str) -> str:
    return h.replace(":", "h")


def prochain_tirage(maintenant: datetime | None = None) -> date:
    maintenant = maintenant or datetime.now()
    limite = time.fromisoformat(R.heure_limite_jeu)
    return maintenant.date() if maintenant.time() < limite else maintenant.date() + timedelta(days=1)


@st.cache_data(show_spinner=False)
def historique(cle: str):
    with cnx() as c:
        return charger_historique(c)


def hist():
    with cnx() as c:
        n, d = c.execute("SELECT COUNT(*), MAX(date_tirage) FROM tirages").fetchone()
    return historique(f"{n}-{d}")


@st.cache_resource(show_spinner=False)
def etude(cle: str):
    return E.etude_en_cache(hist())


@st.cache_data(show_spinner=False)
def structure_vs_hasard(cle: str):
    return E.comparer_structure(hist())


def ligne_tirage(d: date, numeros, mult: int | None = None, trouves=(), score: str = "") -> str:
    return (f'<div class="tirage"><div class="date">{d:%d/%m/%Y}<small>{JOURS[d.weekday()]}</small></div>'
            f'{U.boules_html(numeros, trouves, petite=True)}'
            + (U.mult_html(mult) if mult else "")
            + (f'<span class="score">{score}</span>' if score else "") + "</div>")


def chiffre(titre: str, valeur: str, legende: str = "", couleur: str = "") -> str:
    return U.carte(titre, f'<div class="chiffre {couleur}">{valeur}</div>'
                   + (f'<div class="legende">{legende}</div>' if legende else ""))


def couleur_solde(x: float) -> str:
    return "vert" if x > 0 else "rouge" if x < 0 else ""


def rappel_independance():
    st.caption("ℹ️ " + S.AVERTISSEMENTS[0] + " " + S.AVERTISSEMENTS[1])


# --- affichage d'une analyse de grille ----------------------------------------------

def tableau_analyse(a):
    """Un tableau par nombre de bons numéros, avec son total (section 5)."""
    for k in sorted(a.par_bons, reverse=True):
        lignes = a.par_bons[k]
        titre = (f"{k} bon(s) numéro(s) : {len(lignes)} tirage(s) · gains {euros(a.total_sans(k))} "
                 f"sans multiplicateur, {euros(a.total_avec(k))} avec")
        with st.expander(titre, expanded=bool(lignes) and k >= 7):
            if not lignes:
                st.caption("Aucun tirage.")
                continue
            df = pd.DataFrame([{"Date": l.date_tirage.strftime("%d/%m/%Y"),
                                "Numéros trouvés": " ".join(map(str, l.trouves)),
                                "Multiplicateur": f"x{l.multiplicateur}",
                                "Gain sans multiplicateur": l.gain_sans,
                                "Gain avec multiplicateur": l.gain_avec} for l in reversed(lignes)])
            total = pd.DataFrame([{"Date": "TOTAL", "Numéros trouvés": f"{len(lignes)} tirage(s)",
                                   "Multiplicateur": "", "Gain sans multiplicateur": a.total_sans(k),
                                   "Gain avec multiplicateur": a.total_avec(k)}])
            st.dataframe(pd.concat([df, total], ignore_index=True), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.2f €")
                                        for c in ("Gain sans multiplicateur", "Gain avec multiplicateur")})


def afficher_analyse(a, cle: str):
    U.afficher(U.carte(f"Grille testée sur {a.nb_tirages} tirages", U.boules_html(a.numeros)))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        U.afficher(chiffre("Meilleur résultat", f"{a.max_bons} bons", f"sur {len(a.numeros)} numéros joués"))
    with c2:
        U.afficher(chiffre("Tirages avec au moins 5 bons", str(sum(a.nombre(k) for k in range(5, 11)))))
    with c3:
        U.afficher(chiffre("Solde sans multiplicateur", euros(a.solde_sans),
                           f"{euros(a.total_sans())} gagnés pour {euros(a.investi_sans)} joués",
                           couleur_solde(a.solde_sans)))
    with c4:
        U.afficher(chiffre("Solde avec multiplicateur", euros(a.solde_avec),
                           f"{euros(a.total_avec())} gagnés pour {euros(a.investi_avec)} joués",
                           couleur_solde(a.solde_avec)))
    resume = pd.DataFrame([{"Bons numéros": k, "Tirages": a.nombre(k),
                            "Gains sans multiplicateur": a.total_sans(k),
                            "Gains avec multiplicateur": a.total_avec(k)}
                           for k in sorted(a.par_bons, reverse=True)])
    st.dataframe(resume, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f €")
                                for c in ("Gains sans multiplicateur", "Gains avec multiplicateur")})
    st.markdown("##### Détail tirage par tirage")
    tableau_analyse(a)
    nom = "analyse_" + "-".join(map(str, a.numeros))
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Exporter en Excel", X.vers_excel(a), f"{nom}.xlsx", key=f"{cle}_xlsx", width="stretch",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c2.download_button("Exporter en CSV", X.vers_csv(a), f"{nom}.csv", key=f"{cle}_csv", mime="text/csv",
                       width="stretch")


# --- choix du jeu (Keno, EuroDreams, EuroMillions ou Loto) ----------------------------------------------

JEUX = ["Keno", "EuroDreams", "EuroMillions", "Loto", "Quinté+", "Super Pick5", "Crescendo"]
st.session_state.setdefault("jeu", "Keno")
with st.sidebar:
    st.radio("Jeu", JEUX, key="jeu", horizontal=True)
for _cle in ("page", "ed_page", "em_page", "lo_page", "qp_page", "sp_page", "cr_page"):      # garde la rubrique ouverte de chaque jeu quand on passe de l'un à l'autre
    if _cle in st.session_state:
        st.session_state[_cle] = st.session_state[_cle]
if st.session_state.jeu == "EuroDreams":
    from eurodreams import pages as PED
    PED.afficher()
    st.stop()
if st.session_state.jeu == "EuroMillions":
    from euromillions import pages as PEM
    PEM.afficher()
    st.stop()
if st.session_state.jeu == "Loto":
    from loto import pages as PLO
    PLO.afficher()
    st.stop()
if st.session_state.jeu == "Quinté+":
    from quinte import pages as PQP
    PQP.afficher()
    st.stop()
if st.session_state.jeu == "Super Pick5":
    from superpick5 import pages as PSP
    PSP.afficher()
    st.stop()
if st.session_state.jeu == "Crescendo":
    from crescendo import pages as PCR
    PCR.afficher()
    st.stop()

# --- mise à jour automatique à l'ouverture -----------------------------------------

if "maj_faite" not in st.session_state:
    with st.spinner("Vérification des nouveaux tirages FDJ..."):
        with cnx() as c:
            st.session_state.maj = H.mettre_a_jour(c)
    st.session_state.maj_faite = True

# --- menu --------------------------------------------------------------------------

PAGES = {
    "Accueil": "🏠  Accueil",
    "Recherche de tirages": "🔎  Recherche de tirages",
    "Analyser une grille": "🎯  Analyser une grille",
    "Analyser un tirage passé": "📅  Analyser un tirage passé",
    "Étude des comportements": "🧪  Étude des comportements",
    "Repères du jour J": "📅  Repères du jour J",
    "Générateur de grilles": "🎲  Générateur de grilles",
    "Mes grilles jouées": "🎫  Mes grilles jouées",
    "Bilan": "📒  Bilan",
    "Statistiques": "📊  Statistiques",
    "Combinaisons répétées": "🔁  Combinaisons répétées",
    "Règles et avertissements": "📘  Règles et avertissements",
}
st.session_state.setdefault("page", "Accueil")


def aller(page_: str):
    st.session_state.page = page_


with st.sidebar:
    U.afficher('<div class="logo-keno">KENO <span>analyse</span></div>')
    page = st.radio("Menu", list(PAGES), format_func=PAGES.get, key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"Jeu jusqu'à {heure(R.heure_limite_jeu)} · résultats vers {heure(R.heure_resultats)}")
    st.caption(S.AIDE)
st.set_page_config(page_title=f"{page} · Keno")  # titre de l'onglet du navigateur = page ouverte

h = hist()
if not len(h):
    st.error("Aucun tirage en base. Importez le fichier historique FDJ depuis l'accueil.")

INDIF = "Indifférent"
MODES_K = [INDIF, "Exactement", "Au moins", "Au plus", "Entre"]
# les réglages « Forme » et « Passé » sont partagés entre le générateur et « Analyser une grille »
for _cle in [k for k in st.session_state if str(k).startswith("kg_")]:
    st.session_state[_cle] = st.session_state[_cle]


def _defaut(cle: str, valeur) -> dict:
    """Valeur de départ d'un réglage, seulement s'il n'a pas encore été réglé (évite l'avertissement Streamlit)."""
    return {} if cle in st.session_state else {"value": valeur}


def reglages_forme() -> dict:
    c1, c2, c3 = st.columns(3)
    with c1:
        parite = st.selectbox("Pairs / impairs", [INDIF, "Choisir (un nombre ou un intervalle)", "Uniquement pairs",
                                                  "Uniquement impairs"], key="kg_parite2")
        pairs = (st.slider("Nombre de numéros pairs (de … à …)", 0, 10, key="kg_pairs_plage",
                           **_defaut("kg_pairs_plage", (4, 6)))
                 if parite.startswith("Choisir") else (None, None))
        consec = st.selectbox("Numéros qui se suivent (ex. 12-13)",
                              ["indifferent", "aucun", "au_moins_un", "intervalle"],
                              format_func={"indifferent": INDIF, "aucun": "Aucun", "au_moins_un": "Au moins une paire",
                                           "intervalle": "Choisir un nombre de paires (de … à …)"}.get,
                              key="kg_consec2")
        consec_plage = (st.slider("Nombre de paires qui se suivent", 0, 9, key="kg_consec_plage",
                                  **_defaut("kg_consec_plage", (1, 2)))
                        if consec == "intervalle" else (None, None))
    with c2:
        bas_mode = st.selectbox("Numéros bas (1 à 28) / hauts (29 à 56)",
                                [INDIF, "Choisir (un nombre ou un intervalle)"], key="kg_bas_mode2")
        bas = (st.slider("Nombre de numéros bas (de … à …)", 0, 10, key="kg_bas_plage",
                         **_defaut("kg_bas_plage", (4, 6)))
               if bas_mode != INDIF else (None, None))
        diz_mode = st.selectbox("Dizaines couvertes (1-9, 10-19, …, 50-56)", [INDIF, "Choisir"], key="kg_diz_mode")
        diz = (st.slider("Nombre de dizaines", 1, 6, key="kg_diz", **_defaut("kg_diz", (4, 6))) if diz_mode == "Choisir"
               else (None, None))
    with c3:
        somme_mode = st.selectbox("Somme des numéros", [INDIF, "Choisir une plage"], key="kg_somme_mode")
        somme = (st.slider("Plage de somme", 55, 515, key="kg_somme", **_defaut("kg_somme", (240, 330)))
                 if somme_mode == "Choisir une plage" else (None, None))
        if somme_mode != INDIF:
            st.caption("Une grille de 10 numéros au hasard a une somme moyenne de 285.")
    st.caption("Pour un nombre exact, mettez les deux bornes sur la même valeur (ex. de 5 à 5).")
    return {"parite": parite, "pairs": pairs, "consec": consec, "consec_plage": consec_plage, "bas": bas,
            "diz": diz, "somme": somme}


def reglages_passe(h, taille: int = 10) -> dict:
    c1, c2 = st.columns(2)
    with c1:
        max_mode = st.selectbox("Meilleur score (plus grand nombre de bons numéros sur un tirage)",
                                [INDIF, "Choisir (de … à …)"], key="kg_max2",
                                help="Le meilleur score d'une grille est le plus grand nombre de bons numéros qu'elle "
                                     "a eu sur un tirage passé. De 0 à 7 : la grille n'a jamais eu 8, 9 ou 10 bons "
                                     "numéros. De 6 à 7 : elle a eu au moins une fois 6 ou 7, mais jamais plus.")
        max_plage = (st.slider("Meilleur score entre", 0, 10, key="kg_max_plage", **_defaut("kg_max_plage", (0, 7)))
                     if max_mode != INDIF else None)
    deja = c2.selectbox("Grille déjà sortie en entier", [INDIF, "Oui", "Non"], key="kg_deja")
    st.markdown("**Nombre de tirages où la grille a eu exactement k bons numéros**")
    st.caption(f"Repère : sur {len(h)} tirages, une grille de {taille} numéros prise au hasard a en moyenne le "
               "nombre de tirages indiqué à droite de chaque ligne.")
    hist_criteres = {}
    for k in range(10, -1, -1):
        c1, c2, c3, c4 = st.columns([1.3, 1.6, 2, 1.6])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>{k} bon{'s' if k > 1 else ''} "
                    f"numéro{'s' if k > 1 else ''}</div>", unsafe_allow_html=True)
        mode_k = c2.selectbox(f"Règle {k}", MODES_K, key=f"kg_mode_{k}", label_visibility="collapsed")
        attendu = len(h) * R.probabilite(taille, k) if k <= taille else 0.0
        if mode_k == "Entre":
            a_, b_ = c3.columns(2)
            mini = a_.number_input(f"de ({k})", 0, 400, key=f"kg_min_{k}", **_defaut(f"kg_min_{k}", 0), label_visibility="collapsed")
            maxi = b_.number_input(f"à ({k})", 0, 400, key=f"kg_max_{k}", **_defaut(f"kg_max_{k}", max(1, round(attendu))),
                                   label_visibility="collapsed")
            hist_criteres[k] = (int(mini), int(maxi))
        elif mode_k != INDIF:
            v = c3.number_input(f"N ({k})", 0, 400, key=f"kg_n_{k}", **_defaut(f"kg_n_{k}", round(attendu) if attendu >= 1 else 0),
                                label_visibility="collapsed")
            hist_criteres[k] = {"Exactement": (int(v), int(v)), "Au moins": (int(v), None),
                                "Au plus": (None, int(v))}[mode_k]
        moy = f"{attendu:.1f}".replace(".", ",")
        c4.markdown(f"<div style='padding-top:.55rem' class='legende'>hasard : en moyenne "
                    f"{moy} tirage{'s' if attendu >= 2 else ''}</div>", unsafe_allow_html=True)
    return {"max_plage": max_plage, "deja": deja, "hist_criteres": hist_criteres}


def criteres_depuis(forme: dict, passe: dict, taille: int = 10, exclus=(), imposes=(), optimum=None) -> Criteres:
    p_min, p_max = {"Uniquement pairs": (taille, taille), "Uniquement impairs": (0, 0)}.get(forme["parite"],
                                                                                           forme["pairs"])
    mp = passe["max_plage"]
    return Criteres(taille=taille, pairs_min=p_min, pairs_max=p_max,
                    consecutifs=forme["consec"] if forme["consec"] != "intervalle" else "indifferent",
                    consec_min=forme["consec_plage"][0], consec_max=forme["consec_plage"][1],
                    bas_min=forme["bas"][0], bas_max=forme["bas"][1],
                    dizaines_min=forme["diz"][0], dizaines_max=forme["diz"][1], somme_min=forme["somme"][0],
                    somme_max=forme["somme"][1], exclus=list(exclus), imposes=list(imposes),
                    nb_tirages_a=passe["hist_criteres"],
                    max_bons_au_moins=None if mp is None or mp[0] == 0 else int(mp[0]),
                    max_bons_au_plus=None if mp is None or mp[1] == 10 else int(mp[1]),
                    deja_sortie={INDIF: None, "Oui": True, "Non": False}[passe["deja"]],
                    optimum=optimum, reference=prochain_tirage())


def reinitialiser_reglages():
    for k in [k for k in st.session_state if str(k).startswith("kg_")]:
        del st.session_state[k]


@st.cache_data(show_spinner=False)
def _reperes_keno(n: int, dernier, T_: date, taille: int = 10):
    return RJ.calculer(hist(), T_, taille=taille)


def poser_moyenne_keno(taille: int = 10):
    """Bouton « Moyenne des tirages » : chaque filtre sur la zone de 80 % des vrais tirages d'avant le prochain
    tirage (grilles de `taille` numéros prises dans les vrais tirages)."""
    hh = hist()
    r = _reperes_keno(len(hh), hh.dates[-1] if len(hh) else None, prochain_tirage(), taille)
    reinitialiser_reglages()
    st.session_state.update(RJ.reglages_generateur(r))
    st.session_state["kg_moy"] = taille


AIDE_MOYENNE_KENO = ("Chaque filtre est réglé sur la zone où tombent 80 % des grilles prises dans les vrais tirages "
                     "publiés avant le prochain tirage (voir « Repères du jour J »). Tu peux ensuite tout ajuster.")


CLE_MA_METHODE = "keno_ma_methode"
_HORS_METHODE = ("kg_moy", "kg_opt_T", "kg_opt_base")


def _reglages_courants() -> dict:
    """Les réglages des filtres en cours (clés kg_), sous une forme qu'on peut enregistrer."""
    out = {}
    for k, v in st.session_state.items():
        k = str(k)
        if not k.startswith("kg_") or k in _HORS_METHODE:
            continue
        if isinstance(v, (tuple, list)) and all(isinstance(x, (int, float, str)) for x in v):
            out[k] = list(v)
        elif isinstance(v, (bool, int, float, str)):
            out[k] = v
    return out


def lire_ma_methode():
    import json
    try:
        with cnx() as c:
            r = c.execute("SELECT valeur FROM parametres WHERE cle = ?", (CLE_MA_METHODE,)).fetchone()
        return json.loads(r[0]) if r and r[0] else None
    except Exception:
        return None


def enregistrer_ma_methode():
    import json
    d = _reglages_courants()
    with cnx() as c:
        c.execute("INSERT INTO parametres(cle, valeur) VALUES (?, ?) "
                  "ON CONFLICT(cle) DO UPDATE SET valeur = excluded.valeur", (CLE_MA_METHODE, json.dumps(d)))
    st.session_state["_kg_meth_ok"] = True


def poser_ma_methode_keno():
    d = lire_ma_methode()
    if not d:
        st.session_state["_kg_meth_vide"] = True
        return
    reinitialiser_reglages()
    st.session_state.update({k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def ma_methode_active() -> bool:
    d = lire_ma_methode()
    if not d:
        return False
    cour = _reglages_courants()
    return all(cour.get(k) == v for k, v in d.items())


# --- Méthode optimum (3 décembre 2026) ---------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=16)
def _zones_opt(n: int, dernier, T_: date, taille: int):
    return OK.calculer_zones(hist(), T_, taille)


def zones_opt(taille: int = 10) -> OK.ZonesKeno:
    hh = hist()
    return _zones_opt(len(hh), hh.dates[-1] if len(hh) else None, prochain_tirage(), taille)


BASES_OPT = {"moyenne": "Moyenne des tirages", "indifferent": "Indifférent (feuille vierge)"}
AIDE_OPTIMUM_KENO = (
    "Méthode optimum : rejet des grilles qui ont déjà eu un très haut score (8, 9 ou 10 bons pour une grille de 10), "
    "élimination des formes rares (4 numéros ou plus qui se suivent, 5 ou plus dans une même dizaine, 4 ou plus avec "
    "la même finale pour une grille de 10), délais de retour des groupes de 4, 3 et 2 numéros sur leur tranche la "
    "plus chargée, et limites par mois (au plus 7 tirages à 5 bons ou plus et 3 à 6 bons ou plus pour une grille de "
    "10). Les seuils s'adaptent au nombre de numéros cochés. Base « Moyenne des tirages » (par défaut) : en plus de "
    "tous les filtres de la moyenne. Base « Indifférent » : seulement ces critères. Tout reste modifiable.")


def base_opt() -> str:
    return st.session_state.get("keno_opt_base", "moyenne")


def reglages_optimum_keno(taille: int = 10, base: str = "moyenne", T: date | None = None) -> dict:
    """Valeurs des réglages (clés kg_) de la Méthode optimum pour le tirage T, sans toucher à l'écran."""
    T = T or prochain_tirage()
    hh = hist()
    d: dict = {}
    if base == "moyenne":
        d.update(RJ.reglages_generateur(_reperes_keno(len(hh), hh.dates[-1] if len(hh) else None, T, taille)))
        d["kg_moy"] = taille
    z = _zones_opt(len(hh), hh.dates[-1] if len(hh) else None, T, taille)
    lo, hi = d.get("kg_max_plage", (0, 10))
    hi = min(int(hi), z.rejet - 1)
    d["kg_max2"], d["kg_max_plage"] = "Choisir (de … à …)", (min(int(lo), hi), hi)
    d["kg_opt_formes"] = "eliminer"
    for k, zd in z.delais.items():
        d[f"kg_opt_d{k}"] = "tranche"
        d[f"kg_opt_d{k}_de"], d[f"kg_opt_d{k}_a"], d[f"kg_opt_d{k}_T"] = zd.bas, zd.haut, (T, taille)
    for k, zm in z.mois.items():
        d[f"kg_opt_m{k}"], d[f"kg_opt_m{k}_v"] = "Au plus", zm.limite
    d["kg_opt_T"], d["kg_opt_base"] = T, base
    return d


def poser_optimum_keno(taille: int = 10, base: str | None = None):
    """Bouton « Méthode optimum » : base Moyenne des tirages (ou feuille vierge), puis les critères optimum."""
    base = base or base_opt()
    reinitialiser_reglages()
    st.session_state.update(reglages_optimum_keno(taille, base))


def criteres_reglages(d: dict, taille: int = 10, T: date | None = None) -> Criteres:
    """Les critères que donneraient ces réglages (clés kg_), comme si on les avait posés à l'écran : sert à compter
    les grilles restantes de chaque méthode dans les Repères du jour J."""
    from dataclasses import replace
    T = T or prochain_tirage()
    g = d.get
    parite = g("kg_parite2", INDIF)
    forme = {"parite": parite, "pairs": tuple(g("kg_pairs_plage", (4, 6))) if parite.startswith("Choisir") else (None, None),
             "consec": g("kg_consec2", "indifferent"),
             "consec_plage": tuple(g("kg_consec_plage", (1, 2))) if g("kg_consec2") == "intervalle" else (None, None),
             "bas": tuple(g("kg_bas_plage", (4, 6))) if g("kg_bas_mode2", INDIF) != INDIF else (None, None),
             "diz": tuple(g("kg_diz", (4, 6))) if g("kg_diz_mode", INDIF) == "Choisir" else (None, None),
             "somme": tuple(g("kg_somme", (240, 330))) if g("kg_somme_mode", INDIF) == "Choisir une plage" else (None, None)}
    hh = hist()
    nb = hh.avant(T)
    hc = {}
    for k in range(10, -1, -1):
        mode = g(f"kg_mode_{k}", INDIF)
        att = nb * R.probabilite(taille, k) if k <= taille else 0.0
        if mode == "Entre":
            hc[k] = (int(g(f"kg_min_{k}", 0)), int(g(f"kg_max_{k}", max(1, round(att)))))
        elif mode != INDIF:
            v = int(g(f"kg_n_{k}", round(att) if att >= 1 else 0))
            hc[k] = {"Exactement": (v, v), "Au moins": (v, None), "Au plus": (None, v)}[mode]
    passe = {"max_plage": tuple(g("kg_max_plage", (0, 7))) if g("kg_max2", INDIF) != INDIF else None,
             "deja": g("kg_deja", INDIF), "hist_criteres": hc}
    z = _zones_opt(len(hh), hh.dates[-1] if len(hh) else None, T, taille)
    delais = {}
    for k, zd in z.delais.items():
        ch = g(f"kg_opt_d{k}", "indifferent")
        p = None
        if ch == "moyenne":
            a, b = int(g(f"kg_opt_d{k}_de", zd.bas)), int(g(f"kg_opt_d{k}_a", zd.haut))
            p = (min(a, b), max(a, b))
        elif ch != "indifferent":
            p = zd.plage(ch)
        delais[k] = (ch, p)
    mois = {k: (int(g(f"kg_opt_m{k}_v", zm.limite)) if g(f"kg_opt_m{k}", INDIF) == "Au plus" else None)
            for k, zm in z.mois.items()}
    r = OK.ReglesOptimumKeno(g("kg_opt_formes", "indifferent") == "eliminer", delais, mois)
    c = criteres_depuis(forme, passe, taille, optimum=r if r.actives else None)
    return replace(c, reference=T)


def optimum_actif() -> bool:
    return st.session_state.get("kg_opt_T") is not None


def choix_base_opt(cle: str, taille: int = 10):
    ss = st.session_state
    w = f"{cle}_optbase"
    ss[w] = base_opt()

    def change():
        ss["keno_opt_base"] = ss[w]
        if optimum_actif():
            poser_optimum_keno(taille, ss[w])
    st.radio("Base de la Méthode optimum", list(BASES_OPT), key=w, format_func=BASES_OPT.get, on_change=change,
             horizontal=True, help="Moyenne des tirages (par défaut) : la Méthode optimum part de tous les filtres "
                                   "réglés sur la moyenne des vrais tirages. Indifférent : elle part d'une feuille "
                                   "vierge et n'ajoute que ses propres critères.")


def reglages_optimum(taille: int = 10) -> OK.ReglesOptimumKeno | None:
    """Lignes de la Méthode optimum : formes rares, délais de retour des groupes, limites par mois."""
    ss = st.session_state
    st.markdown("**Méthode optimum : formes rares, délais de retour des groupes, limites par mois**")
    z = zones_opt(taille)
    with st.expander("ℹ️  Comment ça marche (à lire une fois)"):
        st.markdown(AIDE_OPTIMUM_KENO)
        st.markdown(OK.AIDE_DELAI)
    c1, c2 = st.columns([2.2, 3.2])
    c1.markdown("<div style='padding-top:.45rem;font-weight:700'>Formes rares</div>", unsafe_allow_html=True)
    formes = c2.selectbox("Formes rares", ["indifferent", "eliminer"], key="kg_opt_formes",
                          format_func={"indifferent": INDIF, "eliminer": "Éliminer ces grilles"}.get,
                          label_visibility="collapsed") == "eliminer"
    st.caption(f"Pour une grille de {taille} numéros : {OK.texte_formes(taille)}. Moins de 6 % des grilles au "
               "hasard ont chacune de ces formes ; les vrais tirages en ont autant.")
    delais = {}
    if not z.delais:
        st.caption("Pas encore assez de tirages pour les délais de retour et les limites par mois.")
    for k in OK.TAILLES:
        zd = z.delais.get(k)
        if zd is None:
            continue
        if ss.get(f"kg_opt_d{k}_T") != (prochain_tirage(), taille):        # recalculé à chaque tirage
            ss[f"kg_opt_d{k}_de"], ss[f"kg_opt_d{k}_a"], ss[f"kg_opt_d{k}_T"] = zd.bas, zd.haut, (prochain_tirage(), taille)
        c1, c2, c3, c4 = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Délai moyen de retour des groupes de {k} "
                    "numéros</div>", unsafe_allow_html=True)
        choix = c2.selectbox(f"Délai {k}", OK.CHOIX_DELAI, key=f"kg_opt_d{k}", format_func=OK.NOMS_CHOIX_DELAI.get,
                             label_visibility="collapsed")
        p = None
        if choix == "moyenne":
            a = int(c3.number_input(f"De ({k})", 0, 2000, key=f"kg_opt_d{k}_de", label_visibility="collapsed"))
            b = int(c4.number_input(f"À ({k})", 0, 2000, key=f"kg_opt_d{k}_a", label_visibility="collapsed"))
            p = (min(a, b), max(a, b))
        elif choix != "indifferent":
            p = zd.plage(choix)
            c3.markdown(f"<div style='padding-top:.55rem'>{p[0]} à {p[1]} j</div>", unsafe_allow_html=True)
        delais[k] = (choix, p)
        st.caption(f"Grilles prises dans les 100 derniers vrais tirages : moyenne {zd.moyenne:.0f} j · plus court "
                   f"{zd.plus_court} · plus long {zd.plus_long} · 80 % entre {zd.bas} et {zd.haut} j · tranche la "
                   f"plus chargée {zd.tranche[0]} à {zd.tranche[1]} j. Un groupe de {k} donné sort en moyenne 1 "
                   f"tirage sur {round(1 / (__import__('math').comb(16, k) / __import__('math').comb(56, k)))}.")
    mois = {}
    for k, zm in z.mois.items():
        c1, c2, c3, _ = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Tirages à {k} bons ou plus dans un même mois "
                    "(le plus chargé)</div>", unsafe_allow_html=True)
        m = c2.selectbox(f"Mois {k}", [INDIF, "Au plus"], key=f"kg_opt_m{k}", label_visibility="collapsed")
        v = None
        if m == "Au plus":
            ss.setdefault(f"kg_opt_m{k}_v", zm.limite)
            v = int(c3.number_input(f"Au plus ({k})", 0, 31, key=f"kg_opt_m{k}_v", label_visibility="collapsed"))
        mois[k] = v
        st.caption(f"Vrais tirages : moyenne {zm.moyenne:.1f} · 80 % entre {zm.bas} et {zm.haut}. Règle de départ : "
                   f"au plus {zm.limite}.".replace(".", ",", 1))
    r = OK.ReglesOptimumKeno(formes, delais, mois)
    return r if r.actives else None


def bloc_estimation(c: Criteres, cle: str):
    """Estimation du nombre de grilles qui respectent tous les filtres (échantillon de 200 000 grilles)."""
    from math import comb
    ss = st.session_state
    marque = (repr(c), len(hist()))
    vues = ss.setdefault("kg_estimations", {})
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"**🔢 Combinaisons restantes avec ces réglages (grilles de {c.taille} numéros)**")
        if c2.button("Estimer", key=f"{cle}_estimer", width="stretch",
                     type="primary" if marque not in vues else "secondary",
                     help="Tire 200 000 grilles au hasard parmi toutes les grilles possibles et compte celles qui "
                          "respectent tous les filtres. Quelques secondes."):
            with st.spinner("Estimation sur 200 000 grilles..."):
                vues[marque] = estimer_restantes(hist(), c)
        e = vues.get(marque)
        if e is not None:
            st.markdown(f"**≈ {e.restantes:,} grilles restantes** (à ± {e.marge:,} près) sur {e.total:,} "
                        f"({100 * e.part:.2f} %).".replace(",", " ").replace(".", ","))
        else:
            st.caption(f"Clique sur « Estimer » : il existe {comb(56, c.taille):,} grilles de {c.taille} numéros. Le "
                       "Keno en a trop pour les compter une par une : on estime sur un échantillon.".replace(",", " "))
        st.caption("Chaque grille restante a exactement la même chance qu'une autre : réduire l'espace sert à choisir "
                   "une grille « dans la normale », pas à augmenter les chances.")


def boutons_keno(cle: str, taille: int = 10):
    """Les 3 boutons des réglages ; celui en service est en couleur."""
    meth = ma_methode_active()
    opt = optimum_actif() and not meth
    moy = st.session_state.get("kg_moy") is not None and not meth and not opt
    c0, c1, c4, c2, c3 = st.columns([1, 1, 1, 1, 1])
    c4.button("Méthode optimum", key=f"{cle}_opt", width="stretch", on_click=poser_optimum_keno, args=(taille,),
              type="primary" if opt else "secondary", help=AIDE_OPTIMUM_KENO)
    with c4:
        choix_base_opt(cle, taille)
    c0.button("Ma méthode", key=f"{cle}_meth", width="stretch", on_click=poser_ma_methode_keno,
              type="primary" if meth else "secondary",
              help="Remet les filtres exactement comme tu les as enregistrés avec « Enregistrer comme ma méthode ».")
    c1.button("Moyenne des tirages", key=f"{cle}_moy", width="stretch", on_click=poser_moyenne_keno, args=(taille,),
              type="primary" if moy else "secondary", help=AIDE_MOYENNE_KENO)
    c2.button("Tout sur Indifférent", key=f"{cle}_indif", width="stretch", on_click=reinitialiser_reglages,
              type="primary" if not (meth or moy or opt) else "secondary",
              help="Remet tous les filtres sur « Indifférent » (ils sont partagés avec l'autre écran).")
    c3.button("💾 Enregistrer comme ma méthode", key=f"{cle}_save", width="stretch", on_click=enregistrer_ma_methode,
              help="Garde les réglages actuels des filtres. Le bouton « Ma méthode » les remettra en un clic, "
                   "même après avoir fermé l'application.")
    nom = ("Ma méthode" if meth else "Moyenne des tirages" if moy else
           f"Méthode optimum, base {BASES_OPT[st.session_state.get('kg_opt_base', 'moyenne')].split(' (')[0]}" if opt
           else "Tout sur Indifférent")
    st.caption(f"En service : **{nom}** (le bouton en couleur)."
               + (f" Zones calculées pour des grilles de {st.session_state['kg_moy']} numéros." if moy else ""))
    if st.session_state.pop("_kg_meth_ok", False):
        st.success("C'est enregistré : « Ma méthode » remettra ces réglages en un clic.")
    if st.session_state.pop("_kg_meth_vide", False):
        st.info("Tu n'as pas encore de méthode enregistrée. Règle les filtres comme tu aimes, puis clique sur "
                "« 💾 Enregistrer comme ma méthode ». Ensuite, « Ma méthode » les remettra en un clic.")


def tableau_controle(lignes):
    st.dataframe(pd.DataFrame([{"": "✅" if l.ok else ("❌" if l.ok is False else "·"), "Critère": l.critere,
                                "Votre grille": l.valeur, "Repère (grilles au hasard)": l.repere,
                                "Votre réglage": l.reglage} for l in lignes]),
                 hide_index=True, width="stretch", height=min(36 * (len(lignes) + 1) + 12, 660),
                 column_config={"": st.column_config.TextColumn(width=30),
                                "Critère": st.column_config.TextColumn(width=280),
                                "Votre grille": st.column_config.TextColumn(width=130),
                                "Repère (grilles au hasard)": st.column_config.TextColumn(width=330),
                                "Votre réglage": st.column_config.TextColumn(width=140)})


# --- pages -------------------------------------------------------------------------

if page == "Accueil":
    U.bandeau("Keno FDJ · analyse et suivi",
              "Votre outil personnel pour explorer l'historique des tirages, analyser vos grilles et suivre vos jeux.")
    maj = st.session_state.get("maj")
    if maj is not None and maj.statut != "ok":
        (st.error if maj.statut == "erreur" else st.warning)(maj.resume().replace("\n", "  \n"))
    c1, c2 = st.columns([3, 2])
    if len(h):
        i = len(h) - 1
        with c1:
            U.afficher(U.carte(f"Dernier tirage · {date_longue(h.dates[i])}",
                               U.boules_html(h.numeros(i)) + '<div style="margin-top:10px">Multiplicateur '
                               + U.mult_html(int(h.multiplicateurs[i])) + "</div>"))
    p = prochain_tirage()
    with c2:
        U.afficher(chiffre("Prochain tirage", date_longue(p).capitalize(),
                           f"Tirage à {heure(R.brut['jeu']['heure_tirage'])} · grilles à valider avant "
                           f"{heure(R.heure_limite_jeu)}"))
        if len(h):
            etat = "à jour" if maj is None or maj.statut == "ok" else "voir le message ci-dessus"
            U.afficher(chiffre("Historique", f"{len(h)} tirages",
                               f"depuis le {h.dates[0]:%d/%m/%Y} · {etat}"))
    st.markdown("#### Accès rapide")
    raccourcis = [("🔎", "Recherche de tirages"), ("🎯", "Analyser une grille"),
                  ("🎲", "Générateur de grilles"), ("🎫", "Mes grilles jouées")]
    for col, (icone, nom) in zip(st.columns(4), raccourcis):
        col.button(f"{icone}  {nom}", key=f"go_{nom}", on_click=aller, args=(nom,), width="stretch")
    rappel_independance()

    st.markdown("#### Historique des tirages")
    c1, c2 = st.columns(2)
    if c1.button("Mettre à jour maintenant", type="primary"):
        with st.spinner("Téléchargement du fichier FDJ..."), cnx() as c:
            r = H.mettre_a_jour(c, forcer=True)
        (st.error if r.statut == "erreur" else st.success)(r.resume().replace("\n", "  \n"))
        st.cache_data.clear()
    with st.expander("Importer un fichier FDJ téléchargé à la main"):
        st.markdown(f"Fichier zip ou CSV de la page [historique Keno de la FDJ]({R.brut['historique']['page']}).")
        f = st.file_uploader("Fichier", type=["zip", "csv"])
        if f is not None and st.button("Importer ce fichier"):
            with cnx() as c:
                r = H.importer_contenu(c, f.getvalue(), f"fichier {f.name}", R)
            (st.error if r.statut == "erreur" else st.success)(r.resume().replace("\n", "  \n"))
            st.cache_data.clear()
    with st.expander("Saisir un tirage à la main"):
        jour = st.date_input("Date du tirage", date.today(), format="DD/MM/YYYY")
        nums = U.choisir_numeros("saisie_tirage", "Les 16 numéros sortis", maxi=16, mini=16, hasard=False)
        mult = st.radio("Multiplicateur", R.valeurs_multiplicateur, horizontal=True, format_func=lambda m: f"x{m}")
        if st.button("Enregistrer le tirage", disabled=len(nums) != 16):
            with cnx() as c:
                r = H.saisir_tirage(c, jour, nums, mult, R)
            (st.error if r.statut == "erreur" else st.success)(r.resume().replace("\n", "  \n"))
            st.cache_data.clear()
    with st.expander("Journal des mises à jour"):
        with cnx() as c:
            j = pd.read_sql("SELECT lance_le AS 'Date', source AS Source, nb_ajoutes AS 'Ajoutés', "
                            "statut AS Statut, message AS Message FROM imports ORDER BY id DESC LIMIT 30", c)
        st.dataframe(j, hide_index=True, width="stretch")

elif page == "Recherche de tirages":
    U.bandeau("Recherche de tirages",
              "Choisissez des numéros, une période ou un multiplicateur : retrouvez tous les tirages correspondants.")
    premier = h.dates[0] if len(h) else date(2025, 11, 3)
    dernier = h.dates[-1] if len(h) else date.today()
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        nums = U.choisir_numeros("recherche", "Numéros recherchés (cliquez pour choisir)", maxi=10, hasard=False)
    with droite:
        mode = st.radio("Les tirages doivent contenir", ["Tous les numéros choisis", "Au moins une partie"],
                        horizontal=True, disabled=len(nums) < 2)
        au_moins = None
        if mode == "Au moins une partie" and len(nums) >= 2:
            au_moins = st.slider("Nombre minimum de numéros présents", 1, len(nums), max(1, len(nums) - 1))
        periode = st.selectbox("Période", ["Tout l'historique", "30 derniers jours", "3 derniers mois",
                                           "Cette année", "Choisir les dates"])
        debut, fin = premier, dernier
        if periode == "30 derniers jours":
            debut = dernier - timedelta(days=29)
        elif periode == "3 derniers mois":
            debut = dernier - timedelta(days=91)
        elif periode == "Cette année":
            debut = max(premier, date(dernier.year, 1, 1))
        elif periode == "Choisir les dates":
            c1, c2 = st.columns(2)
            debut = c1.date_input("Du", premier, premier, dernier, format="DD/MM/YYYY")
            fin = c2.date_input("Au", dernier, premier, dernier, format="DD/MM/YYYY")
        mults = st.pills("Multiplicateur", R.valeurs_multiplicateur, selection_mode="multi",
                         format_func=lambda m: f"x{m}")
        tri = st.radio("Trier par", ["Plus récents", "Plus anciens", "Plus de numéros trouvés"], horizontal=True,
                       disabled=not nums)
    idx = A.rechercher(h, debut, fin, nums, mults or [], au_moins)
    nb_periode = len(A.rechercher(h, debut, fin))
    choisis = set(nums)
    trouves = {i: len(choisis & set(h.numeros(i))) for i in idx}
    if tri == "Plus anciens":
        ordre = idx
    elif tri == "Plus de numéros trouvés" and nums:
        ordre = sorted(idx, key=lambda i: (-trouves[i], -i))
    else:
        ordre = list(reversed(idx))

    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Tirages trouvés", str(len(idx)), f"sur {nb_periode} tirages de la période"))
    with c2:
        part = len(idx) / nb_periode if nb_periode else 0
        U.afficher(chiffre("Fréquence", pct(part), "des tirages de la période"))
    with c3:
        der = h.dates[max(idx)] if idx else None
        U.afficher(chiffre("Dernière fois", f"{der:%d/%m/%Y}" if der else "jamais",
                           f"il y a {(dernier - der).days} jour(s)" if der else ""))
    if nums and len(nums) >= 2 and au_moins is None:
        st.caption("Astuce : choisissez « Au moins une partie » pour voir aussi les tirages qui contiennent "
                   "seulement une partie de vos numéros.")
    if ordre:
        par_page = 25
        pages = (len(ordre) - 1) // par_page + 1
        num_page = (st.select_slider("Page", list(range(1, pages + 1)), 1,
                                     format_func=lambda x: f"{x} / {pages}") if pages > 1 else 1)
        morceau = ordre[(num_page - 1) * par_page: num_page * par_page]
        U.afficher("".join(ligne_tirage(h.dates[i], h.numeros(i), int(h.multiplicateurs[i]), choisis,
                                        f"{trouves[i]}/{len(nums)} trouvés" if nums else "")
                           for i in morceau))
        export = pd.DataFrame([{"Date": h.dates[i].strftime("%d/%m/%Y"),
                                "Numéros": " ".join(map(str, h.numeros(i))),
                                "Multiplicateur": int(h.multiplicateurs[i]),
                                "Numéros trouvés": trouves[i] if nums else ""} for i in ordre])
        st.download_button("Télécharger ces tirages (CSV)", export.to_csv(sep=";", index=False).encode("utf-8-sig"),
                           "recherche_tirages.csv", "text/csv")
    else:
        st.info("Aucun tirage ne correspond à ces critères.")

elif page == "Analyser une grille":
    U.bandeau("Analyser une grille",
              "Testez une grille de 4 à 10 numéros contre tous les tirages depuis le 3 novembre 2025.")
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        grille = U.choisir_numeros("analyse", "Votre grille (4 à 10 numéros)", maxi=10, mini=4)
    with droite:
        mise = st.selectbox("Mise par tirage (hors option)", R.mises, format_func=euros)
        st.caption("Le résultat se met à jour dès que la grille compte au moins 4 numéros.")
    boutons_keno("ag", len(grille) if grille and len(grille) >= 4 else 10)
    zone_verdict = st.container()
    taille = len(grille) if grille else 10
    zones = {}
    for cle_, titre_, fonction_ in (("forme", "1. Forme de la grille", reglages_forme),
                                     ("passe", "2. Passé de la grille (tous les tirages depuis le 3/11/2025)",
                                      lambda: {**reglages_passe(h, taille), "opt": reglages_optimum(taille)})):
        with st.container(key=f"carte_ag_{cle_}"):
            st.markdown(f"#### {titre_}")
            zone_tab = st.container()
            with st.expander("⚙️  Régler ce bloc (mêmes réglages que le générateur)"):
                zones[cle_] = (zone_tab, fonction_())
    if not grille:
        with zone_verdict:
            st.info("Choisissez votre grille : chaque carte ci-dessous la décrira critère par critère. "
                    "Les réglages de chaque carte sont facultatifs (tout est sur « Indifférent » au départ).")
    else:
        c = criteres_depuis(zones["forme"][1], zones["passe"][1], taille, optimum=zones["passe"][1]["opt"])
        controle = controler_grille(h, c, grille)
        actifs = [l for l in controle if l.ok is not None]
        rates = [l for l in actifs if l.ok is False]
        with zone_verdict:
            if not actifs:
                st.info("Aucun critère réglé (tout est sur « Indifférent ») : les cartes ci-dessous décrivent votre "
                        "grille pour information. Réglez-les avec « ⚙️ Régler ce bloc » pour qu'ils comptent "
                        "dans le verdict.")
            else:
                cls, titre_v = ("ok", "✅  Grille conforme à vos critères") if not rates else \
                    ("ko", "⛔  Grille non conforme à vos critères")
                detail = (f"{len(actifs) - len(rates)} critère(s) respecté(s) sur {len(actifs)}"
                          + (" · non respectés : " + " ; ".join(l.critere for l in rates) if rates else "")
                          + " (les critères sur « Indifférent » ne comptent pas)")
                U.afficher(f'<div class="verdict {cls}"><h2>{titre_v}</h2><p>{detail}</p></div>')
        for cle_, (zone_tab, _) in zones.items():
            with zone_tab:
                tableau_controle([l for l in controle if l.theme == cle_])
        st.caption("✅ respecté · ❌ non respecté · « · » critère sur Indifférent, affiché pour information. "
                   "Le repère indique ce que donnent des grilles de même taille prises au hasard.")
        afficher_analyse(analyser_grille(h, grille, R, mise), "ag")
        rappel_independance()

elif page == "Analyser un tirage passé":
    U.bandeau("Analyser un tirage passé",
              "Les 8 008 grilles de 10 numéros qui auraient gagné le jackpot ce jour-là, et ce qu'elles avaient "
              "fait avant (uniquement avec les tirages précédents).")
    jour = st.selectbox("Tirage", list(reversed(h.dates)), format_func=lambda d: date_longue(d).capitalize())
    if jour:
        with st.spinner("Calcul des 8 008 combinaisons..."):
            r = E.analyser_tirage_passe(h, jour, R)
        i = h.indice(jour)
        U.afficher(U.carte(f"Tirage du {date_longue(jour)}",
                           U.boules_html(r.numeros) + '<div style="margin-top:10px">Multiplicateur '
                           + U.mult_html(int(h.multiplicateurs[i])) + "</div>"))
        s = r.resume()
        if not s["nb_tirages_avant"]:
            st.info("Premier tirage de la formule : aucun historique avant ce jour.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                U.afficher(chiffre("Tirages précédents", str(s["nb_tirages_avant"])))
            with c2:
                U.afficher(chiffre("Jamais plus de 7 bons numéros avant",
                                   pct(s["part_jamais_plus_de_7"]),
                                   f"grilles au hasard : {pct(s['part_jamais_plus_de_7_hasard'])}"))
            with c3:
                U.afficher(chiffre("Déjà sorties en entier avant", str(s["deja_sorties_avant"])))
            st.markdown("##### Leur meilleur score avant ce jour, comparé à des grilles au hasard")
            comp = pd.DataFrame({
                "Meilleur score avant": [f"{m} bons" for m in range(11)],
                "Grilles gagnantes": [pct(s["max_gagnantes"][m]) for m in range(11)],
                "Grilles au hasard": [pct(s["max_hasard"][m]) for m in range(11)],
                "Nb moyen de tirages à ce score : gagnantes": s["moyenne_gagnantes"].round(2),
                "Nb moyen de tirages à ce score : hasard": s["moyenne_hasard"].round(2),
            })
            st.dataframe(comp, hide_index=True, width="stretch")
            st.caption("Le « meilleur score » d'une grille est le plus grand nombre de bons numéros qu'elle a eu sur "
                       "un tirage précédent. Si les colonnes « gagnantes » et « hasard » se ressemblent, rien ne "
                       "distinguait les grilles gagnantes avant leur jackpot.")
        st.markdown("##### Les 8 008 combinaisons")
        df = pd.DataFrame(r.comptes[:, ::-1], columns=[f"{k} bons" for k in range(10, -1, -1)])
        df.insert(0, "Combinaison", [" ".join(map(str, c)) for c in r.combinaisons])
        df.insert(1, "Meilleur score avant", r.maxi)
        df["Gains sans mult."] = r.gain_sans
        df["Gains avec mult."] = r.gain_avec
        st.dataframe(df, hide_index=True, width="stretch", height=380)
        with st.expander("Voir le détail d'une combinaison", expanded=False):
            g = U.choisir_numeros(f"atp_{jour.isoformat()}", "Choisissez 10 des 16 numéros du tirage", maxi=10,
                                  mini=10, options=r.numeros)
            if len(g) == 10:
                afficher_analyse(analyser_grille(h.tranche(0, i), g, R), "atp")

elif page == "Étude des comportements":
    U.bandeau("Étude des comportements",
              "Les grilles qui ont gagné le jackpot avaient-elles quelque chose de particulier avant de gagner ?")
    with st.spinner("Calcul de l'étude (quelques secondes la première fois)..."):
        e = etude(f"{len(h)}-{h.dates[-1]}")
    nb_g = len(e.dates) * e.nb_gagnantes
    U.afficher(U.carte("Comment lire cette page", (
        "<p>À chaque tirage, 16 numéros sortent. Avec ces 16 numéros, on peut former <b>8 008 grilles de 10 "
        f"numéros</b> : chacune aurait gagné le jackpot ce jour-là. Sur {len(e.dates)} tirages, cela fait "
        f"<b>{nb_g:,} « grilles gagnantes »</b>.".replace(",", " ")
        + "</p><p>Pour chacune, on regarde ce qu'elle avait fait <b>avant</b> son jackpot (avec les tirages "
          "précédents uniquement), et on compare avec des grilles prises <b>au hasard</b>, regardées sur les mêmes "
          "tirages.</p><p>Si les deux pourcentages sont proches, les grilles gagnantes n'avaient rien de "
          "spécial : le critère ne permet pas de les repérer à l'avance.</p>")))

    st.markdown("#### Tester une régularité")
    criteres = {"max_au_plus": "N'avaient jamais eu plus de … bons numéros",
                "exactement": "Avaient eu exactement N fois k bons numéros",
                "au_moins": "Avaient eu au moins N fois k bons numéros",
                "au_plus": "Avaient eu au plus N fois k bons numéros"}
    c1, c2, c3 = st.columns([2, 1, 1])
    critere = c1.selectbox("Critère", list(criteres), format_func=criteres.get)
    if critere == "max_au_plus":
        k = 0
        n = c2.selectbox("Bons numéros", list(range(10, -1, -1)), index=3)
    else:
        k = c2.selectbox("k (bons numéros)", list(range(10, -1, -1)), index=4)
        n = c3.number_input("N (nombre de fois)", 0, 400, 1)
    res = e.comparer(critere, k, int(n))
    if critere == "max_au_plus":
        phrase = f"n'avaient jamais eu plus de {n} bons numéros avant leur jackpot"
    else:
        mot = {"exactement": "exactement", "au_moins": "au moins", "au_plus": "au plus"}[critere]
        phrase = f"avaient eu {mot} {n} fois {k} bons numéros avant leur jackpot"
    c1, c2 = st.columns(2)
    with c1:
        U.afficher(chiffre("Grilles gagnantes", pct(res["part_gagnantes"]),
                           f"{res['nombre_gagnantes']:,} sur {res['total_gagnantes']:,} {phrase}".replace(",", " ")))
    with c2:
        U.afficher(chiffre("Grilles au hasard", pct(res["part_hasard"]), f"mêmes tirages, même critère"))
    g1000, h1000 = round(1000 * res["part_gagnantes"]), round(1000 * res["part_hasard"])
    texte = (f"Sur 1 000 grilles qui ont gagné le jackpot, environ **{g1000}** {phrase}. "
             f"Sur 1 000 grilles prises au hasard, environ **{h1000}**. ")
    if res["p_valeur"] >= 0.05:
        st.success(texte + "La différence est trop faible pour être autre chose que le hasard : "
                           "ce critère ne distingue pas les grilles gagnantes.")
    else:
        st.warning(texte + "La différence est plus grande que ce que le hasard donne d'habitude, mais en essayant "
                           "beaucoup de critères, il arrive qu'un sur vingt donne ce résultat par chance. "
                           "À vérifier sur les prochains tirages.")
    with st.expander("Pourquoi le pourcentage monte quand on augmente le nombre de bons numéros ?"):
        st.markdown("« Jamais plus de 8 » contient aussi toutes les grilles qui n'ont jamais dépassé 7, plus celles "
                    "qui sont montées à 8. Le pourcentage ne peut donc que monter. Et comme avoir 9 ou 10 bons "
                    "numéros est très rare, presque toutes les grilles (gagnantes ou non) n'y sont jamais arrivées : "
                    "on approche 100 %. Ce qui compte, c'est l'écart avec les grilles au hasard.")
    with st.expander("Détail statistique"):
        st.write(f"Écart : {100 * res['ecart']:+.2f} points · p-valeur {res['p_valeur']:.3f} "
                 f"(au-dessus de 0,05, l'écart s'explique par le hasard) · {res['nb_tirages']} tirages étudiés.")

    st.markdown("#### Nombre moyen de tirages à 0..10 bons numéros avant le jackpot")
    gm, hm = e.moyennes()
    st.dataframe(pd.DataFrame({"Bons numéros": list(range(11)), "Grilles gagnantes": gm.round(3),
                               "Grilles au hasard": hm.round(3)}), hide_index=True, width="stretch")
    st.markdown("#### Les tirages ressemblent-ils à du hasard ?")
    lignes = structure_vs_hasard(f"{len(h)}-{h.dates[-1]}")
    st.dataframe(pd.DataFrame([{
        "Caractéristique (16 numéros)": NOMS_STRUCTURE[l["caracteristique"]],
        "Moyenne observée": round(l["moyenne_observee"], 2),
        "Moyenne attendue au hasard": round(l["moyenne_hasard"], 2),
        "Plage normale (95 %)": f"{l['plage_hasard_95'][0]:.2f} – {l['plage_hasard_95'][1]:.2f}",
        "Conclusion": l["conclusion"]} for l in lignes]), hide_index=True, width="stretch")
    choix = st.selectbox("Répartition observée", [l["caracteristique"] for l in lignes],
                         format_func=NOMS_STRUCTURE.get)
    rep = next(l for l in lignes if l["caracteristique"] == choix)["repartition_observee"]
    st.bar_chart(pd.Series(rep, name="Tirages"), color=U.BLEU)

elif page == "Repères du jour J":
    U.bandeau("Repères du jour J", "Pour la date choisie, chaque critère d'une grille de 10 numéros calculé sur les "
                                   "vrais tirages publiés avant elle, sans saisir de grille. Ces repères décrivent le "
                                   "passé ; ils ne prédisent pas le tirage.")
    prochain = prochain_tirage()
    st.session_state.setdefault("kj_T", prochain)
    T = st.date_input("Tirage visé (jour J)", min_value=h.dates[1] if len(h) > 1 else None, format="DD/MM/YYYY",
                      key="kj_T", help="Seuls les tirages publiés avant cette date comptent.")
    with st.spinner("Calcul des repères..."):
        rj = _reperes_keno(len(h), h.dates[-1] if len(h) else None, T)
        zo = _zones_opt(len(h), h.dates[-1] if len(h) else None, T, 10)
    if not rj.tirages:
        st.info("Pas encore assez de tirages avant cette date.")
    else:
        st.caption(f"Tirage du {date_longue(T)} : {rj.nb_tirages} tirages publiés avant cette date. Pour chacun, des "
                   "grilles de 10 numéros prises parmi ses 16 numéros (des grilles qui auraient fait 10 bons numéros) "
                   "sont mesurées comme une grille jouée ce jour-là.")
        ind = "aucune contrainte"
        reg_moy = RJ.reglages_generateur(rj)
        lignes = []
        for k_, lib in RJ.CRITERES.items():
            z, zh = rj.tirages[k_], rj.hasard[k_]
            zone = f"entre {z.bas} et {z.haut}"
            if k_.startswith("k") and reg_moy.get(f"kg_mode_{k_[1:]}") == "Exactement":
                zone = "exactement 0"
            opt_m, opt_i = zone, ind
            if k_ == "max":
                lo, hi = reg_moy.get("kg_max_plage", (0, 10))
                hi = min(int(hi), zo.rejet - 1)
                opt_m = f"entre {min(int(lo), hi)} et {hi} (rejet à {zo.rejet} bons ou plus)"
                opt_i = f"au plus {zo.rejet - 1} (rejet à {zo.rejet} bons ou plus)"
            lignes.append({"Critère": lib, "Moyenne des vrais tirages": f"{z.moyenne:.1f}".replace(".", ","),
                           "Moyenne des tirages (80 %)": zone,
                           "Grilles au hasard (80 %)": f"entre {zh.bas} et {zh.haut}",
                           "Méthode optimum, base Moyenne": opt_m, "Méthode optimum, base Indifférent": opt_i,
                           "Indifférent": ind})
        sf = OK.seuils_formes(10)
        for n_ in ("suite", "dizaine", "finale"):
            el = f"éliminé d'office à {sf[n_]} ou plus"
            lignes.append({"Critère": f"Forme rare : {OK.NOMS_FORMES[n_]}", "Moyenne des vrais tirages": "",
                           "Moyenne des tirages (80 %)": "pas utilisé",
                           "Grilles au hasard (80 %)": f"moins de 6 % ont {sf[n_]} ou plus",
                           "Méthode optimum, base Moyenne": el, "Méthode optimum, base Indifférent": el,
                           "Indifférent": ind})
        for k_, zd in zo.delais.items():
            tr = f"entre {zd.tranche[0]} et {zd.tranche[1]} (tranche la plus chargée)"
            lignes.append({"Critère": f"Délai moyen de retour des groupes de {k_} numéros (jours)",
                           "Moyenne des vrais tirages": f"{zd.moyenne:.0f}", "Moyenne des tirages (80 %)": "pas utilisé",
                           "Grilles au hasard (80 %)": f"entre {zd.bas} et {zd.haut}",
                           "Méthode optimum, base Moyenne": tr, "Méthode optimum, base Indifférent": tr,
                           "Indifférent": ind})
        for k_, zm in zo.mois.items():
            lignes.append({"Critère": f"Tirages à {k_} bons ou plus dans un même mois (le plus chargé)",
                           "Moyenne des vrais tirages": f"{zm.moyenne:.1f}".replace(".", ","),
                           "Moyenne des tirages (80 %)": "pas utilisé",
                           "Grilles au hasard (80 %)": f"entre {zm.bas} et {zm.haut}",
                           "Méthode optimum, base Moyenne": f"au plus {zm.limite}",
                           "Méthode optimum, base Indifférent": f"au plus {zm.limite}", "Indifférent": ind})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        st.caption("Moyenne des tirages : la zone où tombent 80 % des grilles prises dans les vrais tirages. Grilles "
                   "au hasard : la même zone pour des grilles quelconques ; quand les deux se ressemblent, le critère "
                   "ne distingue pas les grilles gagnantes des autres. Méthode optimum : rejet des très hauts scores, "
                   "formes rares éliminées, délais de retour des groupes de 4, 3 et 2 numéros sur leur tranche la plus "
                   "chargée et limites par mois (zones des 100 derniers tirages, grilles au hasard prises dans chaque "
                   "tirage). « Ma méthode » n'a pas de colonne : ce sont les réglages que tu as enregistrés.")

        # combinaisons restantes de chaque méthode (réglages de départ)
        st.markdown("##### Combinaisons restantes pour chaque méthode (grilles de 10 numéros, réglages de départ)")
        mm = lire_ma_methode()
        methodes = {"Tout sur Indifférent": {}, "Moyenne des tirages": {**reg_moy, "kg_moy": 10}}
        if mm:
            methodes["Ma méthode (tes réglages enregistrés)"] = {k: tuple(v) if isinstance(v, list) else v
                                                                  for k, v in mm.items()}
        methodes["Méthode optimum, base Moyenne"] = reglages_optimum_keno(10, "moyenne", T)
        methodes["Méthode optimum, base Indifférent"] = reglages_optimum_keno(10, "indifferent", T)
        marque_j = ("kj", T, len(h), repr(mm))
        vues_j = st.session_state.setdefault("kj_restantes", {})
        if st.button("Estimer pour chaque méthode", key="kj_compter",
                     type="secondary" if marque_j in vues_j else "primary",
                     help="Pour chaque méthode, tire 200 000 grilles au hasard parmi les 35 607 051 480 possibles et "
                          "compte celles qui respectent tous ses filtres. Une à deux secondes par méthode."):
            barre = st.progress(0.0, "Estimation...")
            res = {}
            for i, (nom_m, d_) in enumerate(methodes.items()):
                barre.progress(i / len(methodes), f"Estimation : {nom_m}...")
                res[nom_m] = estimer_restantes(h, criteres_reglages(d_, 10, T))
            barre.empty()
            vues_j[marque_j] = res
        if marque_j in vues_j:
            st.dataframe(pd.DataFrame([{"Méthode": nom_m, "Grilles restantes (estimation)": f"≈ {e.restantes:,}".replace(",", " "),
                                        "À ± près": f"{e.marge:,}".replace(",", " "),
                                        "Part des 35 607 051 480": f"{100 * e.part:.2f} %".replace(".", ",")}
                                       for nom_m, e in vues_j[marque_j].items()]), hide_index=True, width="stretch")
        if not mm:
            st.caption("« Ma méthode » n'apparaît pas : tu n'as pas encore enregistré de réglages.")
        st.caption("Chaque grille restante a exactement la même chance qu'une autre : réduire l'espace sert à choisir "
                   "une grille « dans la normale », pas à augmenter les chances.")

        def envoyer_keno(methode: str):
            if methode == "optimum":
                poser_optimum_keno(10)
            elif methode == "ma_methode":
                poser_ma_methode_keno()
            else:
                reinitialiser_reglages()
                st.session_state.update(RJ.reglages_generateur(rj))
                st.session_state["kg_moy"] = 10
            st.session_state.page = "Générateur de grilles"
        ok_ = T == prochain
        c1, c2, c3 = st.columns(3)
        c1.button("Envoyer au générateur", key="kj_go", type="primary", disabled=not ok_, width="stretch",
                  on_click=envoyer_keno, args=("moyenne",),
                  help="Ouvre le générateur avec chaque filtre réglé sur la moyenne des vrais tirages. Tu peux "
                       "ensuite tout ajuster.")
        c2.button("Envoyer avec Ma méthode", key="kj_go_m", disabled=not ok_ or not mm, width="stretch",
                  on_click=envoyer_keno, args=("ma_methode",),
                  help="Ouvre le générateur avec les réglages que tu as enregistrés comme « Ma méthode ».")
        c3.button("Envoyer avec la Méthode optimum", key="kj_go_o", disabled=not ok_, width="stretch",
                  on_click=envoyer_keno, args=("optimum",), help=AIDE_OPTIMUM_KENO)
        with c3:
            choix_base_opt("kj", 10)
        if not ok_:
            st.caption(f"Le générateur prépare toujours le prochain tirage (le {prochain:%d/%m/%Y}). Pour envoyer "
                       "les repères, choisis cette date.")

elif page == "Générateur de grilles":
    U.bandeau("Générateur de grilles",
              f"Grilles de 10 numéros pour le tirage du {prochain_tirage():%d/%m/%Y} "
              f"(à valider avant {heure(R.heure_limite_jeu)}). Tous les filtres sont sur « Indifférent » au départ.")
    nombre = st.number_input("Nombre de grilles à générer", 1, 20, 2)
    boutons_keno("kgb", 10)

    with st.container(key="carte_forme"):
        st.markdown("#### 1. Forme de la grille")
        forme = reglages_forme()

    with st.container(key="carte_passe"):
        st.markdown("#### 2. Passé de la grille (tous les tirages depuis le 3/11/2025)")
        passe = reglages_passe(h)
        ropt = reglages_optimum(10)

    with st.container(key="carte_numeros"):
        st.markdown("#### 3. Numéros imposés ou exclus")
        t1, t2 = st.tabs(["Numéros à imposer", "Numéros à exclure"])
        with t1:
            imposes = U.choisir_numeros("imposes", "Numéros qui doivent être dans chaque grille", maxi=10,
                                        hasard=False)
        with t2:
            exclus = U.choisir_numeros("exclus", "Numéros interdits", maxi=46, rouge=True, hasard=False)

    c_crit = criteres_depuis(forme, passe, 10, exclus, imposes, ropt)
    bloc_estimation(c_crit, "kgb")
    if st.button("🎲  Générer les grilles", type="primary"):
        c = c_crit
        with st.spinner("Recherche de grilles respectant tous les filtres..."):
            st.session_state.generees = generer(h, c, int(nombre))
        with st.spinner("Vérification des filtres sur les tirages passés..."):
            st.session_state.avis = evaluer_filtres(h, c)
    res = st.session_state.get("generees")
    if res:
        if res.message:
            st.error(res.message)
        avis = st.session_state.get("avis")
        if avis is None:
            st.info("Aucun filtre choisi : les grilles sont tirées au hasard, comme un « Flash ». "
                    "C'est aussi bien qu'une autre grille : toutes ont les mêmes chances.")
        else:
            txt = (f"**Avis de l'étude sur vos filtres** · Sur {avis['nb_tirages']} tirages passés, "
                   f"{pct(avis['part_gagnantes'])} des grilles qui ont gagné le jackpot respectaient tous vos filtres, "
                   f"contre {pct(avis['part_hasard'])} des grilles prises au hasard. Conclusion : {avis['conclusion']}.")
            (st.success if avis["p_valeur"] >= 0.05 else st.warning)(txt)
        for n_g, g in enumerate(res.grilles, 1):
            s = A.structure(g)
            with st.container(key=f"carte_grille_{n_g}"):
                st.markdown(f"#### Grille {n_g}")
                U.afficher(U.boules_html(g))
                st.caption(f"{s['pairs']} pairs · {s['bas']} bas · {s['dizaines']} dizaines · "
                           f"{s['consecutifs']} paire(s) qui se suivent · somme {s['somme']}")
                if st.button("Enregistrer comme grille jouée (1 € + Multiplicateur)", key=f"jouer{n_g}"):
                    with cnx() as cc:
                        alertes = S.alertes_budget(cc, R, prochain_tirage(), R.cout(1, True))
                        S.ajouter_grille(cc, R, prochain_tirage(), g, 1, True,
                                         note=B.note_generateur("filtres du générateur Keno"))
                    st.success(f"Grille enregistrée pour le tirage du {prochain_tirage():%d/%m/%Y}.")
                    for a_ in alertes:
                        st.warning(a_)
                with st.expander("Analyse complète de cette grille"):
                    afficher_analyse(analyser_grille(h, g, R), f"gen{n_g}")
        rappel_independance()

elif page == "Mes grilles jouées":
    U.bandeau("Mes grilles jouées", "Enregistrez vos grilles : les gains sont calculés tout seuls dès que le "
                                    "tirage est connu.")
    with cnx() as c:
        liste = S.grilles(c, R)
        budget = S.lire_budget(c, R)
    with st.expander("➕  Ajouter une grille", expanded=not liste):
        gauche, droite = st.columns([3, 2], gap="large")
        with gauche:
            nums = U.choisir_numeros("jouee", "Numéros joués (4 à 10)", maxi=10, mini=4)
        with droite:
            jour = st.date_input("Date du tirage", prochain_tirage(), format="DD/MM/YYYY")
            mise = st.selectbox("Mise", R.mises, format_func=euros)
            option = st.checkbox("Option Multiplicateur", value=True)
            st.caption(f"Coût : {euros(R.cout(mise, option))}")
            if st.button("Enregistrer la grille", type="primary", disabled=not nums):
                try:
                    with cnx() as c:
                        alertes = S.alertes_budget(c, R, jour, R.cout(mise, option))
                        S.ajouter_grille(c, R, jour, nums, mise, option)
                    U.vider("jouee")
                    for a_ in alertes:
                        st.warning(a_)
                    st.success("Grille enregistrée.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))
    if liste:
        t = S.bilan(liste)[0]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            U.afficher(chiffre("Grilles jouées", str(t["grilles"]), f"{t['en_attente']} en attente du tirage"))
        with c2:
            U.afficher(chiffre("Total joué", euros(t["investi"])))
        with c3:
            U.afficher(chiffre("Total gagné", euros(t["gagne"])))
        with c4:
            U.afficher(chiffre("Solde", euros(t["solde"]), "", couleur_solde(t["solde"])))
        par = st.radio("Bilan", ["Par mois", "Par jour"], horizontal=True)
        b = S.bilan(liste, {"Par mois": "mois", "Par jour": "jour"}[par])
        st.dataframe(pd.DataFrame([{"Période": x["periode"], "Grilles": x["grilles"], "Joué": x["investi"],
                                    "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]}
                                   for x in b]), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f €")
                                    for k in ("Joué", "Gagné", "Solde")})
        st.markdown("#### Détail")
        for g in liste:
            etat = (f"{g.bons} bon(s) · x{g.multiplicateur} · gain <b>{euros(g.gain)}</b>" if g.resultat_connu
                    else "en attente du tirage")
            c1, c2 = st.columns([8, 1])
            gagne = bool(g.resultat_connu and (g.gain or 0) > 0)
            c1.markdown(f'<div class="{U.classe_resultat(g.resultat_connu, gagne)}"><div class="date">'
                        f'{g.date_tirage:%d/%m/%Y}<small>'
                        f'{euros(g.mise)}{" + Multiplicateur" if g.option_multiplicateur else ""}</small></div>'
                        f'{U.boules_html(g.numeros, g.trouves or [], style="", petite=True)}'
                        f'<span class="score">{U.marque_resultat(g.resultat_connu, gagne)}{etat}</span></div>',
                        unsafe_allow_html=True)
            if c2.button("Supprimer", key=f"suppr{g.id}"):
                with cnx() as c:
                    S.supprimer_grille(c, g.id)
                st.rerun()
    else:
        st.caption("Aucune grille enregistrée.")
    st.markdown("#### Tous les jeux")
    try:
        from eurodreams import suivi as SED
        from eurodreams.config import charger_regles as charger_regles_ed
        from eurodreams.moteur import charger_historique as charger_historique_ed
        from eurodreams.db import connecter as connecter_ed
        with connecter_ed() as c:      # même base, tables EuroDreams créées si besoin
            r_ed = charger_regles_ed()
            tous = SED.bilan_tous_jeux(c, R, r_ed, charger_historique_ed(c))
        st.dataframe(pd.DataFrame([{"Jeu": x["jeu"], "Grilles vérifiées": x["grilles"], "Joué": x["investi"],
                                    "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]}
                                   for x in tous]), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f €")
                                    for k in ("Joué", "Gagné", "Solde")})
    except Exception as err:      # le Keno doit rester utilisable même si une autre rubrique a un souci
        st.caption(f"Bilan commun indisponible : {err}")
    st.markdown("#### Budget (commun au Keno, à EuroDreams, à EuroMillions et au Loto)")
    with st.container(key="carte_budget"):
        c1, c2, c3 = st.columns([2, 2, 1])
        bj = c1.number_input("Maximum par jour (0 = aucun)", 0.0, 10000.0, float(budget["max_par_jour"] or 0), 1.0)
        bm = c2.number_input("Maximum par mois (0 = aucun)", 0.0, 100000.0, float(budget["max_par_mois"] or 0), 5.0)
        c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if c3.button("Enregistrer", key="budget_ok", width="stretch"):
            with cnx() as c:
                S.fixer_budget(c, bj or None, bm or None)
            st.success("Budget enregistré.")
    with cnx() as c:
        for a_ in S.alertes_budget(c, R, prochain_tirage()):
            st.warning(a_)

elif page == "Bilan":
    B.page_bilan("Keno", "ke")

elif page == "Statistiques":
    U.bandeau("Statistiques", "Fréquences, retards, paires et multiplicateurs sur tout l'historique.")
    f, e_ = A.frequences(h), A.ecarts(h)
    t1, t2, t3, t4 = st.tabs(["Fréquences et retards", "Paires", "Multiplicateurs", "Répartition d'une grille"])
    with t1:
        st.markdown("##### Nombre de sorties de chaque numéro")
        st.bar_chart(pd.DataFrame({"Numéro": list(f), "Sorties": list(f.values())}), x="Numéro", y="Sorties",
                     color=U.BLEU)
        plus = sorted(f, key=lambda n: -f[n])[:10]
        moins = sorted(f, key=lambda n: f[n])[:10]
        retard = sorted(e_, key=lambda n: -(e_[n] or 0))[:10]
        c1, c2, c3 = st.columns(3)
        with c1:
            U.afficher(U.carte("Les plus sortis", U.boules_html(plus, petite=True)))
        with c2:
            U.afficher(U.carte("Les moins sortis", U.boules_html(moins, style="", petite=True)))
        with c3:
            U.afficher(U.carte("Les plus en retard", U.boules_html(retard, style="", petite=True)))
        st.caption("Ces écarts entre numéros sont normaux avec le hasard : un numéro « en retard » n'a pas plus de "
                   "chances de sortir au prochain tirage.")
        df = pd.DataFrame({"Numéro": list(f), "Sorties": list(f.values()),
                           "Tirages depuis la dernière sortie": [e_[n] for n in f]})
        st.dataframe(df, hide_index=True, width="stretch", height=300)
    with t2:
        st.dataframe(pd.DataFrame(A.paires_frequentes(h, 20), columns=["Numéro", "Avec le numéro",
                                                                       "Tirages ensemble"]),
                     hide_index=True, width="stretch")
    with t3:
        d = A.distribution_multiplicateurs(h)
        cols = st.columns(len(d))
        for col, (k, v) in zip(cols, d.items()):
            with col:
                U.afficher(chiffre(f"Multiplicateur x{k}", f"{v} tirages",
                                   f"{pct(v / len(h))} observé · {pct(R.probas_multiplicateur[k])} officiel"))
    with t4:
        g = U.choisir_numeros("stat", "Votre grille (4 à 10 numéros)", maxi=10, mini=4)
        if g:
            a = analyser_grille(h, g, R)
            st.bar_chart(pd.DataFrame({"Bons numéros": list(range(len(g) + 1)),
                                       "Tirages": [a.nombre(k) for k in range(len(g) + 1)]}),
                         x="Bons numéros", y="Tirages", color=U.ORANGE)

elif page == "Combinaisons répétées":
    U.bandeau("Combinaisons répétées", "Les grilles de 10 numéros sorties en entier dans au moins deux tirages.")
    rep = A.combinaisons_repetees(h)
    trois = sum(1 for r in rep if len(r.dates) >= 3)
    c1, c2 = st.columns(2)
    with c1:
        U.afficher(chiffre("Combinaisons sorties au moins 2 fois", str(len(rep))))
    with c2:
        U.afficher(chiffre("Dont au moins 3 fois", str(trois)))
    U.afficher("".join(
        f'<div class="tirage">{U.boules_html(r.numeros, petite=True)}<span class="score">{len(r.dates)} fois</span>'
        f'<div class="legende" style="width:100%">{", ".join(d.strftime("%d/%m/%Y") for d in r.dates)}</div></div>'
        for r in rep[:200]))

elif page == "Règles et avertissements":
    U.bandeau("Règles et avertissements", "Règles du Keno FDJ vérifiées dans le règlement officiel.")
    for a_ in S.AVERTISSEMENTS:
        st.info(a_)
    st.caption(S.AIDE)
    st.markdown("#### Tableau des gains pour 1 € (règlement FDJ)")
    lignes = []
    for coches in sorted(R.formules, reverse=True):
        for k, v in sorted(R.table_gains(coches).items(), reverse=True):
            lignes.append({"Numéros cochés": coches, "Bons numéros": k, "Gain": v,
                           "1 chance sur": f"{1 / R.probabilite(coches, k):,.0f}".replace(",", " ")})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch",
                 column_config={"Gain": st.column_config.NumberColumn(format="%.0f €")})
    st.markdown(
        "- Mises : 1, 2, 3, 5 ou 10 € ; les gains sont proportionnels à la mise.\n"
        "- Multiplicateur x2, x3 ou x5 tiré à chaque tirage ; l'option coûte autant que la mise "
        "et s'applique à tous les gains (y compris 0 bon numéro).\n"
        "- 10/10 : gain cash ou rente de 10 000 € par an à vie pour 1 €.\n"
        "- Ces règles sont dans `config/regles.yaml` et peuvent être modifiées si la FDJ les change.")

FICHIERS = [
    (r"data/261201_POPC_lamelle/Beads/FOV1_HIGH.tif", r"data/261201_POPC_lamelle/Beads/FOV1_HIGH.PT/locPALMTracer.txt"),
    (r"data/261201_POPC_lamelle/Beads/FOV1_LOW.tif",  r"data/261201_POPC_lamelle/Beads/FOV1_LOW.PT/locPALMTracer.txt"),
]

ROI = 32               # côté (px) du carré effacé autour de chaque autre point
PROTECT = 32           # côté (px) de la zone jamais modifiée autour du point scanné
NCOL = 21              # nombre de pas par ligne du scan
REMPLISSAGE = "bruit"  # "moyenne" = moyenne du fond ; "bruit" = moyenne + bruit de même écart-type
FIGURE_CONTROLE = False  # True pour écrire aussi le .png de contrôle

# Réglages avancés (normalement inutile d'y toucher)
DEPART = None          # (x, y) du point scanné en frame 1 ; None = automatique (coin bas-gauche)
SEUIL_CARTE = 3.0      # bille non détectée dans une frame : effacée si signal > SEUIL_CARTE sigma (0 = toujours)
MIN_DETS = 2           # nb mini de détections pour qu'une bille entre dans la carte
# =============================================================================
# Sortie : <pile>_MIP.tif = projection d'intensité maximale de la pile nettoyée
# (la pile nettoyée n'est plus écrite ni gardée en mémoire).

import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# ----------------------------------------------------------------------------
# Lecture du fichier PALMTracer
# ----------------------------------------------------------------------------
def lire_palmtracer(path):
    with open(path) as f:
        h1 = f.readline().rstrip("\n").split("\t")
        h2 = f.readline().rstrip("\n").split("\t")
    meta = dict(zip(h1, h2))
    df = pd.read_csv(path, sep="\t", skiprows=2)
    df = df.rename(columns={"CentroidX(px)": "x", "CentroidY(px)": "y",
                            "Integrated_Intensity": "I", "Plane": "plane"})
    W, H, N = int(meta["Width"]), int(meta["Height"]), int(meta["nb_Planes"])
    return meta, df, W, H, N


# ----------------------------------------------------------------------------
# Décalage global entre deux frames consécutives (vote sur toutes les paires)
# ----------------------------------------------------------------------------
def decalage_vote(a, b, r=1.5):
    if len(a) == 0 or len(b) == 0:
        return np.array([np.nan, np.nan]), 0
    d = (b[None, :, :] - a[:, None, :]).reshape(-1, 2)
    # nombre de voisins de chaque vecteur, compté en un seul appel (au lieu d'une boucle Python)
    cnt = cKDTree(d).query_ball_point(d, r, return_length=True, workers=-1)
    best = d[cnt == cnt.max()]
    return np.median(best, 0), int(cnt.max())


# ----------------------------------------------------------------------------
# Regroupement de points proches
# ----------------------------------------------------------------------------
def moyennes_groupes(S, lab, n):
    """Position moyenne de chaque groupe, sans boucle sur les groupes."""
    cnt = np.bincount(lab, minlength=n)
    return (np.column_stack([np.bincount(lab, S[:, 0], n), np.bincount(lab, S[:, 1], n)])
            / np.maximum(cnt, 1)[:, None])


def grouper(S, ordre, r):
    """Regroupe les points à moins de r px, en partant des points pris dans l'ordre `ordre`."""
    tree = cKDTree(S)
    lab = -np.ones(len(S), int)
    n = 0
    for i in ordre:
        if lab[i] >= 0:
            continue
        nb = [j for j in tree.query_ball_point(S[i], r) if lab[j] < 0]
        lab[nb] = n
        n += 1
    return lab, n


# ----------------------------------------------------------------------------
# Carte des billes de l'échantillon (coordonnées "platine")
# ----------------------------------------------------------------------------
def construire_carte(df, off, planes_ok, r=3.0):
    d = df[df.plane.isin(planes_ok)]
    S = d[["x", "y"]].values - off[d.plane.values - 1]
    lab, n = grouper(S, np.argsort(-d.I.values), r)
    cnt = np.bincount(lab, minlength=n)
    pos = moyennes_groupes(S, lab, n) if n else np.zeros((0, 2))
    return pos, cnt


# ----------------------------------------------------------------------------
# Suivi du point scanné
# ----------------------------------------------------------------------------
def suivre(df, W, H, N, ncol, start=None, tol=4.0, tol_ligne=10.0, verbose=True):
    G = {p: g for p, g in df.groupby("plane")}
    XY = {p: G[p][["x", "y"]].values if p in G else np.zeros((0, 2)) for p in range(1, N + 1)}

    # point de départ
    if start is None:
        xy1 = XY[1]
        k = np.argmin(np.hypot(xy1[:, 0] - 0, xy1[:, 1] - H))
        start = xy1[k]
    start = np.asarray(start, float)

    # décalages frame -> frame+1 (fiables à l'intérieur d'une ligne)
    sh = np.full((N, 2), np.nan)
    votes = np.zeros(N, int)
    for p in range(1, N):
        sh[p - 1], votes[p - 1] = decalage_vote(XY[p], XY[p + 1])
    in_line = np.array([(p % ncol) != 0 for p in range(1, N + 1)])  # p -> p+1 dans la même ligne
    ok = in_line & (votes >= 3)
    pas_median = np.nanmedian(sh[ok], 0) if ok.any() else np.array([23.0, 0.0])

    # --- passe 1 : suivi image par image
    pos = np.zeros((N, 2))
    det = np.zeros(N, bool)
    I = np.full(N, np.nan)
    saut_ligne = np.array([0.0, -abs(pas_median[0])])
    debut_ligne = None
    for p in range(1, N + 1):
        k = (p - 1) % ncol
        if p == 1:
            pred, t = start, tol
        elif k == 0:
            pred, t = debut_ligne + saut_ligne, tol_ligne
        else:
            s = sh[p - 2] if votes[p - 2] >= 3 else pas_median
            pred, t = pos[p - 2] + s, tol
        xy = XY[p]
        if len(xy):
            dist = np.hypot(*(xy - pred).T)
            i = np.argmin(dist)
            if dist[i] < t:
                pos[p - 1] = xy[i]
                det[p - 1] = True
                I[p - 1] = G[p].I.values[i]
            else:
                pos[p - 1] = pred
        else:
            pos[p - 1] = pred
        if k == 0:
            if p > 1 and det[p - 1]:
                saut_ligne = pos[p - 1] - debut_ligne
            debut_ligne = pos[p - 1].copy()

    off = pos - pos[0]

    # --- passe 2 : recalage de chaque frame sur la carte de toutes les billes
    # (le décalage est estimé par la médiane sur toutes les billes appariées,
    #  plus précis que le seul point scanné, et disponible même s'il n'est pas détecté)
    frames = np.where(det)[0] + 1
    for it, rmatch in enumerate([4.0, 3.0, 2.0]):
        carte, cnt = construire_carte(df, off, frames, r=2.5)
        fiables = cnt >= 2
        tree = cKDTree(carte[fiables])
        ref = carte[fiables]
        for p in range(1, N + 1):
            xy = XY[p]
            if len(xy) == 0:
                continue
            dd, ii = tree.query(xy - off[p - 1], distance_upper_bound=rmatch)
            m = np.isfinite(dd)
            if m.sum() >= 3 or (not det[p - 1] and m.sum() >= 2):
                off[p - 1] = off[p - 1] + np.median((xy[m] - off[p - 1]) - ref[ii[m]], 0)
        frames = np.arange(1, N + 1)
    carte, cnt = construire_carte(df, off, frames, r=2.5)
    # position "carte" du point scanné, puis position dans les frames où il n'est pas détecté
    k_self = np.argmin(np.hypot(*(carte - (pos[det] - off[det]).mean(0)).T))
    pos[~det] = carte[k_self] + off[~det]

    if verbose:
        print(f"  départ du point scanné : x={start[0]:.1f}  y={start[1]:.1f}")
        print(f"  pas moyen dans une ligne : dx={pas_median[0]:.2f} dy={pas_median[1]:.2f} px")
        print(f"  détecté dans {det.sum()}/{N} frames")
        dehors = (pos[:, 0] < 0) | (pos[:, 0] >= W) | (pos[:, 1] < 0) | (pos[:, 1] >= H)
        if dehors.any():
            print(f"  hors champ (centre hors image) : {dehors.sum()} frames "
                  f"({np.where(dehors)[0].min()+1}-{np.where(dehors)[0].max()+1})")
    traj = pd.DataFrame({"plane": np.arange(1, N + 1),
                         "ligne": (np.arange(N) // ncol) + 1,
                         "colonne": (np.arange(N) % ncol) + 1,
                         "x": pos[:, 0], "y": pos[:, 1],
                         "detecte": det, "intensite": I,
                         "decalage_x": off[:, 0], "decalage_y": off[:, 1]})
    return traj, carte, cnt


# ----------------------------------------------------------------------------
# Liste des points à effacer, frame par frame
# ----------------------------------------------------------------------------
def points_a_effacer(df, traj, carte, cnt, W, H, roi, min_dets=2, r_self=3.0):
    N = len(traj)
    pos = traj[["x", "y"]].values
    off = traj[["decalage_x", "decalage_y"]].values
    # la bille scannée dans la carte
    d = traj.detecte.values
    self_map = np.median(pos[d] - off[d], 0)
    is_self = np.hypot(*(carte - self_map).T) < r_self
    carte_ok = carte[(cnt >= min_dets) & ~is_self]
    half = roi / 2.0
    rows = []
    G = {p: g for p, g in df.groupby("plane")}
    for p in range(1, N + 1):
        pts = []
        if p in G:
            for x, y in G[p][["x", "y"]].values:
                if np.hypot(x - pos[p - 1, 0], y - pos[p - 1, 1]) >= r_self:
                    pts.append((x, y, "detection"))
        q = carte_ok + off[p - 1]
        inside = (q[:, 0] > -half) & (q[:, 0] < W - 1 + half) & (q[:, 1] > -half) & (q[:, 1] < H - 1 + half)
        q = q[inside]
        q = q[np.hypot(q[:, 0] - pos[p - 1, 0], q[:, 1] - pos[p - 1, 1]) >= r_self]
        if pts and len(q):
            # déjà détecté dans cette frame (arbre de recherche au lieu d'une boucle)
            dd, _ = cKDTree(np.array([(a, b) for a, b, _ in pts])).query(q)
            q = q[dd >= 3.0]
        garde = []
        for x, y in q:  # deux billes de la carte à moins de 3 px : une seule est gardée
            if garde and np.min(np.hypot(*(np.array(garde) - (x, y)).T)) < 3.0:
                continue
            garde.append((x, y))
        pts += [(x, y, "carte") for x, y in garde]
        for x, y, s in pts:
            rows.append((p, x, y, s))
    return pd.DataFrame(rows, columns=["plane", "x", "y", "source"])


def masque_carres(shape, centres, cote):
    """Union de carrés de côté `cote` px centrés sur les points (x=colonne, y=ligne)."""
    H, W = shape
    m = np.zeros(shape, bool)
    h = cote / 2.0
    for x, y in centres:
        x0, x1 = int(np.floor(x - h + 0.5)), int(np.floor(x + h + 0.5))
        y0, y1 = int(np.floor(y - h + 0.5)), int(np.floor(y + h + 0.5))
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W), min(y1, H)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
    return m


# ----------------------------------------------------------------------------
# Nettoyage de la pile
# ----------------------------------------------------------------------------
def lignes_defectueuses(stack, tol=0.08):
    """Lignes du capteur nettement plus sombres/claires au bord haut ou bas de l'image
    (ex. bande sombre des dernières lignes). Renvoie un masque booléen par ligne."""
    H = stack.shape[1]
    prof = np.median(stack[::10].astype(np.float32), axis=(0, 2))
    bad = np.zeros(H, bool)
    if H < 120:
        return bad
    ref_bas = np.median(prof[H - 60:H - 20])
    for r in range(H - 1, H - 21, -1):
        if abs(prof[r] - ref_bas) > tol * ref_bas:
            bad[r:] = True
    ref_haut = np.median(prof[20:60])
    for r in range(0, 20):
        if abs(prof[r] - ref_haut) > tol * ref_haut:
            bad[:r + 1] = True
    return bad


def signal_present(f, x, y, bg, sd, seuil, sigma=1.1, demi=3, lignes_ok=None):
    """Filtre adapté gaussien autour de (x, y) : vrai si l'excès de signal dépasse `seuil` sigma."""
    H, W = f.shape
    cx, cy = int(round(x)), int(round(y))
    y0, y1 = max(cy - demi, 0), min(cy + demi + 1, H)
    x0, x1 = max(cx - demi, 0), min(cx + demi + 1, W)
    if y1 <= y0 or x1 <= x0:
        return False
    yy, xx = np.mgrid[y0:y1, x0:x1]
    w = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    if w.sum() < 0.5:          # centre trop loin hors image
        return False
    # fond local : médiane d'un anneau autour du point (robuste aux gradients de fond)
    Y0, Y1 = max(cy - 10, 0), min(cy + 11, H)
    X0, X1 = max(cx - 10, 0), min(cx + 11, W)
    bloc = f[Y0:Y1, X0:X1]
    yy2, xx2 = np.mgrid[Y0:Y1, X0:X1]
    sel = (np.abs(yy2 - cy) > 5) | (np.abs(xx2 - cx) > 5)
    if lignes_ok is not None:
        sel &= lignes_ok[yy2]
    anneau = bloc[sel]
    if anneau.size > 20:
        bg = np.median(anneau)
    snr = (w * (f[y0:y1, x0:x1] - bg)).sum() / (sd * np.sqrt((w ** 2).sum()))
    return snr > seuil


def billes_image(stack, traj, mauvaises=None, seuil=6.0, min_frames=3, marge=3):
    """Détection complémentaire sur l'image : maxima locaux nets, ramenés en coordonnées
    'platine'. Un point n'est retenu que s'il est retrouvé au même endroit de l'échantillon
    dans au moins `min_frames` frames (il suit le déplacement de la platine) : cela écarte
    le bruit et les pixels chauds de la caméra."""
    from scipy.ndimage import gaussian_filter, maximum_filter, zoom
    N, H, W = stack.shape
    off = traj[["decalage_x", "decalage_y"]].values
    if mauvaises is None:
        mauvaises = np.zeros(H, bool)
    exclu = mauvaises.copy()
    for r in np.nonzero(mauvaises)[0]:
        exclu[max(r - 5, 0):r + 6] = True
    pts = []
    for p in range(N):
        f = stack[p].astype(np.float32)
        if mauvaises.any():
            f[mauvaises] = np.median(f[~mauvaises])
        # carte de fond grossière (médianes de blocs 32x32), robuste aux gradients
        b = 32
        hb, wb = int(np.ceil(H / b)), int(np.ceil(W / b))
        pad = np.pad(f, ((0, hb * b - H), (0, wb * b - W)), mode="edge")
        med = np.median(pad.reshape(hb, b, wb, b).transpose(0, 2, 1, 3).reshape(hb, wb, -1), axis=2)
        fond = zoom(med, b, order=1)[:H, :W]
        g = gaussian_filter(f, 1.0) - fond
        sd = 1.4826 * np.median(np.abs(g - np.median(g)))
        pk = (g == maximum_filter(g, 7)) & (g > seuil * sd)
        pk[exclu] = False
        pk[:marge] = pk[H - marge:] = False
        pk[:, :marge] = pk[:, W - marge:] = False
        ys, xs = np.nonzero(pk)
        for x, y in zip(xs, ys):
            pts.append((x - off[p, 0], y - off[p, 1], p + 1, x, y, g[y, x] / sd))
    if not pts:
        return np.zeros((0, 2)), pd.DataFrame(columns=["plane", "x", "y", "snr"])
    P = np.array(pts, float)
    pics = pd.DataFrame({"plane": P[:, 2].astype(int), "x": P[:, 3], "y": P[:, 4], "snr": P[:, 5]})
    S = P[:, :2]
    lab, n = grouper(S, range(len(S)), 3.0)
    cnt = np.bincount(lab, minlength=n)
    carte_img = moyennes_groupes(S, lab, n)[cnt >= min_frames].reshape(-1, 2)
    return carte_img, pics


def transitoires(pics, eff, traj, roi, protect, seuil=7.0, marge=6):
    """Points nets présents dans une seule frame (particules transitoires) : pics de l'image
    au-dessus de `seuil` sigma, loin de tout point déjà traité et du point scanné."""
    rows = []
    E = {p: g[["x", "y"]].values for p, g in eff.groupby("plane")}
    for p, g in pics[pics.snr > seuil].groupby("plane"):
        sx, sy = traj.x.values[p - 1], traj.y.values[p - 1]
        e = E.get(p, np.zeros((0, 2)))
        for x, y in g[["x", "y"]].values:
            if max(abs(x - sx), abs(y - sy)) < protect / 2 + marge:
                continue
            # déjà couvert par le carré d'un point effacé (le halo au-delà est négligeable)
            if len(e) and np.min(np.maximum(np.abs(e[:, 0] - x), np.abs(e[:, 1] - y))) < roi / 2:
                continue
            rows.append((p, float(x), float(y), "image"))
    return pd.DataFrame(rows, columns=["plane", "x", "y", "source"])


def verifier_alignement(stack, df, nframes=30):
    """Vérifie que les localisations tombent sur des points brillants de la pile.
    Renvoie (snr médian, décalage médian centroïde image - localisation)."""
    N, H, W = stack.shape
    snr, dec = [], []
    for p in range(1, min(nframes, N) + 1):
        f = stack[p - 1].astype(np.float64)
        bg, sd = np.median(f), 1.4826 * np.median(np.abs(f - np.median(f)))
        for x, y in df.loc[df.plane == p, ["x", "y"]].values:
            cx, cy = int(round(x)), int(round(y))
            if not (4 <= cx < W - 4 and 4 <= cy < H - 4):
                continue
            b = f[cy - 3:cy + 4, cx - 3:cx + 4] - bg
            snr.append(b[2:5, 2:5].mean() / (sd / 3 + 1e-9))
            w = np.clip(b, 0, None)
            if w.sum() > 0:
                yy, xx = np.mgrid[cy - 3:cy + 4, cx - 3:cx + 4]
                dec.append(((w * xx).sum() / w.sum() - x, (w * yy).sum() / w.sum() - y))
    return (np.median(snr) if snr else np.nan,
            np.median(np.array(dec), 0) if dec else np.array([np.nan, np.nan]))


def nettoyer(stack, traj, eff, roi, protect, fill="moyenne", seuil_carte=3.0, mauvaises=None, seed=0,
             ecrire=True, garder=()):
    """
    ecrire=False : premier passage, ne calcule que les drapeaux `efface` (rien n'est écrit).
    ecrire=True  : efface les ROI frame par frame et renvoie la MIP de la pile nettoyée ;
                   `garder` = frames nettoyées à conserver (figure de contrôle).
    Renvoie (mip, info, efface, frames_gardees).
    """
    N, H, W = stack.shape
    rng = np.random.default_rng(seed)
    info = np.zeros((N, 3))
    dtype = stack.dtype
    lim = np.iinfo(dtype) if np.issubdtype(dtype, np.integer) else None
    efface = np.ones(len(eff), bool)
    if mauvaises is None:
        mauvaises = np.zeros(H, bool)
    lignes_ok = ~mauvaises
    groupes = {p: g.index.values for p, g in eff.groupby("plane")}
    pts_all = eff[["x", "y"]].values
    src_all = eff["source"].values
    mip = None
    gardees = {}
    for p in range(1, N + 1):
        f = stack[p - 1].astype(np.float64)
        cx, cy = traj.x.values[p - 1], traj.y.values[p - 1]
        prot = masque_carres((H, W), [(cx, cy)], protect)
        idx = groupes.get(p, np.zeros(0, int))
        pts = pts_all[idx]
        src = src_all[idx]
        # fond = moyenne hors de toutes les ROI (y compris billes de la carte)
        tout = masque_carres((H, W), pts, roi) | prot | masque_carres((H, W), [(cx, cy)], roi)
        fond = f[~tout & lignes_ok[:, None]]
        bg = fond.mean()
        sd = fond.std()
        # billes connues par la carte mais non détectées dans cette frame :
        # effacées seulement s'il y a du signal à cet endroit
        if seuil_carte > 0:
            for j, (x, y) in enumerate(pts):
                if src[j] == "carte" and not signal_present(f, x, y, bg, sd, seuil_carte, lignes_ok=lignes_ok):
                    efface[idx[j]] = False
        if not ecrire:
            continue
        m_eff = masque_carres((H, W), pts[efface[idx]], roi)
        zone = m_eff & ~prot          # on n'empiète jamais sur le point scanné
        if fill == "bruit":
            val = bg + sd * rng.standard_normal(zone.sum())
        else:
            val = np.full(zone.sum(), bg)
        if lim is not None:
            val = np.clip(np.rint(val), lim.min, lim.max)
        fr = stack[p - 1].copy()
        fr[zone] = val.astype(dtype)
        mip = fr if mip is None else np.maximum(mip, fr)
        if p in garder:
            gardees[p] = fr
        info[p - 1] = (bg, sd, (m_eff & prot).sum())
    return mip, info, efface, gardees


# ----------------------------------------------------------------------------
# Figure de contrôle
# ----------------------------------------------------------------------------
def choisir_exemples(traj, eff):
    """Frames montrées dans la figure : la 1re, celle du milieu, et celle où un autre point
    passe le plus près du point scanné (pour vérifier qu'on n'empiète pas)."""
    N = len(traj)
    m = eff.merge(traj[["plane", "x", "y"]], on="plane", suffixes=("", "_s"))
    p_proche, d_proche = None, None
    if len(m):
        dist = np.hypot(m.x - m.x_s, m.y - m.y_s)
        k = int(np.argmin(dist.values))
        p_proche, d_proche = int(m.plane.values[k]), float(dist.values[k])
    exemples = [1, (N // 2) + 1] + ([p_proche] if p_proche else [])
    return exemples, p_proche, d_proche


def figure_controle(path_png, traj, eff, W, H, roi, protect, stack=None, nettoyees=None, mip=None,
                    titre="", fill="moyenne"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    exemples, p_proche, d_proche = choisir_exemples(traj, eff)
    if stack is None:
        fig, ax0 = plt.subplots(1, 1, figsize=(6.5, 6.3))
    else:
        fig = plt.figure(figsize=(17 + 3.5 * (mip is not None), 9.4))
        ncols = 1 + len(exemples) + (mip is not None)
        gs = fig.add_gridspec(2, ncols, width_ratios=[1.15] + [1] * (ncols - 1))
        ax0 = fig.add_subplot(gs[:, 0])
    d = traj.detecte.values
    ax0.plot(traj.x, traj.y, "-", color="0.75", lw=0.6, zorder=1)
    sc = ax0.scatter(traj.x[d], traj.y[d], c=traj.plane[d], s=10, cmap="viridis", zorder=2)
    ax0.scatter(traj.x[~d], traj.y[~d], marker="x", s=16, c="crimson", zorder=3,
                label=f"non détecté ({(~d).sum()}) : position recalée")
    ax0.add_patch(Rectangle((-0.5, -0.5), W, H, fill=False, ec="k", lw=1))
    ax0.set_xlim(-30, W + 30); ax0.set_ylim(H + 30, -30)
    ax0.set_aspect("equal")
    ax0.set_title(f"{titre}\nTrajectoire du point scanné (couleur = frame)", fontsize=10)
    ax0.set_xlabel("x (px)"); ax0.set_ylabel("y (px)")
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, frameon=False)
    cb = fig.colorbar(sc, ax=ax0, orientation="horizontal", fraction=0.04, pad=0.16, aspect=35)
    cb.set_label("frame", fontsize=8)

    if stack is not None:
        for j, p in enumerate(exemples):
            zoom = (p == p_proche and j == len(exemples) - 1)
            cx, cy = traj.x.values[p - 1], traj.y.values[p - 1]
            for i, (fr, lab) in enumerate([(stack[p - 1], "brute"), (nettoyees[p], "nettoyée")]):
                ax = fig.add_subplot(gs[i, 1 + j])
                lo, hi = np.percentile(stack[p - 1], [1, 99.8])
                ax.imshow(fr.astype(float), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
                ax.add_patch(Rectangle((cx - protect / 2, cy - protect / 2), protect, protect,
                                       fill=False, ec="lime", lw=1.2))
                if i == 0:
                    for x, y in eff[eff.plane == p][["x", "y"]].values:
                        ax.add_patch(Rectangle((x - roi / 2, y - roi / 2), roi, roi,
                                               fill=False, ec="red", lw=0.8))
                t = f"frame {p} — {lab}"
                if zoom:
                    c = 45
                    ax.set_xlim(cx - c, cx + c); ax.set_ylim(cy + c, cy - c)
                    t += f"\n(zoom : autre point à {d_proche:.0f} px du point scanné)"
                else:
                    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
                ax.set_title(t, fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
        if mip is not None:
            ax = fig.add_subplot(gs[:, -1])
            lo, hi = np.percentile(mip, [1, 99.9])
            ax.imshow(mip.astype(float), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title("MIP de la pile nettoyée", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        fig.text(0.6, 0.01, "vert : zone protégée du point scanné   —   rouge : ROI effacées "
                 f"(côté {roi:g} px), remplies par la moyenne du fond de la frame"
                 + (" + bruit" if fill == "bruit" else ""),
                 ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path_png, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Traitement d'une pile
# ----------------------------------------------------------------------------
def traiter(tif, loc):
    import tifffile

    meta, df, W, H, N = lire_palmtracer(loc)
    print(f"\n=== {os.path.basename(tif)}  +  {os.path.basename(loc)}")
    print(f"  {W}x{H} px, {N} frames, {len(df)} localisations")

    with tifffile.TiffFile(tif) as tf:
        stack = tf.asarray()
        ij = tf.imagej_metadata or {}
        tags = tf.pages[0].tags
        xres = tags["XResolution"].value if "XResolution" in tags else None
        unit_res = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else None
    stack = np.squeeze(stack)
    if stack.ndim == 2:
        stack = stack[None]
    if stack.shape != (N, H, W):
        print(f"  ERREUR : pile de forme {stack.shape}, attendu ({N}, {H}, {W}) "
              "d'après le fichier de localisations. Pile ignorée.")
        return

    snr, dec = verifier_alignement(stack, df)
    print(f"  contrôle d'appariement : SNR aux localisations = {snr:.0f}, "
          f"décalage image - localisations = ({dec[0]:+.2f}, {dec[1]:+.2f}) px")
    if not np.isfinite(snr) or snr < 3:
        print("  ERREUR : les localisations ne tombent pas sur des points de l'image.\n"
              "  Vérifiez que cette pile correspond bien à ce fichier .txt. Pile ignorée.")
        return
    if np.hypot(*dec) > 1.0:
        print("  ATTENTION : décalage > 1 px entre image et localisations. Vérifiez que la pile "
              "correspond bien à ce .txt (vos 2 acquisitions ont presque le même champ, décalé "
              "de ~2-3 px).")

    traj, carte, cnt = suivre(df, W, H, N, NCOL, start=DEPART)
    # billes faibles ratées par PALMTracer, retrouvées directement sur l'image
    mauvaises = lignes_defectueuses(stack)
    if mauvaises.any():
        print(f"  lignes du capteur au bord anormalement sombres/claires (ignorées pour le fond "
              f"et la détection) : {np.nonzero(mauvaises)[0].tolist()}")
    supp, pics = billes_image(stack, traj, mauvaises)
    if len(supp):
        d, _ = cKDTree(carte).query(supp)
        supp = supp[d > 3.0]
        carte = np.vstack([carte, supp])
        cnt = np.concatenate([cnt, np.full(len(supp), MIN_DETS)])
    print(f"  billes faibles ajoutées par détection sur l'image : {len(supp)}")
    eff = points_a_effacer(df, traj, carte, cnt, W, H, ROI, MIN_DETS)
    # 1) on ne garde que les billes de la carte qui ont réellement du signal dans la frame
    #    (premier passage sans rien écrire)
    _, _, garde, _ = nettoyer(stack, traj, eff, ROI, PROTECT, REMPLISSAGE, SEUIL_CARTE, mauvaises,
                              ecrire=False)
    eff = eff[garde].reset_index(drop=True)
    # 2) points transitoires, hors des carrés déjà effacés
    trans = transitoires(pics, eff, traj, ROI, PROTECT)
    print(f"  points transitoires (visibles dans une seule frame) : {len(trans)}")
    eff = pd.concat([eff, trans], ignore_index=True).sort_values("plane", kind="stable").reset_index(drop=True)
    eff = eff.astype({"plane": int, "x": float, "y": float})   # concat avec un tableau vide -> type objet
    # 3) effacement, frame par frame, et MIP de la pile nettoyée
    exemples = choisir_exemples(traj, eff)[0] if FIGURE_CONTROLE else []
    mip, info, _, nettoyees = nettoyer(stack, traj, eff, ROI, PROTECT, REMPLISSAGE, 0, mauvaises,
                                       garder=set(exemples))
    print(f"  ROI effacées : {len(eff)} (dont {(eff.source != 'detection').sum()} points non détectés "
          f"par PALMTracer dans la frame)")
    print(f"  fond moyen par frame : {info[:, 0].min():.1f} – {info[:, 0].max():.1f}")
    n_chev = int((info[:, 2] > 0).sum())
    if n_chev:
        print(f"  {n_chev} frame(s) où un autre point touche la zone protégée (non effacée à cet endroit)")

    base = os.path.splitext(tif)[0]
    dst = base + "_MIP.tif"
    kw = {}
    if xres is not None and unit_res is not None and int(unit_res) != 1:
        kw["resolution"] = (xres, xres)
    md = {k: v for k, v in ij.items() if k == "unit"}
    md["axes"] = "YX"
    tifffile.imwrite(dst, mip, imagej=True, metadata=md, **kw)
    print(f"  -> {dst}")

    if FIGURE_CONTROLE:
        png = base + "_controle.png"
        figure_controle(png, traj, eff, W, H, ROI, PROTECT, stack, nettoyees, mip,
                        titre=os.path.basename(tif) + "  /  " + os.path.basename(loc), fill=REMPLISSAGE)
        print(f"  -> {png}")


if __name__ == "__main__":
    for tif, loc in FICHIERS:
        manquants = [p for p in (tif, loc) if not os.path.isfile(p)]
        if manquants:
            print(f"\nFichier introuvable, ignoré : {manquants}")
            continue
        traiter(tif, loc)
"""
Calcule le Dice par organe entre des segmentations predites et les vrais masques.

Utilisation (dans le terminal, depuis le dossier FetalCPSeg) :
    python evaluate.py <dossier_predictions> <dossier_masques>

Exemples :
    python evaluate.py output_exp2_instnorm/save_val_s1 Data
    python evaluate.py output_exp2_instnorm/save_test_s2 Data_test_masques

<dossier_predictions> contient un sous-dossier par cas (case13, case19...)
avec predict.nii.gz dedans (c'est ce que produit Infer.py).
<dossier_masques> contient un sous-dossier par cas avec label.nii dedans.

Le script affiche le Dice SANS et AVEC post-traitement
(on garde seulement le plus gros morceau de chaque organe).
"""
import os
import sys

import numpy as np
import nibabel as nib
from scipy import ndimage

ORGANES = {1: "foie", 2: "rein droit", 3: "rein gauche", 4: "rate"}
NOMS_MASQUE = ["label.nii", "label.nii.gz"]


def plus_grande_composante(seg):
    """Pour chaque organe, ne garde que le plus gros morceau connexe (3D)."""
    sortie = np.zeros_like(seg)
    for classe in ORGANES:
        masque = seg == classe
        if not masque.any():
            continue
        etiquettes, n = ndimage.label(masque)
        if n > 1:
            tailles = ndimage.sum(masque, etiquettes, range(1, n + 1))
            masque = etiquettes == (int(np.argmax(tailles)) + 1)
        sortie[masque] = classe
    return sortie


def dice(pred, ref, classe):
    p = pred == classe
    r = ref == classe
    somme = p.sum() + r.sum()
    if somme == 0:
        return np.nan  # organe absent des deux : on ne le compte pas
    return 2.0 * np.logical_and(p, r).sum() / somme


def trouver_masque(dossier_cas):
    for nom in NOMS_MASQUE:
        chemin = os.path.join(dossier_cas, nom)
        if os.path.exists(chemin):
            return chemin
    return None


def main(dossier_pred, dossier_masques):
    cas_list = sorted(
        c for c in os.listdir(dossier_pred)
        if os.path.exists(os.path.join(dossier_pred, c, "predict.nii.gz"))
    )
    if not cas_list:
        print("Aucun predict.nii.gz trouve dans", dossier_pred)
        return

    resultats = {"sans post-traitement": [], "avec post-traitement": []}

    for cas in cas_list:
        chemin_masque = trouver_masque(os.path.join(dossier_masques, cas))
        if chemin_masque is None:
            print(f"{cas} : pas de masque dans {dossier_masques}/{cas}, ignore")
            continue

        pred = np.rint(nib.load(os.path.join(dossier_pred, cas, "predict.nii.gz")).get_fdata()).astype(np.uint8)
        ref = np.rint(nib.load(chemin_masque).get_fdata()).astype(np.uint8)
        if pred.shape != ref.shape:
            print(f"{cas} : tailles differentes {pred.shape} vs {ref.shape}, ignore")
            continue

        for version, seg in [("sans post-traitement", pred),
                             ("avec post-traitement", plus_grande_composante(pred))]:
            scores = [dice(seg, ref, c) for c in ORGANES]
            resultats[version].append(scores)
            print(f"{cas} | {version:21s} | " +
                  " | ".join(f"{ORGANES[c]} {s:.3f}" for c, s in zip(ORGANES, scores)) +
                  f" | moyenne {np.nanmean(scores):.3f}")

    print()
    print("MOYENNE SUR TOUS LES CAS")
    for version, lignes in resultats.items():
        if not lignes:
            continue
        moy = np.nanmean(np.array(lignes, dtype=float), axis=0)
        print(f"{version:21s} | " +
              " | ".join(f"{ORGANES[c]} {m:.3f}" for c, m in zip(ORGANES, moy)) +
              f" | moyenne {np.nanmean(moy):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
"""Structure clusters of the lvl3 drugs: tsv (drug, smiles) -> tsv (drug, cluster); called by prepare_lvl3.jl with a python that has rdkit."""
import sys

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")


# verbatim from lvl3_testing/lincs/lincsr3/clusters.py (ECFP6 2048 bits, Tanimoto distance, Butina cutoff 0.4)
def butina_clusters(groups, smiles, cutoff=0.4, radius=3, bits=2048):
    """Cluster id per group (0-based, largest cluster first); groups without a structure are singletons."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    with_fp = [g for g in groups if smiles[g] is not None]
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(smiles[g])) for g in with_fp]
    dists = []
    for i in range(1, len(fps)):
        dists.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)
    cluster_of = {with_fp[i]: k for k, members in enumerate(clusters) for i in members}
    for g in groups:
        if g not in cluster_of:
            cluster_of[g] = len(set(cluster_of.values()))
    return cluster_of


rows = [line.rstrip("\n").split("\t") for line in open(sys.argv[1])]
drugs = [r[0] for r in rows]
# SMILES of each drug; None if missing or not parsed by rdkit
smiles = {
    r[0]: (r[1] if len(r) > 1 and r[1] and Chem.MolFromSmiles(r[1]) is not None else None)
    for r in rows
}
cluster_of = butina_clusters(drugs, smiles)
with open(sys.argv[2], "w") as f:
    for d in drugs:
        f.write(f"{d}\t{cluster_of[d]}\n")
print(
    f"{len(drugs)} drugs, {sum(s is None for s in smiles.values())} without a structure, "
    f"{len(set(cluster_of.values()))} clusters"
)

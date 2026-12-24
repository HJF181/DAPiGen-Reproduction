from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.utils.data import Subset


def build_group_keys(smiles, values, group_by="formula_value"):
    """Assign each molecule a group key so related isomers or scaffolds stay together."""
    keys = []
    for smi, val in zip(smiles, values):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES encountered during group split: {smi}")
        if group_by == "formula_value":
            formula = rdMolDescriptors.CalcMolFormula(mol)
            keys.append(f"{formula}|{round(float(val), 4)}")
        elif group_by == "murcko":
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            keys.append(scaf if scaf else f"NOSCAF|{Chem.MolToSmiles(mol)}")
        else:
            raise ValueError(f"Unknown group_by={group_by!r}; expected 'formula_value' or 'murcko'.")
    return keys


def group_split_dataset(dataset, group_keys, seed=2023, frac_train=0.8, frac_val=0.1):
    """Split dataset strictly by whole groups with zero overlap across train/val/test."""
    n_total = len(dataset)
    if len(group_keys) != n_total:
        raise ValueError(f"len(group_keys)={len(group_keys)} != len(dataset)={n_total}")

    groups = defaultdict(list)
    for idx, key in enumerate(group_keys):
        groups[key].append(idx)

    group_names = sorted(groups.keys())
    rng = np.random.RandomState(int(seed))
    rng.shuffle(group_names)

    target_train = int(round(frac_train * n_total))
    target_val = int(round(frac_val * n_total))
    target_test = n_total - target_train - target_val

    buckets = [[], [], []]
    targets = [target_train, target_val, target_test]

    # Put largest-impact shuffled groups into whichever split has room, else largest deficit
    for g in group_names:
        members = groups[g]
        m = len(members)
        placed = False
        for i in range(3):
            if len(buckets[i]) + m <= targets[i]:
                buckets[i].extend(members)
                placed = True
                break
        if not placed:
            deficits = [targets[i] - len(buckets[i]) for i in range(3)]
            best_i = int(np.argmax(deficits))
            buckets[best_i].extend(members)

    train_idx, val_idx, test_idx = buckets
    assert len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0, "Empty split produced!"

    s_tr = {group_keys[i] for i in train_idx}
    s_va = {group_keys[i] for i in val_idx}
    s_te = {group_keys[i] for i in test_idx}
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te), "Group overlap detected!"
    assert len(train_idx) + len(val_idx) + len(test_idx) == n_total, "Sample count mismatch!"

    info = {
        "n_groups_total": len(group_names),
        "n_groups_train": len(s_tr),
        "n_groups_val": len(s_va),
        "n_groups_test": len(s_te),
        "group_overlap_train_val": 0,
        "group_overlap_train_test": 0,
        "group_overlap_val_test": 0,
    }
    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx), dataset, info

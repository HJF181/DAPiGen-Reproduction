"""Self-contained chemistry utilities for DAPiGen RL_PPO reproduction.

Consolidates RDKit molecule helpers, BRICS fragment assembly (BRICSBuild),
dianhydride + diamine -> PI repeat-unit polymerization (generate_PI),
and Ertl synthetic accessibility (SA) score calculation with one-time
fpscores loading.
"""

import copy
import gzip
import math
import pickle
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from rdkit import RDLogger
from rdkit.Chem import AllChem as Chem
from rdkit.Chem import rdChemReactions as Reactions
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.rdchem import Mol

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Basic SMILES / Mol helpers
# ---------------------------------------------------------------------------


def get_mol(smiles: str) -> Optional[Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.Kekulize(mol)
    except Exception:
        return None
    return mol


def get_smiles(mol: Mol) -> str:
    return Chem.MolToSmiles(mol, kekuleSmiles=True)


def canonic_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return Chem.MolToSmiles(mol)


def clean_smiles(smiles: str) -> str:
    for i in range(1, 17):
        smiles = smiles.replace(f"([{i}*])", "([*])").replace(f"[{i}*]", "[*]")
    return smiles


# ---------------------------------------------------------------------------
# BRICS reverse reactions & fragment reassembly (matching RL_PPO/moldr/utils.py)
# ---------------------------------------------------------------------------

_BRICS_ENVIRONS = {
    "L1": "[C;D3]([#0,#6,#7,#8])(=O)",
    "L3": "[O;D2]-;!@[#0,#6,#1]",
    "L4": "[C;!D1;!$(C=*)]-;!@[#6]",
    "L5": "[N;!D1;!$(N=*);!$(N-[!#6;!#16;!#0;!#1]);!$([N;R]@[C;R]=O)]",
    "L6": "[C;D3;!R](=O)-;!@[#0,#6,#7,#8]",
    "L7a": "[C;D2,D3]-[#6]",
    "L7b": "[C;D2,D3]-[#6]",
    "L8": "[C;!R;!D1;!$(C!-*)]",
    "L9": "[n;+0;$(n(:[c,n,o,s]):[c,n,o,s])]",
    "L10": "[N;R;$(N(@C(=O))@[C,N,O,S])]",
    "L11": "[S;D2](-;!@[#0,#6])",
    "L12": "[S;D4]([#6,#0])(=O)(=O)",
    "L13": "[C;$(C(-;@[C,N,O,S])-;@[N,O,S])]",
    "L14": "[c;$(c(:[c,n,o,s]):[n,o,s])]",
    "L14b": "[c;$(c(:[c,n,o,s]):[n,o,s])]",
    "L15": "[C;$(C(-;@C)-;@C)]",
    "L16": "[c;$(c(:c):c)]",
    "L16b": "[c;$(c(:c):c)]",
}

_BRICS_REACTION_DEFS = (
    [("1", "3", "-"), ("1", "5", "-"), ("1", "10", "-"), ("1", "16", "-")],
    [("3", "4", "-"), ("3", "13", "-"), ("3", "14", "-"), ("3", "15", "-"), ("3", "16", "-")],
    [("4", "5", "-"), ("4", "11", "-")],
    [("5", "12", "-"), ("5", "14", "-"), ("5", "16", "-"), ("5", "13", "-"), ("5", "15", "-")],
    [("6", "13", "-"), ("6", "14", "-"), ("6", "15", "-"), ("6", "16", "-")],
    [("7a", "7b", "=")],
    [("8", "9", "-"), ("8", "10", "-"), ("8", "13", "-"), ("8", "14", "-"), ("8", "15", "-"), ("8", "16", "-")],
    [("9", "13", "-"), ("9", "14", "-"), ("9", "15", "-"), ("9", "16", "-")],
    [("10", "13", "-"), ("10", "14", "-"), ("10", "15", "-"), ("10", "16", "-")],
    [("11", "13", "-"), ("11", "14", "-"), ("11", "15", "-"), ("11", "16", "-")],
    [("13", "14", "-"), ("13", "15", "-"), ("13", "16", "-")],
    [("14", "14", "-"), ("14", "15", "-"), ("14", "16", "-")],
    [("15", "16", "-")],
    [("16", "16", "-")],
)


def _build_reverse_reactions():
    smarts_gps = copy.deepcopy(_BRICS_REACTION_DEFS)
    rev_reactions = []
    for gp in smarts_gps:
        for g1, g2, bnd in gp:
            r1 = _BRICS_ENVIRONS["L" + g1]
            r2 = _BRICS_ENVIRONS["L" + g2]
            c1 = re.sub("[a-z,A-Z]", "", g1)
            c2 = re.sub("[a-z,A-Z]", "", g2)
            fwd_sma = f"[$(%s):1]%s;!@[$(%s):2]>>[%s*]-[*:1].[%s*]-[*:2]" % (r1, bnd, r2, c1, c2)
            rs, ps = fwd_sma.split(">>")
            rev_sma = f"{ps}>>{rs}"
            rxn = Reactions.ReactionFromSmarts(rev_sma)
            labels = re.findall(r"\[([0-9]+?)\*\]", ps)
            rxn._matchers = [Chem.MolFromSmiles(f"[{x}*]") for x in labels]
            rev_reactions.append(rxn)
    return rev_reactions


_REVERSE_REACTIONS = _build_reverse_reactions()
_DUMMY_PATTERN = Chem.MolFromSmiles("[*]")


def brics_build(
    fragments: List[Mol],
    onlyCompleteMols: bool = True,
    seeds: Optional[List[Mol]] = None,
    uniquify: bool = True,
    scrambleReagents: bool = True,
    maxDepth: int = 3,
) -> Iterable[Mol]:
    seen = set()
    if not seeds:
        seeds = list(fragments)
    if scrambleReagents:
        seeds = list(seeds)
        random.shuffle(seeds, random=random.random)
        temp_reactions = list(_REVERSE_REACTIONS)
        random.shuffle(temp_reactions, random=random.random)
    else:
        temp_reactions = _REVERSE_REACTIONS

    frag_smiles = [Chem.MolToSmiles(f) for f in fragments]
    all_same = len(set(frag_smiles)) == 1

    for seed in seeds:
        seed_smi = Chem.MolToSmiles(seed)
        seed_is_r1 = False
        seed_is_r2 = False
        next_steps = []
        for rxn in temp_reactions:
            if seed.HasSubstructMatch(rxn._matchers[0]):
                seed_is_r1 = True
            if seed.HasSubstructMatch(rxn._matchers[1]):
                seed_is_r2 = True
            for fragment, f_smi in zip(fragments, frag_smiles):
                if not all_same and f_smi == seed_smi:
                    continue
                ps = None
                if fragment.HasSubstructMatch(rxn._matchers[0]) and seed_is_r2:
                    ps = rxn.RunReactants((fragment, seed))
                if fragment.HasSubstructMatch(rxn._matchers[1]) and seed_is_r1:
                    ps = rxn.RunReactants((seed, fragment))
                if ps:
                    for p in ps:
                        if uniquify:
                            p_smi = Chem.MolToSmiles(p[0], True)
                            if p_smi in seen:
                                continue
                            seen.add(p_smi)
                        if p[0].HasSubstructMatch(_DUMMY_PATTERN):
                            next_steps.append(p[0])
                            if not onlyCompleteMols:
                                yield p[0]
                        else:
                            yield p[0]
        if next_steps and maxDepth > 0:
            for p in brics_build(
                fragments,
                onlyCompleteMols=onlyCompleteMols,
                seeds=next_steps,
                uniquify=uniquify,
                maxDepth=maxDepth - 1,
                scrambleReagents=scrambleReagents,
            ):
                if uniquify:
                    p_smi = Chem.MolToSmiles(p, True)
                    if p_smi in seen:
                        continue
                    seen.add(p_smi)
                yield p


# ---------------------------------------------------------------------------
# Dianhydride + Diamine -> PI repeat unit (matching RL_PPO/utils/genPI.py)
# ---------------------------------------------------------------------------

_RXN_IMIDIZATION = Chem.ReactionFromSmarts(
    "[#8:1]=[#6:2][#8][#6:3]=[#8:4].[#6:5]-[#7:6]>>[#6:5]-[#7:6]([#6:3]=[#8:4])[#6:2]=[#8:1]"
)
_RXN_CAP_ANHYDRIDE = Chem.ReactionFromSmarts(
    "[#8:1]=[#6:2][#8][#6:3]=[#8:4]>>[#6]-[#7]([#6:3]=[#8:4])[#6:2]=[#8:1]"
)
_PATT_NH2 = Chem.MolFromSmarts("[N;H2]")
_REPLACE_C = Chem.MolFromSmarts("C")


def _imidization_reaction(mol_dianhydride: Mol, mol_diamine: Mol) -> List[str]:
    pi_products = _RXN_IMIDIZATION.RunReactants((mol_dianhydride, mol_diamine))
    products = []
    for pi in pi_products:
        pi_smi = Chem.MolToSmiles(pi[0])
        if Chem.MolFromSmiles(pi_smi) is not None:
            products.append(pi_smi)
    return sorted(set(products))


def _cap_remaining_anhydride(mol_pi: Mol) -> Optional[str]:
    pi_products = _RXN_CAP_ANHYDRIDE.RunReactants((mol_pi,))
    products = []
    for pi in pi_products:
        pi_smi = Chem.MolToSmiles(pi[0])
        if Chem.MolFromSmiles(pi_smi) is not None:
            products.append(pi_smi)
    products = sorted(set(products))
    if not products:
        return None
    return random.choice(products)


def generate_pi(smiles_dianhydride: str, smiles_diamine: str) -> Optional[str]:
    """React a dianhydride and diamine SMILES into a methyl-capped PI repeat unit."""
    mol_da = Chem.MolFromSmiles(smiles_dianhydride)
    mol_dm = Chem.MolFromSmiles(smiles_diamine)
    if mol_da is None or mol_dm is None:
        return None

    pi_intermediates = _imidization_reaction(mol_da, mol_dm)
    if not pi_intermediates:
        return None

    pi_list: List[str] = []
    for pi_smi in pi_intermediates:
        mols = Chem.ReplaceSubstructs(Chem.MolFromSmiles(pi_smi), _PATT_NH2, _REPLACE_C)
        if not mols:
            continue
        pi_capped_nh2 = Chem.MolToSmiles(mols[0])
        mol_mid = Chem.MolFromSmiles(pi_capped_nh2)
        if mol_mid is None:
            continue
        pi_final = _cap_remaining_anhydride(mol_mid)
        if not pi_final:
            continue
        mol_out = Chem.MolFromSmiles(pi_final)
        if mol_out is None:
            continue
        for atom in mol_out.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetAtomicNum(1)
        final_smi = Chem.MolToSmiles(mol_out)
        if final_smi not in pi_list:
            pi_list.append(final_smi)

    if not pi_list:
        return None
    return random.choice(pi_list)


# ---------------------------------------------------------------------------
# Ertl SA Score (one-time load of fpscores.pkl.gz)
# ---------------------------------------------------------------------------


def load_fpscores(fpscores_path: Path) -> Dict[int, float]:
    with gzip.open(str(fpscores_path), "rb") as f:
        data = pickle.load(f)
    out: Dict[int, float] = {}
    for row in data:
        score = float(row[0])
        for bit_id in row[1:]:
            out[bit_id] = score
    return out


def calculate_sa_score(mol: Mol, fp_scores: Dict[int, float]) -> float:
    fp = rdMolDescriptors.GetMorganFingerprint(mol, 2)
    fps = fp.GetNonzeroElements()
    if not fps:
        return 10.0

    score1 = 0.0
    nf = 0
    for bit_id, count in fps.items():
        nf += count
        score1 += fp_scores.get(bit_id, -4.0) * count
    score1 /= nf

    n_atoms = mol.GetNumAtoms()
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    ri = mol.GetRingInfo()
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridgeheads = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    n_macrocycles = sum(1 for ring in ri.AtomRings() if len(ring) > 8)

    size_penalty = (n_atoms ** 1.005) - n_atoms
    stereo_penalty = math.log10(n_chiral + 1)
    spiro_penalty = math.log10(n_spiro + 1)
    bridge_penalty = math.log10(n_bridgeheads + 1)
    macrocycle_penalty = math.log10(2) if n_macrocycles > 0 else 0.0

    score2 = 0.0 - size_penalty - stereo_penalty - spiro_penalty - bridge_penalty - macrocycle_penalty

    score3 = 0.0
    if n_atoms > len(fps):
        score3 = math.log(float(n_atoms) / len(fps)) * 0.5

    raw_sa = score1 + score2 + score3
    min_val, max_val = -4.0, 2.5
    sa = 11.0 - (raw_sa - min_val + 1.0) / (max_val - min_val) * 9.0
    if sa > 8.0:
        sa = 8.0 + math.log(sa + 1.0 - 9.0)
    if sa > 10.0:
        sa = 10.0
    elif sa < 1.0:
        sa = 1.0
    return float(sa)

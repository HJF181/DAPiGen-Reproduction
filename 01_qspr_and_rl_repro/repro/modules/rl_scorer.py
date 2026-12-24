"""Plan B Hybrid 5-Seed Ensemble Scorer & Persistent polyBERT Encoder for RL_PPO.

Model selection (based on our leak-free 5-seed formula+y Group Split benchmark):
  - Tg:                 polyBERT MLP 5-seed ensemble (seeds: 525, 42, 123, 2023, 2024)
  - Strength:           polyBERT MLP 5-seed ensemble (seeds: 331, 42, 123, 2023, 2024)
  - Transmittance(400): polyBERT MLP 5-seed ensemble (seeds: 825, 42, 123, 2023, 2024; sigmoid=True)
  - CTE:                Descriptors MLP 5-seed ensemble (seeds: 854, 42, 123, 2023, 2024)
                        with targeted 66-feature 2D Mordred extractor
  - SA Score:           RDKit Ertl SA score using cached fpscores.pkl.gz

Reward formula (verified exact match to DAPiGen Summary_50000.csv):
  Reward = (c * (1 + S_cte + S_strength + S_tg + S_sa)) / 5
  where c = clip(transmittance / 100.0, 0.0, 1.0)
"""

from dataclasses import dataclass
from functools import lru_cache
import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from mordred import Calculator, descriptors as mordred_descriptors
from mordred.error import Error as MordredError
from mordred.error import Missing as MordredMissing
from rdkit import Chem
from transformers import AutoModel, AutoTokenizer

from repro.modules.mlp_network import MLPModel
from repro.modules.polybert_embedder import mean_pooling
from repro.modules.rl_chemutils import calculate_sa_score, load_fpscores

REPRO_DIR = Path(__file__).resolve().parent.parent

DEFAULT_SEEDS = {
    "tg": [525, 42, 123, 2023, 2024],
    "cte": [854, 42, 123, 2023, 2024],
    "strength": [331, 42, 123, 2023, 2024],
    "transmittance": [825, 42, 123, 2023, 2024],
}


# ---------------------------------------------------------------------------
# Sub-score & Paper Reward functions
# ---------------------------------------------------------------------------


def score_cte(cte: float) -> float:
    val = math.fabs(float(cte))
    if val == 0.0:
        return 1.0
    if val >= 80.0:
        return 0.0
    return 1.0 - val / 80.0


def score_strength(strength: float) -> float:
    val = float(strength)
    if val > 500.0:
        return 1.0
    if val <= 30.0:
        return 0.0
    return (val - 30.0) / 440.0


def score_tg(tg: float) -> float:
    val = float(tg)
    if val > 600.0:
        return 1.0
    if val <= 100.0:
        return 0.0
    return (val - 100.0) / 500.0


def score_sa(sa_value: float) -> float:
    val = float(sa_value)
    if val < 2.0:
        return 1.0
    if val >= 5.0:
        return 0.0
    return 1.0 - (val - 2.0) / 3.0


def compute_paper_reward(
    transmittance: float,
    cte: float,
    strength: float,
    tg: float,
    sa_value: float,
) -> Tuple[float, Dict[str, float]]:
    """Compute the verified DAPiGen paper reward: c * (1 + S_cte + S_str + S_tg + S_sa) / 5."""
    coef = max(0.0, min(1.0, float(transmittance) / 100.0))
    s_cte = score_cte(cte)
    s_str = score_strength(strength)
    s_tg = score_tg(tg)
    s_sa = score_sa(sa_value)
    reward = round((coef + coef * (s_cte + s_str + s_tg + s_sa)) / 5.0, 4)
    parts = {
        "coef_trans": coef,
        "score_cte": s_cte,
        "score_strength": s_str,
        "score_tg": s_tg,
        "score_sa": s_sa,
    }
    return reward, parts


# ---------------------------------------------------------------------------
# Persistent polyBERT Encoder (loads model once, with LRU cache for SMILES)
# ---------------------------------------------------------------------------


class PolyBERTEncoder:
    """In-memory polyBERT encoder with optional LRU caching for fast RL steps."""

    def __init__(self, model_dir: Path, device: Optional[str] = None, cache_size: int = 8192):
        self.model_dir = Path(model_dir)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModel.from_pretrained(str(self.model_dir)).to(self.device)
        self.model.eval()

        @lru_cache(maxsize=cache_size)
        def _cached_single(smi: str) -> bytes:
            vec = self._encode_batch_raw([smi])[0]
            return vec.tobytes()

        self._cached_single = _cached_single

    def _encode_batch_raw(self, smiles_list: Sequence[str]) -> np.ndarray:
        encoded = self.tokenizer(list(smiles_list), padding=True, truncation=True, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            out = self.model(**encoded)
            fp = mean_pooling(out, encoded["attention_mask"]).detach().cpu().numpy()
        return fp.astype(np.float32)

    def encode_one(self, smiles: str) -> np.ndarray:
        raw = self._cached_single(smiles)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def encode_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        if len(smiles_list) == 1:
            return self.encode_one(smiles_list[0])[None, :]
        return self._encode_batch_raw(smiles_list)


# ---------------------------------------------------------------------------
# Targeted 66-feature 2D Mordred Extractor for CTE
# ---------------------------------------------------------------------------


class MordredCTEExtractor:
    """Computes only the exact 66 2D Mordred descriptors needed by the CTE MLP."""

    def __init__(self, cte_csv_path: Path):
        self.cte_csv_path = Path(cte_csv_path)
        header_df = pd.read_csv(self.cte_csv_path, nrows=1)
        self.feature_names: List[str] = list(header_df.columns[4:])

        full_calc = Calculator(mordred_descriptors, ignore_3D=True)
        name_to_desc = {str(d): d for d in full_calc.descriptors}

        selected = []
        missing_names = []
        for col in self.feature_names:
            desc = name_to_desc.get(col)
            if desc is None:
                missing_names.append(col)
            else:
                selected.append(desc)

        if missing_names:
            raise ValueError(f"Could not resolve Mordred descriptors: {missing_names}")

        self.calc = Calculator(selected, ignore_3D=True)
        # Verify order matches feature_names exactly
        calc_names = [str(d) for d in self.calc.descriptors]
        if calc_names != self.feature_names:
            # Build reorder map in case Calculator deduplicates/reorders internally
            idx_map = {name: i for i, name in enumerate(calc_names)}
            self._order = [idx_map[name] for name in self.feature_names]
        else:
            self._order = None

    def extract(self, smiles: str) -> Optional[np.ndarray]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        try:
            res = self.calc(mol)
            raw_vals = list(res.values())
        except Exception:
            return None

        if self._order is not None:
            raw_vals = [raw_vals[i] for i in self._order]

        out = np.empty(len(self.feature_names), dtype=np.float32)
        for i, v in enumerate(raw_vals):
            if isinstance(v, (MordredMissing, MordredError)):
                return None
            try:
                fv = float(v)
            except Exception:
                return None
            if not math.isfinite(fv):
                return None
            out[i] = fv
        return out


# ---------------------------------------------------------------------------
# Score Result & Plan B Hybrid 5-Seed Scorer
# ---------------------------------------------------------------------------


@dataclass
class ScoreResult:
    smiles: str
    transmittance: float
    cte: float
    strength: float
    tg: float
    sa_score: float
    reward: float
    transmittance_std: float
    cte_std: float
    strength_std: float
    tg_std: float
    valid: bool = True
    fail_reason: str = ""


class HybridPlanBScorer:
    """In-memory Plan B scorer: polyBERT (Tg, Strength, Transmittance) + Descriptors (CTE).

    All 4 properties use 5-seed Group Split ensembles; both mean and std are returned.
    """

    def __init__(
        self,
        repro_dir: Path = REPRO_DIR,
        encoder: Optional[PolyBERTEncoder] = None,
        device: Optional[str] = None,
        seeds: Optional[Dict[str, List[int]]] = None,
    ):
        self.repro_dir = Path(repro_dir)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.seeds = seeds or DEFAULT_SEEDS

        model_dir = self.repro_dir / "models" / "polybert"
        self.encoder = encoder if encoder is not None else PolyBERTEncoder(model_dir, device=str(self.device))

        cte_csv = self.repro_dir / "data" / "descriptors" / "cte_descriptors_ridge_origin.csv"
        self.cte_extractor = MordredCTEExtractor(cte_csv)

        fpscores_path = self.repro_dir / "data" / "rl_ppo" / "fpscores.pkl.gz"
        self.fp_scores = load_fpscores(fpscores_path)

        # Load 5-seed ensembles into memory once
        self.polybert_ensembles: Dict[str, List[Tuple[MLPModel, object]]] = {
            "tg": self._load_polybert_ensemble("tg", sigmoid=False),
            "strength": self._load_polybert_ensemble("strength", sigmoid=False),
            "transmittance": self._load_polybert_ensemble("transmittance", sigmoid=True),
        }
        self.cte_ensemble: List[Tuple[MLPModel, object, object]] = self._load_cte_descriptors_ensemble()

    def _load_polybert_ensemble(self, prop: str, sigmoid: bool) -> List[Tuple[MLPModel, object]]:
        base_dir = self.repro_dir / "outputs" / "polyBERT" / prop / "out_group_formula_value_5seed"
        ensemble = []
        net_params = {
            "input_dim": 600,
            "active_function": 0,
            "num_hidden": 2,
            "hidden_dim": 64,
            "dropout": 0.0,
            "sigmoid": sigmoid,
            "device": str(self.device),
        }
        for seed in self.seeds[prop]:
            seed_dir = base_dir / f"seed_{seed}"
            ckpt_path = seed_dir / f"best_{prop}_polybert.pt"
            scaler_path = seed_dir / f"{prop}_scaler.pkl"
            model = MLPModel(net_params).to(self.device)
            state = torch.load(str(ckpt_path), map_location=self.device)
            model.load_state_dict(state, strict=True)
            model.eval()
            with open(scaler_path, "rb") as f:
                y_scaler = pickle.load(f)
            ensemble.append((model, y_scaler))
        return ensemble

    def _load_cte_descriptors_ensemble(self) -> List[Tuple[MLPModel, object, object]]:
        base_dir = self.repro_dir / "outputs" / "Descriptors" / "cte" / "out_group_formula_value_5seed"
        ensemble = []
        net_params = {
            "input_dim": len(self.cte_extractor.feature_names),
            "active_function": 0,
            "num_hidden": 2,
            "hidden_dim": 64,
            "dropout": 0.0,
            "sigmoid": False,
            "device": str(self.device),
        }
        for seed in self.seeds["cte"]:
            seed_dir = base_dir / f"seed_{seed}"
            ckpt_path = seed_dir / "best_cte_descriptors.pt"
            scaler_path = seed_dir / "cte_scaler.pkl"
            model = MLPModel(net_params).to(self.device)
            state = torch.load(str(ckpt_path), map_location=self.device)
            model.load_state_dict(state, strict=True)
            model.eval()
            with open(scaler_path, "rb") as f:
                scalers = pickle.load(f)
            ensemble.append((model, scalers["x_scaler"], scalers["y_scaler"]))
        return ensemble

    def _predict_polybert_prop(self, prop: str, emb_tensor: torch.Tensor) -> Tuple[float, float]:
        preds = []
        with torch.no_grad():
            for model, y_scaler in self.polybert_ensembles[prop]:
                raw_out = model(emb_tensor).detach().cpu().numpy().reshape(-1)[0]
                val = float(y_scaler.ReScaler(raw_out))
                preds.append(val)
        arr = np.asarray(preds, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

    def _predict_cte(self, x_raw: np.ndarray) -> Tuple[float, float]:
        preds = []
        x_2d = x_raw.reshape(1, -1)
        with torch.no_grad():
            for model, x_scaler, y_scaler in self.cte_ensemble:
                x_scaled = x_scaler.transform(x_2d).astype(np.float32)
                t_in = torch.from_numpy(x_scaled).to(self.device)
                raw_out = model(t_in).detach().cpu().numpy().reshape(-1)[0]
                val = float(y_scaler.ReScaler(raw_out))
                preds.append(val)
        arr = np.asarray(preds, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

    def score_smiles(self, smiles: str) -> ScoreResult:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ScoreResult(
                smiles=smiles,
                transmittance=0.0, cte=0.0, strength=0.0, tg=0.0, sa_score=10.0, reward=0.0,
                transmittance_std=0.0, cte_std=0.0, strength_std=0.0, tg_std=0.0,
                valid=False, fail_reason="invalid_mol",
            )

        # Canonicalize to match training preprocessing
        canon_smi = Chem.MolToSmiles(mol)

        # Extract 66-dim Mordred descriptors for CTE
        cte_vec = self.cte_extractor.extract(canon_smi)
        if cte_vec is None:
            return ScoreResult(
                smiles=canon_smi,
                transmittance=0.0, cte=0.0, strength=0.0, tg=0.0, sa_score=10.0, reward=0.0,
                transmittance_std=0.0, cte_std=0.0, strength_std=0.0, tg_std=0.0,
                valid=False, fail_reason="mordred_cte_failed",
            )

        # polyBERT embedding (shared with RL env encoder)
        emb = self.encoder.encode_one(canon_smi)
        emb_t = torch.from_numpy(emb).unsqueeze(0).to(self.device)

        trans_mean, trans_std = self._predict_polybert_prop("transmittance", emb_t)
        str_mean, str_std = self._predict_polybert_prop("strength", emb_t)
        tg_mean, tg_std = self._predict_polybert_prop("tg", emb_t)
        cte_mean, cte_std = self._predict_cte(cte_vec)
        sa_val = calculate_sa_score(mol, self.fp_scores)

        trans_r = round(trans_mean, 2)
        cte_r = round(cte_mean, 2)
        str_r = round(str_mean, 2)
        tg_r = round(tg_mean, 2)
        sa_r = round(sa_val, 2)

        reward, _ = compute_paper_reward(trans_r, cte_r, str_r, tg_r, sa_r)

        return ScoreResult(
            smiles=canon_smi,
            transmittance=trans_r,
            cte=cte_r,
            strength=str_r,
            tg=tg_r,
            sa_score=sa_r,
            reward=reward,
            transmittance_std=round(trans_std, 3),
            cte_std=round(cte_std, 3),
            strength_std=round(str_std, 3),
            tg_std=round(tg_std, 3),
            valid=True,
            fail_reason="",
        )

    def score_many(self, smiles_list: Sequence[str]) -> List[ScoreResult]:
        return [self.score_smiles(s) for s in smiles_list]

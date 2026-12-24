"""Self-contained Gym environment for DAPiGen RL_PPO polyimide generation.

Faithfully mirrors RL_PPO/moldr/env.py (PIEnvValueMax) while keeping the
polyBERT encoder and Plan B 5-seed scorer resident in memory for fast rollouts.
"""

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gym
import numpy as np
import pandas as pd
from gym.utils import seeding
from rdkit import Chem

from repro.modules.rl_chemutils import brics_build, clean_smiles, generate_pi, get_mol, get_smiles
from repro.modules.rl_scorer import HybridPlanBScorer, PolyBERTEncoder, REPRO_DIR, ScoreResult

DEFAULT_BASE_DIANHYDRIDE = "[16*]c1ccc2c(c1)C(=O)OC2=O"
DEFAULT_BASE_DIAMINE = "[16*]c1ccc(N)cc1"


def load_building_blocks(repro_dir: Path = REPRO_DIR) -> Tuple[List[str], List[str]]:
    rl_data = Path(repro_dir) / "data" / "rl_ppo"
    da = pd.read_csv(rl_data / "blocks_dianhydride.csv")["block"].astype(str).tolist()
    dm = pd.read_csv(rl_data / "blocks_diamine.csv")["block"].astype(str).tolist()
    return da, dm


def make_env_config(
    repro_dir: Path = REPRO_DIR,
    length: int = 60,
    step_length: int = 5,
    base_smiles_dianhydride: str = DEFAULT_BASE_DIANHYDRIDE,
    base_smiles_diamine: str = DEFAULT_BASE_DIAMINE,
    device: str = "cpu",
    scorer: Optional[HybridPlanBScorer] = None,
) -> Dict[str, Any]:
    da_blocks, dm_blocks = load_building_blocks(repro_dir)
    return {
        "REPRO_DIR": str(Path(repro_dir).resolve()),
        "BUILDING_BLOCKS_DIANHYDRIDE": da_blocks,
        "BUILDING_BLOCKS_DIAMINE": dm_blocks,
        "BASE_SMILES_DIANHYDRIDE": base_smiles_dianhydride,
        "BASE_SMILES_DIAMINE": base_smiles_diamine,
        "LENGTH": int(length),
        "STEP_LENGTH": int(step_length),
        "DEVICE": device,
        "SCORER": scorer,
    }


class PIEnvValueMax(gym.Env):
    """Polyimide BRICS assembly environment compatible with Ray RLlib PPO."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__()
        self.repro_dir = Path(env_config.get("REPRO_DIR", REPRO_DIR))
        self.building_blocks_dianhydride: List[str] = env_config["BUILDING_BLOCKS_DIANHYDRIDE"]
        self.building_blocks_diamine: List[str] = env_config["BUILDING_BLOCKS_DIAMINE"]
        self.action_space_dianhydride = gym.spaces.Discrete(len(self.building_blocks_dianhydride))
        self.action_space_diamine = gym.spaces.Discrete(len(self.building_blocks_diamine))
        self.action_space = gym.spaces.Tuple([self.action_space_dianhydride, self.action_space_diamine])

        high = np.full(1200, np.finfo(np.float32).max, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-high, high, dtype=np.float32)

        self.length = int(env_config.get("LENGTH", 60))
        self.step_length = int(env_config.get("STEP_LENGTH", 5))
        self._base_smiles_dianhydride = env_config.get("BASE_SMILES_DIANHYDRIDE", DEFAULT_BASE_DIANHYDRIDE)
        self._base_smiles_diamine = env_config.get("BASE_SMILES_DIAMINE", DEFAULT_BASE_DIAMINE)

        device = env_config.get("DEVICE", "cpu")
        if device == "cpu" and env_config.get("CPU_SINGLE_THREAD", False):
            import torch
            torch.set_num_threads(1)
        provided_scorer = env_config.get("SCORER", None)
        if provided_scorer is not None:
            self.scorer: HybridPlanBScorer = provided_scorer
            self.encoder: PolyBERTEncoder = provided_scorer.encoder
        else:
            model_dir = self.repro_dir / "models" / "polybert"
            self.encoder = PolyBERTEncoder(model_dir, device=device)
            self.scorer = HybridPlanBScorer(self.repro_dir, encoder=self.encoder, device=device)

        self.dianhydride_pattern = Chem.MolFromSmarts("[#8]=[#6]1[#6][#6][#6](=[#8])[#8]1")
        self.diamine_pattern = Chem.MolFromSmarts("[#7H2]")

        self.np_random, _ = seeding.np_random(None)
        self._reset_tracking()

    def _reset_tracking(self):
        self.env_step = 0
        self.flag_dianhydride = False
        self.flag_diamine = False
        self.PI = "None"
        self.dianhydride_final = "None"
        self.diamine_final = "None"
        self.transmittance = 0.0
        self.cte = 0.0
        self.strength = 0.0
        self.tg = 0.0
        self.SaScore = 0.0
        self.transmittance_std = 0.0
        self.cte_std = 0.0
        self.strength_std = 0.0
        self.tg_std = 0.0
        self.fail_reason = ""

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def _encode_pair(self, smi_da: str, smi_dm: str) -> np.ndarray:
        v_da = self.encoder.encode_one(smi_da)
        v_dm = self.encoder.encode_one(smi_dm)
        return np.concatenate((v_da, v_dm)).astype(np.float32)

    def reset(self) -> np.ndarray:
        self.base_smiles_dianhydride = copy.deepcopy(self._base_smiles_dianhydride)
        self.base_smiles_diamine = copy.deepcopy(self._base_smiles_diamine)
        self._reset_tracking()
        return self._encode_pair(
            clean_smiles(self.base_smiles_dianhydride),
            clean_smiles(self.base_smiles_diamine),
        )

    def _reassemble(self, action: Tuple[int, int]) -> Tuple[List[str], List[str]]:
        action_da, action_dm = int(action[0]), int(action[1])

        if self.flag_dianhydride:
            smiles_da = [self.base_smiles_dianhydride]
        else:
            block_da = self.building_blocks_dianhydride[action_da]
            if "*" not in block_da:
                smiles_da = [block_da]
            else:
                m_base = get_mol(self.base_smiles_dianhydride)
                m_blk = get_mol(block_da)
                if m_base is None or m_blk is None:
                    smiles_da = []
                else:
                    gen_mols = list(
                        brics_build([m_base, m_blk], onlyCompleteMols=False, scrambleReagents=False, maxDepth=0)
                    )
                    smiles_da = [get_smiles(m) for m in gen_mols]

        if self.flag_diamine:
            smiles_dm = [self.base_smiles_diamine]
        else:
            block_dm = self.building_blocks_diamine[action_dm]
            if "*" not in block_dm:
                smiles_dm = [block_dm]
            else:
                m_base = get_mol(self.base_smiles_diamine)
                m_blk = get_mol(block_dm)
                if m_base is None or m_blk is None:
                    smiles_dm = []
                else:
                    gen_mols = list(
                        brics_build([m_base, m_blk], onlyCompleteMols=False, scrambleReagents=False, maxDepth=0)
                    )
                    smiles_dm = [get_smiles(m) for m in gen_mols]

        return smiles_da, smiles_dm

    def _is_done(self) -> bool:
        m_da = get_mol(self.base_smiles_dianhydride)
        m_dm = get_mol(self.base_smiles_diamine)
        if m_da is None or m_dm is None:
            self.fail_reason = "invalid_intermediate"
            return True
        if len(m_da.GetAtoms()) + len(m_dm.GetAtoms()) > self.length:
            self.fail_reason = "length_exceeded"
            return True
        if self.env_step > self.step_length:
            self.fail_reason = "max_step_exceeded"
            return True
        return False

    def step(self, action) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.env_step += 1
        self.prev_action = (int(action[0]), int(action[1]))

        smiles_da, smiles_dm = self._reassemble(self.prev_action)
        infos: Dict[str, Any] = {
            "prev_action": self.prev_action,
        }
        if not smiles_da or not smiles_dm:
            self.fail_reason = "brics_no_product"
            return np.zeros(1200, dtype=np.float32), 0.0, True, infos

        dianhydride: List[str] = []
        diamine: List[str] = []

        for s in smiles_da:
            if "*" not in s:
                m = get_mol(s)
                if m is not None and len(m.GetSubstructMatches(self.dianhydride_pattern)) == 2:
                    self.flag_dianhydride = True
                    dianhydride.append(s)
        if not self.flag_dianhydride:
            smiles_da = [s for s in smiles_da if "*" in s]
            if not smiles_da:
                self.fail_reason = "dianhydride_dead_end"
                return np.zeros(1200, dtype=np.float32), 0.0, True, infos

        for s in smiles_dm:
            if "*" not in s:
                m = get_mol(s)
                if m is not None and len(m.GetSubstructMatches(self.diamine_pattern)) == 2:
                    self.flag_diamine = True
                    diamine.append(s)
        if not self.flag_diamine:
            smiles_dm = [s for s in smiles_dm if "*" in s]
            if not smiles_dm:
                self.fail_reason = "diamine_dead_end"
                return np.zeros(1200, dtype=np.float32), 0.0, True, infos

        # Both monomers completed -> react to PI and score
        if self.flag_dianhydride and self.flag_diamine:
            gen_pi: List[Tuple[str, int, int]] = []
            for idx1, reac1 in enumerate(dianhydride):
                for idx2, reac2 in enumerate(diamine):
                    try:
                        pi_smi = generate_pi(reac1, reac2)
                        if pi_smi:
                            gen_pi.append((pi_smi, idx1, idx2))
                    except Exception:
                        pass
            if not gen_pi:
                self.fail_reason = "polymerization_failed"
                return np.zeros(1200, dtype=np.float32), 0.0, True, infos

            results: List[ScoreResult] = self.scorer.score_many([item[0] for item in gen_pi])
            rewards = np.array([r.reward for r in results], dtype=np.float64)
            best_idx = int(np.argmax(rewards))
            best = results[best_idx]

            if not best.valid:
                self.fail_reason = best.fail_reason or "scorer_failed"
                return np.zeros(1200, dtype=np.float32), 0.0, True, infos

            self.PI = best.smiles
            self.dianhydride_final = dianhydride[gen_pi[best_idx][1]]
            self.diamine_final = diamine[gen_pi[best_idx][2]]
            self.transmittance = best.transmittance
            self.cte = best.cte
            self.strength = best.strength
            self.tg = best.tg
            self.SaScore = best.sa_score
            self.transmittance_std = best.transmittance_std
            self.cte_std = best.cte_std
            self.strength_std = best.strength_std
            self.tg_std = best.tg_std
            self.fail_reason = ""

            obs = self._encode_pair(self.dianhydride_final, self.diamine_final)
            return obs, float(best.reward), True, infos

        # Intermediate step: pick random candidate among generated intermediates
        if self.flag_dianhydride and not self.flag_diamine:
            self.base_smiles_dianhydride = str(self.np_random.choice(dianhydride))
            self.base_smiles_diamine = str(self.np_random.choice(smiles_dm))
            obs = self._encode_pair(self.base_smiles_dianhydride, clean_smiles(self.base_smiles_diamine))
        elif not self.flag_dianhydride and self.flag_diamine:
            self.base_smiles_dianhydride = str(self.np_random.choice(smiles_da))
            self.base_smiles_diamine = str(self.np_random.choice(diamine))
            obs = self._encode_pair(clean_smiles(self.base_smiles_dianhydride), self.base_smiles_diamine)
        else:
            self.base_smiles_dianhydride = str(self.np_random.choice(smiles_da))
            self.base_smiles_diamine = str(self.np_random.choice(smiles_dm))
            obs = self._encode_pair(
                clean_smiles(self.base_smiles_dianhydride),
                clean_smiles(self.base_smiles_diamine),
            )

        done = self._is_done()
        return obs, 0.0, done, infos

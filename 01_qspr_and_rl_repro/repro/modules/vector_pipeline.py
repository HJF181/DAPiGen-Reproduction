import numpy as np
import torch
from torch.utils.data import Dataset

from .metrics import Metrics


class VectorDataset(Dataset):
    """Map-style dataset holding feature vectors, scalar targets, and canonical SMILES."""

    def __init__(self, vectors, values, smiles):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.values = torch.tensor(np.asarray(values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
        self.smiles = list(smiles)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        return self.vectors[idx], self.values[idx], self.smiles[idx]


def collate_vectors(samples):
    vectors, targets, smiles = map(list, zip(*samples))
    vec_arr = np.asarray(vectors, dtype=np.float32)
    targets_t = torch.stack(targets, dim=0)
    return vec_arr, targets_t, smiles


class VectorPreFetch(object):
    def __init__(self, train_loader, val_loader, test_loader, raw_loader):
        self.train_vector_list, self.train_targets_list, self.train_smiles_list, self.train_iter = self._pack(train_loader)
        self.val_vector_list, self.val_targets_list, self.val_smiles_list, self.val_iter = self._pack(val_loader)
        self.test_vector_list, self.test_targets_list, self.test_smiles_list, self.test_iter = self._pack(test_loader)
        self.all_vector_list, self.all_targets_list, self.all_smiles_list, self.all_iter = self._pack(raw_loader)

    @staticmethod
    def _pack(loader):
        v_list, t_list, s_list, it_list = [], [], [], []
        for idx, (vec, tgt, smi) in enumerate(loader):
            v_list.append(vec)
            t_list.append(tgt)
            s_list.append(smi)
            it_list.append(idx)
        return v_list, t_list, s_list, it_list


def train_epoch_vec(model, optimizer, scaling, iters, vectors, targets):
    model.train()
    score_list, target_list = [], []
    epoch_loss = 0.0
    for i in iters:
        vec = torch.from_numpy(vectors[i]).to(device="cuda", dtype=torch.float32)
        tgt = targets[i].to(device="cuda", dtype=torch.float32)
        optimizer.zero_grad()
        score = model(vec)
        loss = model.loss(score, tgt)
        loss.backward()
        optimizer.step()
        score_list.append(score.detach())
        target_list.append(tgt.detach())
        epoch_loss += float(loss.detach().item())
    score_all = torch.cat(score_list, dim=0).cpu()
    target_all = torch.cat(target_list, dim=0).cpu()
    epoch_metrics = Metrics(scaling.ReScaler(target_all), scaling.ReScaler(score_all), p=1)
    return model, epoch_loss, epoch_metrics


def evaluate_vec(model, scaling, iters, vectors, targets, smiles, flag=False):
    model.eval()
    score_list, target_list = [], []
    epoch_loss = 0.0
    with torch.no_grad():
        for i in iters:
            vec = torch.from_numpy(vectors[i]).to(device="cuda", dtype=torch.float32)
            tgt = targets[i].to(device="cuda", dtype=torch.float32)
            score = model(vec)
            loss = model.loss(score, tgt)
            score_list.append(score)
            target_list.append(tgt)
            epoch_loss += float(loss.item())
    score_all = torch.cat(score_list, dim=0).cpu()
    target_all = torch.cat(target_list, dim=0).cpu()
    predict = scaling.ReScaler(score_all)
    true = scaling.ReScaler(target_all)
    epoch_metrics = Metrics(true, predict, p=1)
    if flag:
        return epoch_loss, epoch_metrics, predict, true, smiles
    return epoch_loss, epoch_metrics

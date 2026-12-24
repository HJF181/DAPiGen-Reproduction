from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def embed_smiles_polybert(smiles_list, model_dir, cache_path=None, batch_size=64, device="cuda"):
    """Compute (or load cached) 600-dim polyBERT embeddings with exact mean pooling."""
    if cache_path is not None:
        cache_p = Path(cache_path)
        if cache_p.exists():
            arr = np.load(cache_p)
            if arr.shape[0] == len(smiles_list):
                return arr.astype(np.float32)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir)).to(device)
    model.eval()

    chunks = []
    with torch.no_grad():
        for start in range(0, len(smiles_list), batch_size):
            batch = list(smiles_list[start:start + batch_size])
            encoded = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            out = model(**encoded)
            fp = mean_pooling(out, encoded["attention_mask"]).detach().cpu().numpy()
            chunks.append(fp)

    arr = np.vstack(chunks).astype(np.float32)
    if cache_path is not None:
        cache_p = Path(cache_path)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_p, arr)
    return arr

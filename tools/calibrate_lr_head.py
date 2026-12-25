#!/usr/bin/env python3
"""Factors of the target's LM head shortlist (NI_V8_LOWRANK, Qwen35::build_lr_head) from real hidden states.

  python tools/calibrate_lr_head.py <mlx model> <texts.json> <out.bin> [rank=768]

texts.json: a list of [prompt ids, reply ids]. The engine logs the path it looks for (<out.bin>) when the file is
missing. Needs mlx_lm. Best rank-r map for inputs x with second moment C = mean(x x^T): with C = R^T R, Q the top
eigenvectors of R W^T W R^T, A = R^-1 Q and P = R^T Q; the file holds A^T then P^T, [r][K] fp32 each.
"""
import json, sys
import mlx.core as mx
import numpy as np
from mlx_lm import load


def hidden(model, texts):
    out = []
    for prompt, reply in texts:
        ids = prompt + reply
        for i in range(0, len(ids), 1024):
            h = model.model(mx.array([ids[i:i + 1024]]))[0].astype(mx.float32)
            mx.eval(h)
            out.append(np.array(h[max(0, len(prompt) - 1 - i):]))
    return np.concatenate(out)


def head(model):
    h = getattr(model, "lm_head", None) or model.model.embed_tokens
    return mx.dequantize(h.weight, h.scales, h.biases, h.group_size, h.bits).astype(mx.float32)


def factors(X, W, r, ridge=0.05):
    K = W.shape[1]
    G = np.array(W.T @ W).astype(np.float64)
    C = X.T.astype(np.float64) @ X / len(X)
    C += np.eye(K) * np.trace(C) / K * ridge
    R = np.linalg.cholesky(C).T
    _, Z = np.linalg.eigh(R @ G @ R.T)
    Z = Z[:, ::-1][:, :r]
    return np.linalg.solve(R, Z), R.T @ Z


if __name__ == "__main__":
    m, _ = load(sys.argv[1])
    m = getattr(m, "language_model", m)
    X = hidden(m, json.load(open(sys.argv[2])))
    A, P = factors(X, head(m), int(sys.argv[4]) if len(sys.argv) > 4 else 768)
    with open(sys.argv[3], "wb") as f:
        A.T.astype(np.float32).tofile(f)
        P.T.astype(np.float32).tofile(f)
    print(f"{len(X)} rows, rank {A.shape[1]} -> {sys.argv[3]}")

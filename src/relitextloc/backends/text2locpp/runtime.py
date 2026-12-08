"""Frozen preparation/loading primitives. Imported only during explicit inference."""
from __future__ import annotations
import hashlib
import json
import random
from copy import deepcopy
import numpy as np
import torch
import torch_geometric.transforms as T
from nltk.tokenize.punkt import PunktSentenceTokenizer
from .types import Object3d
from .points import batch_object_points
from .args import parse_arguments
from . import language_encoder
from .cell_retrieval import CellRetrievalNetwork
from .cross_matcher import CrossMatch
from .config import KNOWN_CLASS, COLOR_NAMES
from .fixed_fps import FPSRecorder, install_fine_only_fixed_fps

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def strict_task_load(model, checkpoint):
    expected = model.state_dict()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    allowed = {key for key in expected if ".llm_model." in key}
    missing, unexpected = set(expected) - set(saved), set(saved) - set(expected)
    bad_shape = {key for key in set(expected) & set(saved) if expected[key].shape != saved[key].shape}
    if missing != allowed or unexpected or bad_shape:
        raise RuntimeError({"missing_not_t5": sorted(missing - allowed), "unexpected": sorted(unexpected), "shape": sorted(bad_shape)})
    merged = dict(saved)
    for key in allowed:
        merged[key] = expected[key]
    model.load_state_dict(merged, strict=True)
    return {"saved_keys": len(saved), "t5_filled_keys": len(allowed)}

def jhash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def prepare(query_id, cell, transform, pad_size):
    seed = int.from_bytes(hashlib.sha256(f"ReliTextLoc-P1E-fine-input-v1|{query_id}|{cell.id}".encode()).digest()[:8], "big") % (2 ** 32)
    state = np.random.get_state(); np.random.seed(seed)
    try:
        copied = deepcopy(cell); objects = copied.objects[:pad_size]
        while len(objects) < pad_size:
            objects.append(Object3d.create_padding())
        points = batch_object_points(objects, transform)
    finally:
        np.random.set_state(state)
    return objects, points, seed

def run_fine(fine, recorder, query_id, text, cell_ids, cells, transform, args):
    objects, points, seeds = [], [], []
    for cid in cell_ids:
        obj, pts, seed = prepare(query_id, cells[cid], transform, args.pad_size)
        objects.append(obj); points.append(pts); seeds.append(seed)
    recorder.begin(cell_ids)
    out = fine(objects, [text] * len(cell_ids), points)
    fps = recorder.finish()
    if isinstance(out, tuple):
        out = out[0]
    values = out.detach().cpu().numpy()
    rows = []
    for i, cid in enumerate(cell_ids):
        cell = cells[cid]; local = np.asarray(values[i], dtype=np.float64)
        world = np.asarray(cell.bbox_w[:2], dtype=np.float64) + local * float(cell.cell_size)
        rows.append({"cell_id": cid, "local_xy": local.tolist(), "world_xy": world.tolist(),
                     "valid": bool(np.isfinite(local).all() and np.isfinite(world).all()),
                     "input_seed": seeds[i], "fps_sha256": jhash([x for x in fps if x["cell_id"] == cid])})
    return rows


def make_args(data_root, t5, coarse, fine):
    # Exact argument vector from p1b_run_native_k5.make_args, with explicit argv.
    return parse_arguments([
        "--base_path", str(data_root), "--path_coarse", str(coarse),
        "--path_fine", str(fine), "--top_k", "5", "--threshs", "5", "10", "15",
        "--use_features", "class", "color", "position", "num", "--configs", "kitti360",
        "--no_pc_augment", "--no_pc_augment_fine", "--hint_type", "-1", "--text_mode", "0",
        "--hungging_model", str(t5), "--fine_hungging_model", str(t5),
        "--intra_module_num_layers", "1", "--inter_module_num_layers", "1",
        "--pointnet_path", "", "--batch_size", "1", "--pointnet_numpoints", "256", "--pad_size", "16",
    ])


def setup(data_root, t5, coarse_path, fine_path):
    set_seed(20260920)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    language_encoder.text_tokenize.sent_tokenize = PunktSentenceTokenizer().tokenize
    args = make_args(data_root, t5, coarse_path, fine_path)
    return args, T.FixedPoints(256)


def load_coarse(args, checkpoint):
    model = CellRetrievalNetwork(KNOWN_CLASS, COLOR_NAMES, args)
    info = strict_task_load(model, checkpoint)
    return model.cuda().eval(), info


def load_fine(args, checkpoint):
    model = CrossMatch(KNOWN_CLASS, COLOR_NAMES, args)
    info = strict_task_load(model, checkpoint)
    model.cuda().eval()
    recorder = FPSRecorder()
    installed = install_fine_only_fixed_fps(model, recorder)
    return model, recorder, installed, info

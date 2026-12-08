"""Fine-model-only fixed-FPS adapter and read-only FPS instrumentation."""

from __future__ import annotations

import hashlib
import json
import types

import torch
import torch_geometric.nn as gnn


def _hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _local_indices(batch: torch.Tensor, subset: torch.Tensor):
    """Convert batch-global selected indices to ordered per-object local indices."""
    batch_cpu = batch.detach().cpu().to(torch.long)
    subset_cpu = subset.detach().cpu().to(torch.long)
    selected_batch = batch_cpu[subset_cpu]
    rows = []
    for object_id in torch.unique(batch_cpu, sorted=True).tolist():
        source = torch.nonzero(batch_cpu == object_id, as_tuple=False).flatten()
        picked = subset_cpu[selected_batch == object_id]
        local = torch.searchsorted(source, picked)
        if not torch.equal(source[local], picked):
            raise RuntimeError("FPS subset is not contained in its source object")
        rows.append({"object_batch_id": int(object_id), "local_indices": local.tolist()})
    return rows


class FPSRecorder:
    """Record the three PointNet++ FPS calls made for each fine candidate."""

    def __init__(self):
        self.active = False
        self.candidate_ids = []
        self.candidate_index = 0
        self.records = []

    def begin(self, candidate_ids):
        if self.active:
            raise RuntimeError("FPS recorder already active")
        self.active = True
        self.candidate_ids = list(candidate_ids)
        self.candidate_index = 0
        self.records = []

    def record(self, layer_name, batch, subset):
        if not self.active or self.candidate_index >= len(self.candidate_ids):
            raise RuntimeError("unexpected instrumented FPS call")
        rows = _local_indices(batch, subset)
        self.records.append({
            "candidate_index": self.candidate_index,
            "cell_id": self.candidate_ids[self.candidate_index],
            "callsite": f"fine_model.object_encoder.pointnet.{layer_name}",
            "local_indices_by_object": rows,
            "local_indices_sha256": _hash(rows),
        })
        if layer_name == "sa3":
            self.candidate_index += 1

    def finish(self):
        if not self.active:
            raise RuntimeError("FPS recorder not active")
        expected = len(self.candidate_ids) * 3
        if self.candidate_index != len(self.candidate_ids) or len(self.records) != expected:
            raise RuntimeError({"fps_records": len(self.records), "expected": expected})
        result = list(self.records)
        self.active = False
        self.candidate_ids = []
        self.records = []
        return result


def install_fine_only_fixed_fps(fine_model, recorder: FPSRecorder):
    """Bind fixed-FPS forwards to this fine model instance only."""
    pointnet = fine_model.object_encoder.pointnet

    def make_forward(layer_name):
        def forward(layer, x, pos, batch):
            subset = gnn.fps(pos, batch, layer.ratio, random_start=False)
            recorder.record(layer_name, batch, subset)
            sparse, dense = gnn.radius(
                pos, pos[subset], layer.radius,
                batch_x=batch, batch_y=batch[subset],
            )
            edge_index = torch.stack((dense, sparse), dim=0)
            x_out = layer.point_conv(x, (pos, pos[subset]), edge_index)
            return x_out, pos[subset], batch[subset]
        return forward

    installed = []
    for layer_name in ("sa1", "sa2", "sa3"):
        layer = getattr(pointnet, layer_name)
        layer.forward = types.MethodType(make_forward(layer_name), layer)
        installed.append(f"fine_model.object_encoder.pointnet.{layer_name}.forward")
    return installed

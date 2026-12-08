"""Retrieve five map cells, select one with ReliTextLoc, and predict world XY."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from .selection import one_to_one_select
from .weights import WEIGHT_SHA256


def verify_weights(weights_dir):
    for relative_path, expected in WEIGHT_SHA256.items():
        path = weights_dir / relative_path
        with path.open("rb") as stream:
            actual = _sha256(stream)
        if actual != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def _sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def read_queries(path):
    queries = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) and row[key].strip()
                for key in ("query_id", "text")
            ):
                raise ValueError(f"{path}:{number}: query_id and text must be nonempty strings")
            if row["query_id"] in queries:
                raise ValueError(f"{path}:{number}: duplicate query_id {row['query_id']!r}")
            queries[row["query_id"]] = row["text"]
    if not queries:
        raise ValueError(f"No queries in {path}")
    return list(queries.items())


def predict(queries, map_pickles, weights_dir):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from .backends.text2locpp import runtime
    from .backends.text2locpp.legacy_pickle import load_map_pickle
    from .backends.text2locpp.points import Kitti360CoarseCellOnlyDataset, collate_fn

    if not torch.cuda.is_available():
        raise RuntimeError("ReliTextLoc inference requires a CUDA-capable PyTorch environment")

    cells = {}
    for path in map_pickles:
        for cell in load_map_pickle(path):
            if cell.id in cells:
                raise ValueError(f"Duplicate map cell ID {cell.id}")
            cells[cell.id] = cell
    if len(cells) < 5:
        raise ValueError("ReliTextLoc requires at least five map cells")
    ordered_ids = list(cells)
    semantics = {
        cell_id: [
            {"label": obj.label, "color": obj.get_color_text()}
            for obj in cell.objects
            if obj.label != "pad" and int(obj.id) != -1
        ]
        for cell_id, cell in cells.items()
    }

    coarse_path = weights_dir / "text0_color_baseline_coarse.pth"
    fine_path = weights_dir / "text0_color_baseline_fine.pth"
    runtime_args, transform = runtime.setup(".", weights_dir / "t5-small", coarse_path, fine_path)
    coarse, _ = runtime.load_coarse(runtime_args, coarse_path)
    runtime.set_seed(20260916)
    loader = DataLoader(
        Kitti360CoarseCellOnlyDataset(list(cells.values()), transform, False, False),
        batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn,
    )

    with torch.no_grad():
        map_blocks = []
        for batch in loader:
            encoded, _, anchor, _ = coarse.encode_objects(
                batch["objects"], batch["object_points"], batch["global_points"]
            )
            if anchor is not None:
                raise RuntimeError("Unexpected anchor-mode map encoding")
            map_blocks.append(encoded.detach())
        map_embeddings = torch.cat(map_blocks)
        text_blocks = []
        for offset in range(0, len(queries), 16):
            texts = [text for _, text in queries[offset:offset + 16]]
            encoded = coarse.encode_text(texts)[0]
            singles = torch.cat([coarse.encode_text([text])[0] for text in texts])
            if float((encoded - singles).abs().max()) > 1e-5:
                raise RuntimeError("Batched and single-query text embeddings differ by more than 1e-5")
            batch_scores = (map_embeddings @ encoded.T).T.cpu().numpy()
            single_scores = (map_embeddings @ singles.T).T.cpu().numpy()
            if not np.array_equal(
                np.argsort(-batch_scores, axis=1)[:, :5],
                np.argsort(-single_scores, axis=1)[:, :5],
            ):
                raise RuntimeError("Batched and single-query retrieval disagree on the top five")
            text_blocks.append(encoded.detach())

        scores = (map_embeddings @ torch.cat(text_blocks).T).T.cpu().numpy()
        del coarse, map_embeddings, map_blocks, text_blocks, encoded, singles
        torch.cuda.empty_cache()

        runtime.set_seed(20260920)
        fine, recorder, _, _ = runtime.load_fine(runtime_args, fine_path)
        for (query_id, text), row in zip(queries, scores, strict=True):
            candidates = [
                {"rank": rank, "cell_id": ordered_ids[index], "native_score": float(row[index])}
                for rank, index in enumerate(np.argsort(-row)[:5], start=1)
            ]
            selected = one_to_one_select(text, candidates, semantics)
            cell_id = selected["selected_cell_id"]
            result, = runtime.run_fine(fine, recorder, query_id, text, [cell_id], cells, transform, runtime_args)
            for key in ("local_xy", "world_xy"):
                result[key] = [float(value) if math.isfinite(value) else None for value in result[key]]
            yield {
                "query_id": query_id,
                "method": "OneToOne",
                "selected_cell_id": cell_id,
                "selected_rank": selected["selected_rank"],
                **result,
            }


def write_predictions(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=".predictions-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True, help="Extracted release weights")
    parser.add_argument("--verify-weights", action="store_true", help="Check the files without loading models")
    parser.add_argument("--queries", type=Path, help="JSONL with query_id and text")
    parser.add_argument("--map-pickle", action="append", type=Path, help="Trusted Text2Loc++ map cells; repeat in map order")
    parser.add_argument("--output", type=Path, help="New JSONL path for predictions")
    args = parser.parse_args(argv)

    if args.verify_weights:
        verify_weights(args.weights_dir)
        print("All eight weight and tokenizer files match their pinned SHA-256 values.")
        return
    if not args.queries or not args.map_pickle or not args.output:
        parser.error("inference requires --queries, at least one --map-pickle, and --output")
    if args.output.exists():
        parser.error(f"output path already exists: {args.output}")
    verify_weights(args.weights_dir)
    queries = read_queries(args.queries)
    with redirect_stdout(sys.stderr):
        write_predictions(args.output, predict(queries, args.map_pickle, args.weights_dir))


if __name__ == "__main__":
    main()

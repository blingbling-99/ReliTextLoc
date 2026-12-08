# ReliTextLoc inference

**ReliTextLoc: Reliable Text-guided 3D Localization under Attribute Ambiguity**
Shanshan Liu, Wei Wang, and Tianshuo Zhang

ReliTextLoc retrieves five candidate cells with Text2Loc++, selects one with
the **OneToOne** semantic matcher, and applies the fine model to that cell
to predict world XY. The selector itself has no learned parameters.

## Pretrained weights

Download [the inference weights](https://github.com/blingbling-99/ReliTextLoc/releases/download/inference-v0.2.0/relitextloc-inference-weights.zip)
from the [GitHub release](https://github.com/blingbling-99/ReliTextLoc/releases/tag/inference-v0.2.0)
and extract them into `weights/`. The archive contains the pinned coarse and
fine Text2Loc++ checkpoints and the T5-small model and tokenizer used by the
inference code. It includes source attributions, license, and SHA-256 checksums.

Upstream resources: [Text2Loc++ checkpoints](https://huggingface.co/datasets/sltttt/Text2Loc)
and [T5-small](https://huggingface.co/google-t5/t5-small/tree/df1b051c49625cf57a3d0d8d3863ed4d13564fe4).
The adapted Text2Loc++ and PyTorch Geometric code retains its original MIT
notices alongside the backend source.

## Setup

Use Linux, Python 3.10, and a CUDA-capable GPU with a compatible NVIDIA driver.
Install the PyTorch CUDA 12.8 wheels and the matching PyG extensions first:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-cluster==1.6.3 torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.11.0+cu128.html
python -m pip install -r requirements.txt
unzip relitextloc-inference-weights.zip -d weights
relitextloc-infer --weights-dir weights --verify-weights
```

## Run inference

Supply Text2Loc++-compatible preprocessed map-cell pickle files from a trusted
source in the order they should be searched. Repeat `--map-pickle` for
additional scenes. A map must contain at least five uniquely identified cells.
For data access and map preprocessing, use the [Text2Loc++ author repository](https://github.com/anslt/Text2LocPP).

Provide queries in a JSON Lines file with one unique string ID and natural
language description per row:

```json
{"query_id":"q1","text":"The pose is north of a gray building."}
```

```bash
relitextloc-infer \
  --weights-dir weights \
  --map-pickle /path/to/cells/scene.pkl \
  --queries queries.jsonl \
  --output outputs/predictions.jsonl
```

The output records the selected cell and its retrieval rank together with
`local_xy` and `world_xy`. This inference distribution requires user-supplied
maps and queries. The weight verifier runs without CUDA and does not execute
the model.

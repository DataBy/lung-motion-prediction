"""Build the viewer's static assets from the exported model artifact and the processed dataset.

Runs once (inside the Docker build or locally with the project venv). It needs NumPy, Zarr and
ONNX; the viewer itself needs none of them besides NumPy at run time.

Outputs (in ``--out``):
  left_positions.npy   (T, N_left, 3) float32   observed sequence the model was trained on
  right_positions.npy  (T, N_right, 3) float32  contralateral lung, same subject and frame clock
  right_faces.npy      (F_right, 3) int32       right-lung surface triangles
  lstm_weights.npz                              ONNX initialisers (LSTM + MLP head) for the
                                                NumPy re-implementation used by the math view
  assets.json                                   provenance, shapes and the fold-0 temporal split
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import zarr
from onnx import numpy_helper


def _read_sequence(store: Path, sequence_id: str) -> dict[str, object]:
    node = zarr.open_group(str(store), mode="r")[sequence_id]
    return {
        "positions": np.asarray(node["positions"][:], dtype=np.float32),
        "faces": np.asarray(node["faces"][:], dtype=np.int32),
        "frame_indices": np.asarray(node["frame_indices"][:], dtype=np.int64),
        "attrs": dict(node.attrs),
    }


def _onnx_weights(model_path: Path) -> dict[str, np.ndarray]:
    """Map the graph's initialisers to stable names (layer order follows the LSTM nodes)."""
    model = onnx.load(str(model_path))
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    lstm_nodes = [n for n in model.graph.node if n.op_type == "LSTM"]
    if len(lstm_nodes) != 2:
        raise SystemExit(f"expected 2 LSTM nodes, found {len(lstm_nodes)}")
    out: dict[str, np.ndarray] = {}
    for layer, node in enumerate(lstm_nodes):
        hidden = next(a.i for a in node.attribute if a.name == "hidden_size")
        directions = [a.s.decode() for a in node.attribute if a.name == "direction"]
        if directions and directions[0] != "forward":
            raise SystemExit("only forward LSTMs are supported")
        w_name, r_name, b_name = node.input[1], node.input[2], node.input[3]
        out[f"lstm{layer}_W"] = inits[w_name][0].astype(np.float32)  # (4H, in)  gate order i, o, f, c
        out[f"lstm{layer}_R"] = inits[r_name][0].astype(np.float32)  # (4H, H)
        out[f"lstm{layer}_B"] = inits[b_name][0].astype(np.float32)  # (8H,)    Wb then Rb
        out[f"lstm{layer}_hidden"] = np.array(hidden)
    gemms = [n for n in model.graph.node if n.op_type == "Gemm"]
    if len(gemms) != 2:
        raise SystemExit(f"expected 2 Gemm nodes in the head, found {len(gemms)}")
    for i, node in enumerate(gemms):
        attrs = {a.name: a for a in node.attribute}
        trans_b = attrs["transB"].i if "transB" in attrs else 0
        weight = inits[node.input[1]].astype(np.float32)
        out[f"head{i}_W"] = weight if trans_b else weight.T  # stored as (out, in)
        out[f"head{i}_b"] = inits[node.input[2]].astype(np.float32)
    return out


def _fold_segments(n_frames: int, input_steps: int, prediction_steps: int, fold: int) -> dict[str, list]:
    """Re-create the blocked temporal split used for training (configs/default.yaml: 5 folds, 15 % val)."""
    from lung_motion_prediction.application.preprocessing.splitting import blocked_folds

    window = input_steps + prediction_steps
    f = blocked_folds(n_frames, n_folds=5, window_length=window, val_fraction=0.15)[fold]
    return {
        "train": [list(map(int, s)) for s in f.train],
        "val": [list(map(int, s)) for s in f.val],
        "test": [list(map(int, s)) for s in f.test],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--zarr", type=Path, required=True)
    p.add_argument("--right-sequence", default=None, help="defaults to the contralateral side of the model")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    manifest = json.loads((args.artifact / "manifest.json").read_text())
    metadata = json.loads((args.artifact / "metadata.json").read_text())
    contract = manifest["contract"]
    left_id = metadata["sequence_id"]
    right_id = args.right_sequence or left_id.replace("_left", "_right")

    left = _read_sequence(args.zarr, left_id)
    right = _read_sequence(args.zarr, right_id)
    lp = left["positions"]
    if lp.shape[1:] != (contract["n_vertices"], 3):
        raise SystemExit(f"{left_id} has shape {lp.shape}, the model expects N={contract['n_vertices']}")
    topo = np.load(args.artifact / "mesh_topology.npz")
    if not np.array_equal(topo["faces"], left["faces"]):
        raise SystemExit("the sequence topology differs from the artifact's mesh_topology.npz")

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "left_positions.npy", lp)
    np.save(args.out / "right_positions.npy", right["positions"])
    np.save(args.out / "right_faces.npy", right["faces"])
    weights = _onnx_weights(args.artifact / "model.onnx")
    np.savez(args.out / "lstm_weights.npz", **weights)

    info = {
        "model_sequence_id": left_id,
        "contralateral_sequence_id": right_id,
        "subject_id": metadata["subject_id"],
        "fold": metadata["fold"],
        "n_frames": int(lp.shape[0]),
        "time_step_s": contract["time_step_s"],
        "left": {
            "n_vertices": int(lp.shape[1]),
            "n_surface_points": int(left["attrs"]["n_surface_points"]),
            "attrs": left["attrs"]["attrs"],
        },
        "right": {
            "n_vertices": int(right["positions"].shape[1]),
            "n_surface_points": int(right["attrs"]["n_surface_points"]),
            "attrs": right["attrs"]["attrs"],
        },
        "split": _fold_segments(
            int(lp.shape[0]), contract["input_steps"], contract["prediction_steps"], int(metadata["fold"])
        ),
        "source": {
            "artifact_manifest_sha256": hashlib.sha256((args.artifact / "manifest.json").read_bytes()).hexdigest(),
            "dataset_fingerprint": metadata.get("dataset_fingerprint"),
        },
    }
    (args.out / "assets.json").write_text(json.dumps(info, indent=2))
    print(f"assets written to {args.out}: left {lp.shape}, right {right['positions'].shape}, split {info['split']}")


if __name__ == "__main__":
    main()

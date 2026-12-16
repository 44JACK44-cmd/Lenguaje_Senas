"""Build DGI hands+pose+face (1092d, 32 frames) cache for M15-usable samples only.
Uses M1 feature_clip(mode='hands_pose_face') exactly (train/inference parity
applies to any future pipeline use of this representation). Stored float16.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m16_common import M16, ROOT, load_features_eager, load_m15_prep, setup_log  # noqa: E402


def main():
    setup_log("build_face_cache")
    prep15 = load_m15_prep()
    prep = prep15.prepare("dgi", vocab_min=3)
    usable_ids = [s for s, u in zip(prep["sample_ids"], prep["usable"]) if u]
    print(f"usable DGI samples for face cache: {len(usable_ids)}", flush=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("m16_datasets", ROOT / "reports/experiments/M1_MODEL_DEVELOPMENT/m1_src/datasets.py")
    ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
    rec_by_id = {r["sample_id"]: r for r in ds.DGI156Adapter().records()}
    feats = load_features_eager()
    Xs, ids, invalid = [], [], []
    for i, sid in enumerate(usable_ids):
        p = ROOT / rec_by_id[sid]["keypoint_path"]
        try:
            X, _meta = feats.feature_clip(p, n_frames=32, mode="hands_pose_face")
            Xs.append(X.astype(np.float16)); ids.append(sid)
        except Exception as exc:
            invalid.append({"sample_id": sid, "error": str(exc)[:200]})
        if (i + 1) % 500 == 0:
            print(f"  face {i+1}/{len(usable_ids)} invalid={len(invalid)}", flush=True)
    X = np.stack(Xs)
    out = M16 / "features" / "dgi_hands_pose_face_usable.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, sample_ids=np.array(ids), X=X)
    print(f"saved {out} shape={X.shape} invalid={len(invalid)}", flush=True)


if __name__ == "__main__":
    main()

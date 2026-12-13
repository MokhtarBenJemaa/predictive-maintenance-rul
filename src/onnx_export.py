"""
Export the deployed model's whole prediction path to one ONNX file that a browser can run (the
static demo's Predict page, with onnxruntime-web).

    python src/onnx_export.py --out frontend/dist-pages/data/model.onnx

The graph is built from the Python objects, not rewritten by hand: the fitted per-condition scaler,
the window of the last `sequence_length` cycles (short histories padded with their first cycle), the
networks, their average and the calibrated range table. So the browser computes exactly what
inference.EnsemblePredictor.predict_history does; tests/test_onnx_export.py checks it.

Input `cycles`: one engine's raw history, float64, shape (n_cycles, 17), oldest first, columns in
`predictor.features` order. Outputs (float32 scalars): `rul`, `rul_low`, `rul_high` (+inf when the
range has no upper end; NaN for both ends when the model has no range).
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from inference import EnsemblePredictor, load_deployed_predictor
from preprocessing import ConditionScaler

OPSET = 18


class BrowserPipeline(nn.Module):
    """Raw cycles of one engine -> (rul, rul_low, rul_high), the same steps as the Python predictor."""

    def __init__(self, predictor):
        super().__init__()
        scaler = predictor.scaler
        if not isinstance(scaler, ConditionScaler):
            raise TypeError("Only models with the per-condition scaler (ConditionScaler) can be exported")
        if list(scaler.raw_columns) != list(predictor.features):
            raise ValueError("The scaler's columns and the model's features differ")
        if getattr(predictor, "gbm", None) is not None:
            raise NotImplementedError("Gradient boosting cannot be exported: the browser model supports network-only ensembles")

        def f32(a):
            return torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=torch.float32)

        def f64(a):
            return torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=torch.float64)

        members = predictor.members if isinstance(predictor, EnsemblePredictor) else [predictor]
        self.nets = nn.ModuleList(m.model for m in members)
        self.seq_len = int(predictor.seq_len)
        self.n_settings = len(scaler.raw_columns) - len(scaler.sensors)
        self.has_range = bool(predictor.has_range)
        # the scaler works in float64, as ConditionScaler does; the networks get float32, as in Python
        self.register_buffer("setting_scale", f64(scaler.setting_scale_))
        self.register_buffer("centroids", f64(scaler.centroids_ / scaler.setting_scale_))
        self.register_buffer("mean", f64(scaler.mean_))
        self.register_buffer("std", f64(scaler.std_))
        self.register_buffer("codes", torch.eye(len(scaler.centroids_), dtype=torch.float64))
        if self.has_range:
            self.has_spread = len(predictor._spread_edges) > 0
            self.register_buffer("edges", f32(predictor._edges))
            self.register_buffer("spread_edges", f32(predictor._spread_edges if self.has_spread else [0.0]))
            self.register_buffer("lo", f32(predictor._lo))
            self.register_buffer("hi", f32(predictor._hi))  # +inf in the open top band

    def forward(self, cycles):
        # inference.build_window: the last seq_len cycles, the first cycle repeated in front of a short history
        idx = torch.clamp(torch.arange(self.seq_len) + (cycles.shape[0] - self.seq_len), min=0)
        window = cycles[idx]
        settings, sensors = window[:, :self.n_settings], window[:, self.n_settings:]
        # ConditionScaler: nearest operating condition, z-score within it, one-hot condition code
        dist = ((settings / self.setting_scale)[:, None, :] - self.centroids[None]).pow(2).sum(dim=2)
        cond = torch.argmin(dist, dim=1)
        x = torch.cat([(sensors - self.mean[cond]) / self.std[cond], self.codes[cond]], dim=1).float()[None]
        nets = torch.cat([net(x).reshape(1) for net in self.nets])
        point = nets.mean()
        if not self.has_range:
            nan = torch.full((), float("nan"))
            return point, nan, nan
        # EnsemblePredictor.interval_for: band of predicted RUL x level of disagreement (np.digitize)
        band = (self.edges <= point).sum()
        if self.has_spread:
            spread = torch.sqrt((nets - point).pow(2).mean())
            level = (self.spread_edges <= spread).sum()
        else:
            level = torch.zeros((), dtype=torch.int64)
        cell = (band * self.lo.shape[1] + level).reshape(1)  # a gather, not a Python index, so it stays in the graph
        low = torch.clamp(point + self.lo.reshape(-1).index_select(0, cell).reshape(()), min=0.0)
        high = point + self.hi.reshape(-1).index_select(0, cell).reshape(())
        return point, low, high


def export_onnx(predictor, path, example_cycles):
    """Write the browser model to `path` (one self-contained .onnx file)."""
    model = BrowserPipeline(predictor).eval()
    example = torch.as_tensor(np.asarray(example_cycles, dtype=np.float64))
    cycles = torch.export.Dim("n_cycles", min=1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)  # the fused attention kernel has no ONNX form
    try:
        with torch.no_grad():
            torch.onnx.export(model, (example,), path, input_names=["cycles"], output_names=["rul", "rul_low", "rul_high"],
                              dynamic_shapes={"cycles": {0: cycles}}, opset_version=OPSET, dynamo=True,
                              external_data=False, verbose=False)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    return path


def main():
    from evaluate import load_test_set

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="where to write the .onnx file")
    args = parser.parse_args()
    predictor = load_deployed_predictor()
    test_df, _ = load_test_set("FD002")
    export_onnx(predictor, args.out, test_df[test_df["unit"] == 1][predictor.features].to_numpy())
    print(f"Wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

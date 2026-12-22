"""Optional CPU backend for the 18-16-8-1 reliability head."""

from __future__ import annotations
import numpy as np

from .features import COLUMNS, planes
from .policy import probability


class Compact:
    """Bound to one frozen net. Always use a single caller per DNN instance."""

    def __init__(self, net):
        from _stereo_mlp import Network

        layers = [net.getLayer(name) for name in net.getLayerNames()]
        signature = [i.type for i in layers]
        expected = ["Gemm", "ReLU", "Gemm", "ReLU", "Gemm", "Sigmoid"]
        if signature not in (expected, expected + ["Identity"]):
            raise ValueError("compact_topology")
        self.native = Network([b for i in layers for b in i.blobs])
        self.net = net
        # Verify the imported weights, activation order and inference library.
        x = np.random.default_rng(6518).random((33, 37, len(COLUMNS)), dtype=np.float32)
        ref = probability(net, x)
        result = self.native.predict(
            tuple(np.ascontiguousarray(x[:, :, k]) for k in range(x.shape[2])),
            np.ones(x.shape[:2], bool),
        )
        if not np.allclose(result, ref, atol=1e-5, rtol=0.0):
            raise ValueError("compact_check")

    def score(self, net, images, out, valid, cut):
        if net is not self.net:
            raise ValueError("compact_wrong_model")
        channels = planes(images, out)
        if any(not np.isfinite(v).all() for v in channels):
            raise ValueError("invalid_features")
        probability_map = self.native.predict(channels, valid)
        # Different reduction orders may straddle the cutoff. Rescore that
        # narrow band with the reference network. Recheck parity on each host.
        if (
            not np.isfinite(probability_map).all()
            or np.min(probability_map) < 0
            or np.max(probability_map) > 1
        ):
            raise ValueError("compact_output")
        close = np.flatnonzero(valid & (np.abs(probability_map - cut) <= 2e-5))
        if close.size:
            test = np.stack([v.ravel()[close] for v in channels], axis=1)[None, :, :]
            probability_map.flat[close] = probability(net, test).ravel()
        return probability_map

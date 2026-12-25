"""Project raw and Adam-v-only directions from one batched backward pass."""
import numpy as np
import torch

from core import CONFIG, OUT
from gradient.count_sketch import add_count_sketch
from gradients import make_probe

KINDS = ("raw", "v-only")


class MomentProjection:
    def __init__(self, checkpoint, chosen):
        self.probe, self.adam = make_probe(OUT / "s00-warmup-selfcos", checkpoint,
                                          chosen["rank"], chosen["learning_rate"])
        self.hashers = self.probe.projector.hashers

    def v_only(self, index, gradient):
        _, second = self.adam.moments[index]
        gradient = gradient.float()
        variance = torch.addcmul(second, gradient, gradient, value=(1-self.adam.beta2)/self.adam.bias2)
        return gradient / variance.sqrt_().add_(self.adam.eps)

    def zero_input_anchor(self):
        dimension = CONFIG["projection_dimension"]
        projected = torch.zeros((1,dimension),device=self.probe.device)
        for (first,second), hasher in zip(self.adam.moments,self.hashers):
            values = (first/(second.sqrt()+self.adam.eps))[None]
            add_count_sketch(projected,values,hasher.hashes,hasher.signs)
        return projected[0].cpu().numpy()

    def batch(self, windows, kinds):
        if kinds == ("raw",):
            loss, raw = self.probe._batched_gradient_sketch(windows)
            return loss, {"raw":raw}
        if kinds == ("v-only",):
            loss, scaled = self.probe._batched_gradient_sketch(windows, project_gradient=self.v_only)
            return loss, {"v-only":scaled}
        accumulator = torch.zeros((len(windows),CONFIG["projection_dimension"]),device=self.probe.device)
        offset, last, width = 0,-1,0

        def both(index, gradient):
            nonlocal offset,last,width
            if index <= last:
                offset += width
            width = len(gradient)
            hasher = self.hashers[index]
            add_count_sketch(accumulator[offset:offset+width],gradient,hasher.hashes,hasher.signs)
            last = index
            return self.v_only(index,gradient)

        loss, scaled = self.probe._batched_gradient_sketch(windows,project_gradient=both)
        if offset+width != len(windows):
            raise RuntimeError("Raw CountSketch did not cover every VJP row")
        return loss, {"raw":accumulator.cpu().numpy(),"v-only":scaled}

    def project(self, pool, rows, kinds=KINDS):
        result={kind:np.empty((len(rows),CONFIG["projection_dimension"]),np.float32) for kind in kinds}
        batch=CONFIG["gradient_batch"]
        for start in range(0,len(rows),batch):
            end=min(start+batch,len(rows))
            losses, projections=self.batch(pool[rows[start:end]],kinds)
            if not np.isfinite(losses).all():
                raise ValueError("Nonfinite audit loss")
            for label,vectors in projections.items():
                if not np.isfinite(vectors).all():
                    raise ValueError("Nonfinite projected gradient")
                result[label][start:end]=vectors
        return result


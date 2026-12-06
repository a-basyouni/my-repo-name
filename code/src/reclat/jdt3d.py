"""Wrapper around JDT3D (github.com/TRAILab/JDT3D): a LiDAR tracker whose state
is a set of track queries carried from frame to frame.

One call = one frame. The state between calls lives in the model's
``runtime_tracker``; it can be copied out and put back.
"""
import copy
import sys
from dataclasses import dataclass

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet3d.registry import MODELS
from mmdet3d.structures import Box3DMode, Det3DDataSample, LiDARInstance3DBoxes

JDT3D_ROOT = '/home/abdallah/code/JDT3D'
JDT3D_CFG = f'{JDT3D_ROOT}/projects/configs/tracking/jdt3d_f3.py'
JDT3D_CKPT = '/home/abdallah/code/checkpoints/jdt3d/jdt3d_f3.pth'
TRACK_CLASSES = ['car', 'truck', 'bus', 'trailer', 'motorcycle', 'bicycle', 'pedestrian']


@dataclass
class Tracks:
    boxes: np.ndarray    # (N, 9) in the LiDAR frame
    scores: np.ndarray   # (N,)
    labels: np.ndarray   # (N,)
    ids: list            # (N,) track id strings
    track_scores: np.ndarray = None   # (N,) the score JDT3D's own evaluation uses


class JDT3DTracker:
    n_sweeps = 10        # previous sweeps stacked with the current one

    def __init__(self, cfg: str = JDT3D_CFG, ckpt: str = JDT3D_CKPT, device: str = 'cuda:0',
                 max_age: int | None = None, support_radius: float = 0.0, support_min_pts: int = 3,
                 consistency_gate: bool = False, cg_radius: float = 1.6, cg_min_pts: int = 6):
        # Defence levers (default = stock JDT3D):
        #   max_age        override how many frames an inactive (coasting) track query is
        #                  carried before being dropped (stock jdt3d_f3 = 7). Lowering it is
        #                  "fresh-support gating": don't let a corrupted query coast.
        #   support_radius if > 0, after each frame drop any coasting query that has fewer
        #                  than ``support_min_pts`` current LiDAR points within this radius of
        #                  its box centre -- a direct "no fresh sensor support" test.
        #   consistency_gate  INTRINSIC hijack defence: restore to the output any established
        #                  track query that was suppressed (its box absent from the output)
        #                  but still has >= cg_min_pts fresh LiDAR points within cg_radius of
        #                  its predicted centre -- "the object is physically there, so trust
        #                  the evidence over the crashed learned score". No second model.
        self.max_age = max_age
        self.support_radius = support_radius
        self.support_min_pts = support_min_pts
        self.consistency_gate = consistency_gate
        self.cg_radius = cg_radius
        self.cg_min_pts = cg_min_pts
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if JDT3D_ROOT not in sys.path:
            sys.path.insert(0, JDT3D_ROOT)
        self.cfg = Config.fromfile(cfg)
        init_default_scope('mmdet3d')
        self.model = MODELS.build(self.cfg.model)
        state = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.pc_range = np.array(self.cfg.point_cloud_range, dtype=np.float32)
        self.rt = self.model.runtime_tracker

    def reset(self):
        self.rt.empty()
        self.rt.timestamp = None

    def get_state(self):
        return copy.deepcopy({k: v for k, v in vars(self.rt).items()})

    def set_state(self, state):
        for k, v in copy.deepcopy(state).items():
            setattr(self.rt, k, v)

    def memory(self) -> dict:
        """Track queries currently carried: id -> frames since it last scored as active."""
        ti = self.rt.track_instances
        if ti is None:
            return {}
        return {f'{self.rt.current_seq}-{int(i)}': int(d)
                for i, d in zip(ti.obj_idxes.tolist(), ti.disappear_time.tolist())}

    @torch.no_grad()
    def __call__(self, points: np.ndarray, timestamp: float, lidar2global: np.ndarray) -> Tracks:
        ds = Det3DDataSample()
        ds.set_metainfo(dict(timestamp=timestamp,
                             lidar2global=torch.tensor(lidar2global, dtype=torch.float32),
                             box_type_3d=LiDARInstance3DBoxes, box_mode_3d=Box3DMode.LIDAR))
        if self.max_age is not None:
            self.rt.max_age_since_update = self.max_age   # enforce regardless of restored state
        out = self.model.predict(dict(points=[[torch.from_numpy(points).to(self.device)]]), [[ds]])
        p = out[0][0] if isinstance(out[0], (list, tuple)) else out[0]
        p = p.pred_instances_3d
        if self.support_radius > 0:
            self._drop_unsupported(points)
        boxes, scores, labels = (p.bboxes_3d.tensor.cpu().numpy(), p.scores_3d.cpu().numpy(),
                                 p.labels_3d.cpu().numpy())
        ids, tscores = list(p.track_ids), p.track_scores.cpu().numpy()
        if self.consistency_gate:
            boxes, scores, labels, ids, tscores = self._consistency_restore(
                points, boxes, scores, labels, ids, tscores)
        return Tracks(boxes, scores, labels, ids, tscores)

    def _consistency_restore(self, points, boxes, scores, labels, ids, tscores):
        """Intrinsic hijack defence: restore an established track query that is absent
        from the output but still has fresh point support at its predicted position --
        trust physical evidence over a crashed (hijacked) learned score. No 2nd model."""
        ti = self.rt.track_instances
        if ti is None or len(ti) == 0:
            return boxes, scores, labels, ids, tscores
        tb = ti.bboxes.detach().cpu().numpy()
        tmask = (ti.track_query_mask.detach().cpu().numpy().astype(bool)
                 if hasattr(ti, 'track_query_mask') else np.ones(len(ti), bool))
        tlab = (ti.labels.detach().cpu().numpy() if hasattr(ti, 'labels')
                else ti.logits[:, :7].sigmoid().argmax(1).detach().cpu().numpy())
        obj = ti.obj_idxes.detach().cpu().numpy()
        pxy = points[:, :2]
        obox = boxes[:, :2] if len(boxes) else np.zeros((0, 2))
        adds = []
        for k in range(len(ti)):
            if not tmask[k] or int(obj[k]) < 0:
                continue
            xy = tb[k, :2]
            if len(obox) and float(((obox - xy) ** 2).sum(1).min()) < 4.0:   # already reported (<2 m)
                continue
            if int((((pxy - xy) ** 2).sum(1) < self.cg_radius ** 2).sum()) < self.cg_min_pts:
                continue
            adds.append(k)
        if not adds:
            return boxes, scores, labels, ids, tscores
        ta = tb[adds]
        if ta.shape[1] >= 10:   # raw [x,y,z, w,l,h, sin,cos, vx,vy] -> output [x,y,z,l,w,h,yaw,vx,vy]
            nb = np.zeros((len(adds), 9), dtype=boxes.dtype if len(boxes) else np.float32)
            nb[:, 0:6] = ta[:, 0:6]
            nb[:, 6] = np.arctan2(ta[:, 6], ta[:, 7])
            nb[:, 7:9] = ta[:, 8:10]
        else:
            nb = ta[:, :9].astype(boxes.dtype if len(boxes) else np.float32)
        ns = np.full(len(adds), self.rt.record_threshold, dtype=scores.dtype)   # restored at reporting threshold
        nl = tlab[adds].astype(labels.dtype)
        nid = [f'{self.rt.current_seq}-{int(obj[k])}' for k in adds]
        boxes = np.concatenate([boxes, nb]) if len(boxes) else nb
        scores = np.concatenate([scores, ns])
        labels = np.concatenate([labels, nl])
        tscores = np.concatenate([tscores, ns])
        return boxes, scores, labels, list(ids) + nid, tscores

    def _drop_unsupported(self, points: np.ndarray):
        """Defence: drop carried coasting queries with no fresh point support nearby."""
        ti = self.rt.track_instances
        if ti is None or len(ti) == 0:
            return
        coasting = ti.disappear_time > 0
        if not bool(coasting.any()):
            return
        centres = ti.bboxes[:, :2].detach().cpu().numpy()
        pxy = points[:, :2]
        keep = np.ones(len(ti), dtype=bool)
        for k in range(len(ti)):
            if bool(coasting[k]):
                d2 = ((pxy - centres[k]) ** 2).sum(1)
                if int((d2 < self.support_radius ** 2).sum()) < self.support_min_pts:
                    keep[k] = False
        if not keep.all():
            self.rt.track_instances = ti[torch.from_numpy(keep).to(ti.obj_idxes.device)]

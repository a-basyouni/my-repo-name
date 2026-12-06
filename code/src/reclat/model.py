"""Thin wrapper around an MMDetection3D LiDAR detector: points in, boxes out."""
from dataclasses import dataclass

import numpy as np
import torch
from mmdet3d.apis import init_model
from mmdet3d.structures import Box3DMode, Det3DDataSample, LiDARInstance3DBoxes

MMDET3D = '/home/abdallah/code/mmdetection3d'
CENTERPOINT_CFG = (f'{MMDET3D}/configs/centerpoint/'
                   'centerpoint_voxel01_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py')
CENTERPOINT_CKPT = ('/home/abdallah/code/checkpoints/'
                    'centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_030004-9061688e.pth')

CLASSES = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']


@dataclass
class Detections:
    boxes: np.ndarray   # (N, 9): x, y, z, l, w, h, yaw, vx, vy in the LiDAR frame
    scores: np.ndarray  # (N,)
    labels: np.ndarray  # (N,) index into CLASSES

    def above(self, thr: float) -> 'Detections':
        m = self.scores >= thr
        return Detections(self.boxes[m], self.scores[m], self.labels[m])


class Detector:
    def __init__(self, cfg: str = CENTERPOINT_CFG, ckpt: str = CENTERPOINT_CKPT,
                 device: str = 'cuda:0'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.model = init_model(cfg, ckpt, device=device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, points: np.ndarray) -> Detections:
        sample = Det3DDataSample()
        sample.set_metainfo(dict(box_type_3d=LiDARInstance3DBoxes, box_mode_3d=Box3DMode.LIDAR))
        data = dict(inputs=dict(points=[torch.from_numpy(points).to(self.device)]),
                    data_samples=[sample])
        pred = self.model.test_step(data)[0].pred_instances_3d
        return Detections(pred.bboxes_3d.tensor.cpu().numpy(),
                          pred.scores_3d.cpu().numpy(),
                          pred.labels_3d.cpu().numpy())

"""Multi-task network components and model factory."""

from src.models.backbone import ResNetBackbone
from src.models.det_head import FCOSDetectionHead
from src.models.fpn import ConvGNReLU, DetFPN2345, DetFPN345, SharedFPN2345
from src.models.fusion import DetToSegBridge, SegToDetBridge, TaskResidualAdapter
from src.models.multitask_net import MultiTaskVehicleNet, build_model_from_config
from src.models.seg_head import IndependentSegDecoder, PyramidPoolingModule, SegmentationHead, SharedFPNSegDecoder

__all__ = [
    "ConvGNReLU",
    "DetFPN2345",
    "DetFPN345",
    "DetToSegBridge",
    "FCOSDetectionHead",
    "IndependentSegDecoder",
    "MultiTaskVehicleNet",
    "PyramidPoolingModule",
    "ResNetBackbone",
    "SegToDetBridge",
    "SegmentationHead",
    "SharedFPN2345",
    "SharedFPNSegDecoder",
    "TaskResidualAdapter",
    "build_model_from_config",
]

"""
Mycelia (智丝) — Domain-Agnostic Self-Growing Cortical Neural Framework.

Public Python API (v2.0):
  - Cortical Messaging Protocol:
      CorticalPacket, compute_universal_reference_frame
  - Transplanted Biological Organs:
      LeCunTanh, CfCLiquidOrgan, epps_pulley_1d, EppsPulleyBCSLoss, JEPAEnergyOrgan
  - Ultra-Light Edge Cortical Brain (v0.5–v1.1, multi-probe physics / industrial streams):
      LiteMycelialColumn, MyceliaLiteBrain
  - Scalable High-Dimensional Cortical Brain (v2.0, 10+ eras / 100+ classes / vision foundation stems):
      MyceliaCorticalColumn, MyceliaCorticalBrain
  - Visual Foundation Cortical Stems (optional torchvision dependency):
      FrozenVisionCorticalStem, make_cortical_grid_coords, apply_pixel_grid_occlusion
"""

from mycelia.protocol import CorticalPacket, compute_universal_reference_frame
from mycelia.organs import (
    CfCLiquidOrgan,
    EppsPulleyBCSLoss,
    JEPAEnergyOrgan,
    LeCunTanh,
    epps_pulley_1d,
)
from mycelia.lite_brain import LiteMycelialColumn, MyceliaLiteBrain
from mycelia.cortical_brain import MyceliaCorticalBrain, MyceliaCorticalColumn
from mycelia.vision_stem import (
    FrozenVisionCorticalStem,
    apply_pixel_grid_occlusion,
    make_cortical_grid_coords,
)
from mycelia.vlm_brain import MyceliaVLMBrain
from mycelia.llm_brain import MyceliaLLMBrain

__version__ = "2.2.0"

__all__ = [
    "__version__",
    "CorticalPacket",
    "compute_universal_reference_frame",
    "LeCunTanh",
    "CfCLiquidOrgan",
    "epps_pulley_1d",
    "EppsPulleyBCSLoss",
    "JEPAEnergyOrgan",
    "LiteMycelialColumn",
    "MyceliaLiteBrain",
    "MyceliaCorticalColumn",
    "MyceliaCorticalBrain",
    "FrozenVisionCorticalStem",
    "make_cortical_grid_coords",
    "apply_pixel_grid_occlusion",
    "MyceliaVLMBrain",
    "MyceliaLLMBrain",
]

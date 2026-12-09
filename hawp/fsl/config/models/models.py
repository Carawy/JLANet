from yacs.config import CfgNode as CN
from .head import PARSING_HEAD

MODELS = CN()

MODELS.NAME = "PointLine"
MODELS.DEVICE = "cuda"
MODELS.WEIGHTS = ""
MODELS.HEAD_SIZE  = [[3], [1], [1], [2], [2]] 
MODELS.OUT_FEATURE_CHANNELS = 256

MODELS.LOSS_WEIGHTS = CN(new_allowed=True)
MODELS.PARSING_HEAD   = PARSING_HEAD
MODELS.SCALE = 1.0

MODELS.USE_LINE_HEATMAP = False
MODELS.USE_HR_JUNCTION = False
# Learnable thresholds: allow thresholds to be optimized during training
MODELS.USE_LEARNABLE_THRESHOLDS = False

# Configurable JLANet revision variants. Defaults reproduce the locked
# checkpoint architecture: SE at the low-resolution skip and JLA at the two
# higher-resolution skips, with 3x3 junction and 7x7 line branches.
MODELS.JLANET = CN()
MODELS.JLANET.GATE_LAYOUT = ["se", "jla", "jla"]
MODELS.JLANET.JUNCTION_BRANCH = "conv3x3"
MODELS.JLANET.LINE_BRANCH = "conv7x7"
MODELS.JLANET.BASE_CHANNELS = 128
MODELS.JLANET.STEM_CHANNELS = 32
MODELS.JLANET.JL_REDUCTION = 4
MODELS.JLANET.USE_STRIP_POOLING = True
MODELS.JLANET.USE_BOUNDARY_ENHANCEMENT = True
MODELS.JLANET.USE_ASPP = True
MODELS.JLANET.USE_CBAM = True
MODELS.JLANET.USE_DEEP_SUPERVISION = False

# Loss weighting method for multi-task learning
# Options: 'fixed', 'uncertainty', 'dynamic', 'gradnorm'
MODELS.LOSS_WEIGHTING_METHOD = 'fixed'

MODELS.LOI_POOLING = CN()
MODELS.LOI_POOLING.USE_INIT_LINES = True
MODELS.LOI_POOLING.NUM_POINTS = 32
MODELS.LOI_POOLING.DIM_EDGE_FEATURE = 16
MODELS.LOI_POOLING.DIM_JUNCTION_FEATURE = 128
MODELS.LOI_POOLING.DIM_FC = 1024
MODELS.LOI_POOLING.TYPE = 'softmax'
MODELS.LOI_POOLING.LAYER_NORM = False
MODELS.LOI_POOLING.ACTIVATION = 'relu'
# Adaptive sampling: adjust number of sampling points based on line length
MODELS.LOI_POOLING.USE_ADAPTIVE_SAMPLING = False

MODELS.FOCAL_LOSS = CN()
MODELS.FOCAL_LOSS.ALPHA = -1.0
MODELS.FOCAL_LOSS.GAMMA = 0.0

"""E2D: Ensemble-to-Dense growth of independently trained small language models."""
from .data import build_corpus, Data
from .model import GPT, GroupRMSNorm, Block
from .merge import merge_width, offdiag_mask, LRLinear, add_lowrank, topology, topo_mask, merge_hetero, topo_mask_sizes, insert_expert
from .train import train, evaluate
__all__ = ["build_corpus", "Data", "GPT", "insert_expert", "GroupRMSNorm", "Block", "merge_width", "offdiag_mask", "topology", "topo_mask", "merge_hetero", "topo_mask_sizes",
           "LRLinear", "add_lowrank", "train", "evaluate"]

import numpy as np
import d3rlpy
import torch
import pandas as pd

dataset = d3rlpy.dataset.MDPDataset(
    observations=observations,
    actions=actions,
    rewards=reward,
    terminals=terminals,
)
dataset.dump('dataset_RL.h5')

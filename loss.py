#! /usr/bin/python
# -*- encoding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class LossFunction(nn.Module):
    def __init__(self, margin=1.0):
        super(LossFunction, self).__init__()
        self.margin = margin

        print('Initialised Triplet Loss')

    def forward(self, x_a, x_p, x_n):        
        x_a = F.normalize(x_a, p=2, dim=1)
        x_p = F.normalize(x_p, p=2, dim=1)
        x_n = F.normalize(x_n, p=2, dim=1)

        ## calculate distances
        pos_dist = F.pairwise_distance(x_a, x_p)
        neg_dist = F.pairwise_distance(x_a, x_n)

        ## loss function
        nloss = torch.mean(F.relu(torch.pow(pos_dist, 2) - torch.pow(neg_dist, 2) + self.margin))
        return nloss
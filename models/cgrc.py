import json
import sys

sys.path.append('..')
import fewshot_re_kit
import torch
from torch import autograd, optim, nn
from torch.autograd import Variable
from torch.nn import functional as F
import itertools
from itertools import combinations
import random
import math
from collections import Counter
from models.candidate_geometry import CandidateGeometryResidualProtoNet
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'


class CGRC(fewshot_re_kit.framework.FewShotREModel):

    def __init__(self, sentence_encoder, dot=False, relation_encoder=None, N=5, Q=1):
        fewshot_re_kit.framework.FewShotREModel.__init__(self, sentence_encoder)
        self.drop = nn.Dropout()
        self.dot = dot
        self.hidden_size = 768

        self.cgrc = CandidateGeometryResidualProtoNet(
            decision_mode="hybrid_geometry", # geometry  hybrid_geometry
            geo_eta=0.1,
            geo_tau=1.0,
            detach_metric=True,
            residual_norm="zero_mean",
            alpha_init=0.0,
            learnable_alpha=True,
            use_shrinkage=True,
        )

    def __dist__(self, x, y, dim):
        self.dot = False
        if self.dot:
            print("debug!")
            return (x * y).sum(dim)
        else:
            return -(torch.pow(x - y, 2)).sum(dim)

    def __batch_dist__(self, S, Q):
        return self.__dist__(S.unsqueeze(1), Q.unsqueeze(2), 3)
        # return self.__dist__(S, Q.unsqueeze(2), 3)

    def forward(self, support, query, rel_txt, support_head_entity, support_till_entity, query_head_entity, query_till_entity, N, K, total_Q, label, flag, currt=0, epoch=0, stage1_epochs=0):
        '''
        support: Inputs of the support set.
        query: Inputs of the query set.
        N: Num of classes
        K: Num of instances for each class in the support set
        Q: Num of instances in the query set
        '''

        support_h, support_t, s_loc, s_gol = self.sentence_encoder(support)  # (B * N * K, D), where D is the hidden size
        query_h, query_t, q_loc, q_gol = self.sentence_encoder(query)  # (B * total_Q, D)
        support = s_gol
        query = q_gol

        support_org = support.view(-1, N, K, self.hidden_size)  # (B, N, K, D)
        query = query.view(-1, total_Q, self.hidden_size)  # (B, total_Q, D)
        support = torch.mean(support_org, 2)  # Calculate prototype for each class
        B = support.size(0)



        logits = self.__batch_dist__(support, query)

        logits = self.cgrc(support, query, logits)

        _, pred = torch.max(logits.view(-1, N), 1)

        return logits, pred






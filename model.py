#!/usr/bin/env python
# -*- coding: UTF-8 -*-


import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GatedAttentionLayerV(nn.Module):
    '''
    $\text{tanh}\left(\boldsymbol{W}_{1}^\top \boldsymbol{h}_{i,j}\right)$
    '''
    def __init__(self, dim=512):
        super(GatedAttentionLayerV, self).__init__()
        self.dim = dim
        self.linear = nn.Linear(dim, 1)

    def forward(self, features, W_V, b_V):
        out = F.linear(features, W_V, b_V)  
        out_tanh = torch.tanh(out)

        return out_tanh


class GatedAttentionLayerU(nn.Module):
    '''
    $\text{sigm}\left(\boldsymbol{W}_{2}^\top \boldsymbol{h}_{i,j}\right)$
    '''
    def __init__(self, dim=512):
        super(GatedAttentionLayerU, self).__init__()
        self.dim = dim
        self.linear = nn.Linear(dim, 1)

    def forward(self, features, W_U, b_U):
        out = F.linear(features, W_U, b_U) 
        out_sigmoid = torch.sigmoid(out)

        return out_sigmoid


class GatedAttention(nn.Module):
    def __init__(self, args):
        super(GatedAttention, self).__init__()
        self.args = args
        self.L = self.args.L 
        self.D = 128
        self.K = 1
        self.nr_fea = self.args.nr_fea
        self.tau = self.args.init_tau
        self.decay_tau = self.args.decay_tau
        self.min_tau = self.args.min_tau

        if self.args.ds in ["MNIST_MIPL", "FMNIST_MIPL"]:
            self.feature_extractor_part1 = nn.Sequential(
                nn.Conv2d(1, 20, kernel_size=5),
                nn.ReLU(),
                nn.MaxPool2d(2, stride=2),
                nn.Conv2d(20, 50, kernel_size=5),
                nn.ReLU(),
                nn.MaxPool2d(2, stride=2),
            )

            self.feature_extractor_part2 = nn.Sequential(
                nn.Linear(50 * 4 * 4, self.L),
                nn.Dropout(),  
                nn.ReLU(),
            )
        else: 
            self.feature_extractor_part2 = nn.Sequential(
                nn.Linear(self.args.nr_fea, self.L),
                nn.Dropout(), 
                nn.ReLU(),
            )

        self.att_layer_V = GatedAttentionLayerV(self.L)
        self.att_layer_U = GatedAttentionLayerU(self.L)
        self.linear_V = nn.Linear(self.L * self.K, self.args.nr_class)
        self.linear_U = nn.Linear(self.L * self.K, self.args.nr_class)

        self.attention_weights = nn.Sequential(
            nn.Linear(self.args.nr_class, self.D),
            nn.ReLU(),
            nn.Linear(self.D, self.K),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.L * self.K, self.args.nr_class),
        )

    def decay_temperature(self):
        self.tau *= (1. - self.decay_tau)
        self.tau = max(self.tau, self.min_tau)


    def forward(self, X, args):
        if self.args.ds in ["MNIST_MIPL", "FMNIST_MIPL"]:
            X = X.squeeze(0) 
            H = self.feature_extractor_part1(X)
            H = H.view(-1, 50 * 4 * 4)
            H = self.feature_extractor_part2(H) 
        else:   
            X = X.float()
            X = X.view(-1, args.nr_fea)
            H = self.feature_extractor_part2(X) 

        A_V = self.att_layer_V(H, self.linear_V.weight, self.linear_V.bias)
        A_U = self.att_layer_U(H, self.linear_V.weight, self.linear_V.bias)
        A = self.attention_weights(A_V * A_U)
        A = torch.transpose(A, 1, 0) 

        if args.att == "DAM":
            A = torch.sigmoid(A)  
            M = torch.mm(A, H) / torch.sum(A) 
        elif args.att == "SAM":
            A = F.softmax(A / math.sqrt(self.L), dim=1)  
            M = torch.mm(A, H)  
        elif args.att == "MAM":
            A = (A - A.mean()) / (torch.std(A.detach()) + 1e-8)
            A = A / math.sqrt(self.L)
            A = F.softmax(A / self.tau, dim=1)
            M = torch.mm(A, H)
        else:
            print("The attention mechanism is undefined.")

        Y_logits = self.classifier(M)

        return Y_logits


    def calibration_disambiguation_loss(self, prediction, target, ep, args):
        """
        Our proposed calibration-disambiguation loss
        """
        logprobs = F.log_softmax(prediction, dim=1)
        probs = logprobs.exp()
        Y_candiate = torch.zeros(target.shape).to(device)
        Y_candiate[target > 0] = 1
        probs_can = probs * Y_candiate  # probabilities from the candidate label set
        new_probs = probs_can / probs_can.sum(dim=1).repeat(probs_can.size(1), 1).transpose(0, 1)

        Y_non_candiate = torch.ones(target.shape).to(device) - Y_candiate
        probs_non = probs * Y_non_candiate  # probabilities from the non-candidate label set
        can_p_top1_idx = torch.argmax(probs_can)
        can_p_top1 = torch.max(probs_can)   # maximum predicted probability among candidate labels
        can_p_top1_ = Y_candiate * can_p_top1
        probs_can_ = probs_can.clone().detach()
        probs_can_[0, can_p_top1_idx] = 0.
        can_p_top2 = torch.max(probs_can_)  # the second highest predicted probability among the candidate labels
        can_p_top2_ = Y_candiate * can_p_top2
        non_p_top1 = torch.max(probs_non)   # maximum predicted probability among non-candidate labels
        non_p_top1_ = Y_candiate * non_p_top1   # It's Y_candiate, not Y_non_candiate.
 
        if ep >= args.cdl:
            if args.lt == "CC":
                # Equation (16)
                modulation = torch.pow(Y_candiate - can_p_top1_ + can_p_top2_, args.gamma)
            elif args.lt == "CN":
                # Equation (17)
                modulation = torch.pow(Y_candiate - can_p_top1_ + non_p_top1_, args.gamma)
            else:
                print("modulation is undefined.")
        else:
            modulation = torch.pow(Y_candiate, 0.)       

        entropy_Y = -target * modulation * logprobs
        loss = (torch.sum(entropy_Y)) / entropy_Y.size(1)

        return new_probs, loss

    def calculate_objective(self, X, Y, ep, args):
        '''
        calculate the full loss
        '''
        Y = Y.reshape(-1)
        Y_logits = self.forward(X, args)
        new_prob, loss = self.calibration_disambiguation_loss(Y_logits, Y, ep, args)
        
        return loss, new_prob

    def evaluate_objective(self, X, args):
        '''
        model testing
        '''
        Y_logits = self.forward(X, args)
        Y_probs = F.softmax(Y_logits, dim=1)

        return Y_probs

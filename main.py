#!/usr/bin/env python
# -*- coding: UTF-8 -*-


from __future__ import print_function
import numpy as np
import argparse
import os
import sys
import time
import torch
import torch.utils.data as data_utils
import torch.optim as optim
from torch.autograd import Variable
from dataloader import *
from model import *
from utils import *
from sklearn.metrics import accuracy_score
from ece_loss import ECELoss_SM


# Parameters Settings
parser = argparse.ArgumentParser(description="PyTorch implementation of MIPLCDL")
parser.add_argument("--no-cuda", action="store_true", default=False, help="disables CUDA training")
parser.add_argument("--seed", type=int, default=123, metavar="S", help="random seed (default: 1)")
parser.add_argument("--epochs", type=int, default=100, metavar="N", help="number of epochs to train (default: 100)")
parser.add_argument("--cdl", type=int, default=0, metavar="N", help="the starting epoch of calibration-disambiguation loss")
parser.add_argument("--lr", type=float, default=0.0005, metavar="LR", help="learning rate (default: 0.0005)")
parser.add_argument("--reg", type=float, default=10e-5, metavar="R", help="weight decay")
parser.add_argument("--L", type=int, default=128, metavar="S", help="dimension")
parser.add_argument("--opt", type=str, default="SGD", help="optimizer")
parser.add_argument("--data_path", type=str, default="./data/", help="dataset Path")
parser.add_argument("--index", type=str, default="index")
parser.add_argument("--ds", type=str, default="MNIST_MIPL", help="MNIST_MIPL, FMNIST_MIPL, ...")
parser.add_argument("--ds_suffix", type=str, default="1", help="the specific type of the data set")
parser.add_argument("--bs_tr", type=int, default=1, help="batch_size_train")
parser.add_argument("--nr_fea", type=int, default=784, help="feature dimension of an instance")
parser.add_argument("--nr_class", type=int, default=5, help="classes of bag")
parser.add_argument("--nr_bins", type=int, default=15, help="the number of bins for computing ECE")
parser.add_argument("--out_dir", type=str, default="./exp", help="output path")  
parser.add_argument("--normalize", type=str2bool, default=False, help="normalize the dataset, True or False")
parser.add_argument("--att", type=str, default="DAM", help="DAM, SAM, MAM")
parser.add_argument('--lt', type=str, default="CC", help="two distinct implementations of CDL")
parser.add_argument("--gamma", type=float, default=1., help="gamma in focal loss (candidate label set)")
parser.add_argument('--init_tau', type=float, default=5.0, help='initialized tau for MAM')
parser.add_argument('--min_tau', type=float, default=0.1, help='minimum tau for MAM')
parser.add_argument('--decay_tau', type=float, default=0.05, help='tau decay for MAM')

parser.add_argument('--smoke_test', action='store_true', default=False, help='smoke_test, True or False')

args = parser.parse_args()

seed_everything(args.seed)  

args.cuda = not args.no_cuda and torch.cuda.is_available()
device = torch.device("cuda")
if args.cuda:
    print("\nGPU is available!")

all_folds = ['index1.mat', 'index2.mat', 'index3.mat', 'index4.mat', 'index5.mat',
             'index6.mat', 'index7.mat', 'index8.mat', 'index9.mat', 'index10.mat']  
if args.smoke_test:
    all_folds = ["index1.mat"]

if args.ds == 'MNIST_MIPL':
    args.nr_class = 5
    args.nr_fea = 784
    args.L = 128
    args.cdl = 70
elif args.ds == 'FMNIST_MIPL':
    args.nr_class = 5
    args.nr_fea = 784
    args.L = 128
    args.cdl = 70
elif args.ds == 'Birdsong_MIPL':
    args.nr_class = 13
    args.nr_fea = 38
    args.L = 128
    args.cdl = 30
elif args.ds == 'SIVAL_MIPL':
    args.nr_class = 25
    args.nr_fea = 30
    args.L = 128
    args.cdl = 30
elif args.ds == 'CRC_MIPL':
    args.nr_class = 7
    args.L = 512
    args.cdl = 30
    if "Row" in args.ds_suffix:
        args.nr_fea = 9
    elif "SBN" in args.ds_suffix:
        args.nr_fea = 15
    elif "KMeansSeg" in args.ds_suffix:
        args.nr_fea = 6
    elif "SIFT" in args.ds_suffix:
        args.nr_fea = 128
    elif "R34" in args.ds_suffix:
        args.nr_fea = 1000


full_project = args.att + args.lt
if args.ds != 'CRC_MIPL':
    dataset = args.ds + '_r' + args.ds_suffix
else:
    dataset = args.ds + '_' + args.ds_suffix
print("Full_project:", full_project)
print('The dataset is %s with %d dimensions and %d classes.' % (dataset, args.nr_fea, args.nr_class))

def evaluate(loader, model):
    '''
    model testing
    '''
    ece_criterion = ECELoss_SM(n_bins=args.nr_bins).cuda()
    model.eval()
    all_true_bag_lab = []
    all_pred_bag_lab = []
    all_pred_bag_prob = np.empty((0, args.nr_class))
    for data, _, true_bag_lab, _ in loader:
        data = data.to(device)
        true_bag_lab = true_bag_lab.to(device)
        data = data.to(torch.float32)  
        true_bag_lab = true_bag_lab.to(torch.float32)
        probs = model.evaluate_objective(data, args) 
        all_pred_bag_prob = np.vstack((all_pred_bag_prob, probs.detach().cpu().numpy()))
        _, pred_bag_lab = torch.max(probs.data, 1)
        all_true_bag_lab.append(true_bag_lab.item())
        all_pred_bag_lab.append(pred_bag_lab.item())

    all_true_bag_lab = np.array(all_true_bag_lab)
    acc = accuracy_score(all_true_bag_lab, all_pred_bag_lab) * 100
    ECE = ece_criterion(torch.from_numpy(all_pred_bag_prob), torch.from_numpy(all_true_bag_lab)) * 100 

    return acc, ECE[0]
        

def train(epoch):
    '''
    model training
    '''
    model.train()
    train_loss = 0.0
    for _, (data, partial_bag_lab, true_bag_lab, index) in enumerate(train_loader):
        if args.cuda:
            data, partial_bag_lab, true_bag_lab = data.cuda(), partial_bag_lab.cuda(), true_bag_lab.cuda()           
        data, partial_bag_lab, true_bag_lab = Variable(data), Variable(partial_bag_lab), Variable(true_bag_lab) 
        data = data.to(torch.float32)
        partial_bag_lab = partial_bag_lab.to(torch.float32)
        true_bag_lab = true_bag_lab.to(torch.float32)
        # reset gradients
        optimizer.zero_grad()
        # calculate loss and metrics
        loss, new_partial_bag_lab = model.calculate_objective(data, partial_bag_lab, epoch, args)
        train_loss += loss.item()
        alpha = alpha_list[epoch - 1]
        new_partial_bag_lab = new_partial_bag_lab.cpu().detach().numpy()  
        partial_bag_lab = partial_bag_lab.cpu().detach().numpy()  
        new_label = (alpha * partial_bag_lab + (1.0 - alpha) * new_partial_bag_lab)  
        new_label = np.squeeze(new_label, axis=0)  
        train_loader.dataset.train_partial_bag_lab_list[index] = new_label 
        # backward pass
        loss.backward()
        optimizer.step()
    # calculate loss and error for epoch
    train_loss /= len(train_loader)
    if epoch == 1 or (epoch) % 10 == 0:
        print("Epoch: {}, Train loss: {:.4f}.".format(epoch, train_loss))

    return model, train_loss


def adjust_alpha(epochs):
    """
    alpha in Equation (9)
    $\\lambda^{(t)} = \frac{T-t}{T}$
    """
    alpha_list = [1.0] * epochs
    for ep in range(epochs):
        alpha_list[ep] = (epochs - ep) / (epochs)
    return alpha_list


if __name__ == "__main__":
    time_s = time.time()
    out_path = args.out_dir + "/res_" + full_project + "_" + dataset + \
                "_" + args.opt + "_lr" + str(args.lr) + \
                "_ep" + str(args.epochs) + "_gamma" + str(args.gamma) + \
                str(time.strftime("_%Y%m%d_%H%M%S", time.localtime()))
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    # ----------- Report the training process -------------
    log_name = full_project + "_" + dataset + "_" + str(
        time.strftime("_%Y%m%d_%H%M%S", time.localtime())) + ".txt"
    f = open(os.path.join(out_path, log_name), "w")
    sys.stdout = f
    print("full_project:", full_project)
    print('The dataset is %s with %d dimensions and %d classes.' % (dataset, args.nr_fea, args.nr_class))

    alpha_list = adjust_alpha(args.epochs)
    num_trial = 1
    num_fold = len(all_folds)
    loader_kwargs = {"num_workers": 1, "pin_memory": True} if args.cuda else {}
    data_path = os.path.join(args.data_path, args.ds)
    index_path = os.path.join(data_path, args.index)
    mat_name = dataset + '.mat'
    mat_path = os.path.join(data_path, mat_name)
    ds_name = mat_name[0:-4]
    all_ins_fea, bag_idx_of_ins, dummy_ins_lab, bag_lab, partial_bag_lab, partial_bag_lab_processed = \
            load_data_mat(mat_path, args.nr_fea, args.nr_class, normalize=args.normalize) 
    
    all_accuracy = np.empty((num_trial, num_fold))
    all_ECE = np.empty((num_trial, num_fold))
    for trial_i in range(num_trial):
        for fold_i in range(num_fold):
            print('\n---------------- time: %d, fold: %d ----------------' % (trial_i + 1, fold_i + 1))
            idx_file = index_path + '/' + all_folds[fold_i]
            # load the index and dataset
            idx_tr, idx_te = load_idx_mat(idx_file)  
            train_loader = data_utils.DataLoader(
                MIPLDataloader(all_ins_fea, bag_idx_of_ins, dummy_ins_lab, bag_lab, partial_bag_lab_processed, 
                               idx_tr, idx_te, args, seed=args.seed, train=True, normalize=args.normalize),
                                batch_size=args.bs_tr, shuffle=True, **loader_kwargs)
            test_loader = data_utils.DataLoader(
                MIPLDataloader(all_ins_fea, bag_idx_of_ins, dummy_ins_lab, bag_lab, partial_bag_lab_processed, 
                               idx_tr, idx_te, args, seed=args.seed, train=False, normalize=args.normalize), 
                               batch_size=args.bs_tr, shuffle=False, **loader_kwargs)

            # ---------------- init model ----------------
            model = GatedAttention(args)
            if args.cuda:
                model.cuda()
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.reg)
            lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)  
            
            # -------------- start training ---------------
            for epoch in range(1, args.epochs + 1):
                model, loss = train(epoch)
                if args.att == "MAM":
                    model.decay_temperature()
                lr_scheduler.step()  
            
            # -------------- start testing ---------------
            test_accuracy, test_ECE = evaluate(test_loader, model)
            print("Epoch: {}, train_loss: {:.3f}, test_acc: {:.3f}, ECE: {:.3f}"
                  .format(epoch, loss, test_accuracy, test_ECE))
            all_ECE[trial_i, fold_i] = test_ECE
            all_accuracy[trial_i, fold_i] = test_accuracy
            print("all_accuracy[%d,%d]: %f" % (trial_i + 1, fold_i + 1, test_accuracy))
            print("all_ECE[%d,%d]: %f" % (trial_i + 1, fold_i + 1, test_ECE))

        print('The mean and std of accuracy at %d folds: %f, %f' % (
            num_fold, np.around(np.mean(all_accuracy[trial_i, :]), 2), np.around(np.std(all_accuracy[trial_i, :]), 2)))
        print('The mean and std of ECE at %d folds: %f, %f' % (
            num_fold, np.around(np.mean(all_ECE[trial_i, :]), 2), np.around(np.std(all_ECE[trial_i, :]), 2)))

    print('\nThe mean and std of accuracy at %d times %d folds: %f, %f' % (
        num_trial, num_fold, np.around(np.mean(all_accuracy), 2), np.around(np.std(all_accuracy), 2)))
    print('The mean and std of ECE at %d times %d folds: %f, %f' % (
        num_trial, num_fold, np.around(np.mean(all_ECE), 2), np.around(np.std(all_ECE), 2)))

    time_e = time.time()
    print("\nRunning time is", time_e - time_s, "seconds.")
    print("Training is finished.")



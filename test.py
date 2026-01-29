#!/usr/bin/env python3
"""
Main script for testing model performace
print top1 and top5 err on the test set.

Author: Luigi Celona
Copyright (c) 2026 Luigi Celona
License: MIT
"""

import os
import time
import torch
import numpy as np
import torchvision
import torch.nn as nn
import argparse
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from dataset import DataSet
from loss import LossFunction
from utils import get_mean_std, get_dataloader, get_test_dataloader, get_torch_network


class Net(nn.Module):
    def __init__(self, args):
        super(Net, self).__init__()
        self.net = get_torch_network(args)
        
        if isinstance(self.net, torchvision.models.squeezenet.SqueezeNet):
            self.net.classifier = nn.AdaptiveAvgPool2d(1)
        else:
            self.net.classifier = nn.Identity()
        dummy_data = torch.randn(1,3,224,224)
        n_feat = self.net(dummy_data).shape[1]
        self.queries = nn.Parameter(torch.randn(3, n_feat))
        self.action_classifier = nn.Linear(n_feat, args.num_class) 
        self.view_classifier = nn.Linear(n_feat, 3)

    def forward(self, x):
        x = self.net(x)
        y_view = self.view_classifier(x)
        weighted_queries = torch.softmax(y_view, 1).unsqueeze(-1) * self.queries[None]
        x_action = torch.mul(x.unsqueeze(1), weighted_queries).sum(1)
        y_action = self.action_classifier(x_action)
        return x, y_view, x_action, y_action


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-net', type=str, required=True, help='net type')
    parser.add_argument('-dataset', required=True, type=str)
    parser.add_argument("-data_path" , required=True, help='path to the dataset')
    parser.add_argument('-gpu', type=bool, default=True, help='use gpu or not')
    parser.add_argument('-b', type=int, default=16, help='batch size for dataloader')
    parser.add_argument('-num_class', type=int, default=22, help='the number of the classes')
    parser.add_argument('-pretrain', default=True, help='whether the pretrain model is used')
    args = parser.parse_args()

    device = torch.device("cuda" if args.gpu else "cpu")

#load model from the checkpoint path
    net = Net(args).to(device) 
    ckpt_fn = os.path.join(f"ckpts/{args.dataset}.pth")
    print(f"load weigths from {ckpt_fn}")
    checkpoint = torch.load(ckpt_fn, map_location=device)
    if 'model' in checkpoint:
        net.load_state_dict(checkpoint['model'])
    else:
        net.load_state_dict(checkpoint)
    net.eval()

# prepare test data
    _, _, _, _, testloader, testloadertxt = get_dataloader(args.data_path, args.dataset)
    mean, std = get_mean_std(args.dataset)
    test_datasets = DataSet(testloader, testloadertxt, mean, std, flag='val')
    test_loader = get_test_dataloader(
        dataset = test_datasets,
        num_workers=4,
        batch_size=args.b,
        shuffle=False
    )

# start testing
    correct_1 = 0.0
    correct_5 = 0.0
    total = 0

    labels = []
    preds = []
    with torch.no_grad():
        for n_iter, (image, label) in enumerate(test_loader):
            print("iteration: {}\ttotal {} iterations".format(n_iter + 1, len(test_loader)))

            if args.gpu:
                image = image.cuda()
                label = label.cuda()

            start = time.perf_counter()
            _, _, _, output = net(image)

            end = time.perf_counter()
            timed = end - start
            print('time', timed)

            _, pred = output.topk(5, 1, largest=True, sorted=True)
            labels.append(label.cpu())
            preds.append(pred.cpu())

            label = label.view(label.size(0), -1).expand_as(pred)
            correct = pred.eq(label).float()

            #compute top 5
            correct_5 += correct[:, :5].sum()

            #compute top1
            correct_1 += correct[:, :1].sum()

    labels = torch.cat(labels)
    preds = torch.cat(preds)

    output_fn = ckpt_fn[:-4]
    if not os.path.exists(output_fn):
        os.makedirs(output_fn)
    with open(output_fn+'/labels.txt', 'w') as f:
        for fn, l in zip(test_datasets.imgs, labels):
            f.write(f"{fn},{l}\n")

    with open(output_fn+'/preds.txt', 'w') as f:
        for fn, p in zip(test_datasets.imgs, preds):
            f.write("%s,%s\n" % (fn, ','.join(str(e) for e in p.tolist())))

    plt, ax = plt.subplots(figsize=(17,16))
    ConfusionMatrixDisplay.from_predictions(labels, preds[:,0],
                                            normalize='true',
                                            values_format='.2f',
                                            ax=ax)
    plt.savefig(output_fn+'/cm.pdf', bbox_inches='tight')

    print()
    print("Top 1 err: ", 1 - correct_1 / len(test_loader.dataset))
    print("Top 5 err: ", 1 - correct_5 / len(test_loader.dataset))
    print("Parameter numbers: {}".format(sum(p.numel() for p in net.parameters())))
    with open(output_fn+'/stats.txt', 'w') as f:
        f.write("Top 1 acc: %.4f\n" % (correct_1 / len(test_loader.dataset)).item())
        f.write("Top 5 acc: %.4f\n" % (correct_5 / len(test_loader.dataset)).item())
        f.write("Parameter numbers: {}".format(sum(p.numel() for p in net.parameters())))

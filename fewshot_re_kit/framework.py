import math
import os
try:
    import sklearn.metrics as sklearn_metrics
except Exception:
    sklearn_metrics = None
import numpy as np
import sys
import time
from . import sentence_encoder
from . import data_loader
import torch
from torch import autograd, optim, nn
from torch.autograd import Variable
from torch.nn import functional as F
# from pytorch_pretrained_bert import BertAdam
from models.loss_ablation import crossn_ablation_loss
try:
    from transformers import AdamW, get_linear_schedule_with_warmup
except ImportError:
    from transformers import AdamW, WarmupLinearSchedule

    def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
        return WarmupLinearSchedule(
            optimizer,
            warmup_steps=num_warmup_steps,
            t_total=num_training_steps,
        )
from tqdm import tqdm
import json
from random import randint

import matplotlib.pyplot as plt
from pylab import * 

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import datetime

def warmup_linear(global_step, warmup_step):
    if global_step < warmup_step:
        return global_step / warmup_step
    else:
        return 1.0

def save(x, name):
    with open(name, 'a') as file:
        file.write(str(x) + '\n')


class FewShotREModel(nn.Module):
    def __init__(self, my_sentence_encoder):
        '''
        sentence_encoder: Sentence encoder

        You need to set self.cost as your own loss function.
        '''
        nn.Module.__init__(self)
        self.sentence_encoder = nn.DataParallel(my_sentence_encoder)
        self.cost = nn.CrossEntropyLoss()

    def forward(self, support, query, N, K, Q):
        '''
        support: Inputs of the support set.
        query: Inputs of the query set.
        N: Num of classes
        K: Num of instances for each class in the support set
        Q: Num of instances for each class in the query set
        return: logits, pred
        '''
        raise NotImplementedError

    def loss(self, logits, label):
        '''
        logits: Logits with the size (..., class_num)
        label: Label with whatever size.
        return: [Loss] (A single value)
        '''
        N = logits.size(-1)
        # print(logits)
        return self.cost(logits.view(-1, N), label.view(-1))

    def accuracy(self, pred, label):
        '''
        pred: Prediction results with whatever size
        label: Label with whatever size
        return: [Accuracy] (A single value)
        '''
        return torch.mean((pred.view(-1) == label.view(-1)).type(torch.FloatTensor))


class FewShotREFramework:

    def __init__(self, train_data_loader, val_data_loader, test_data_loader, adv_data_loader=None, adv=False, d=None):
        '''
        train_data_loader: DataLoader for training.
        val_data_loader: DataLoader for validating.
        test_data_loader: DataLoader for testing.
        '''
        self.train_data_loader = train_data_loader
        self.val_data_loader = val_data_loader
        self.test_data_loader = test_data_loader
        self.adv_data_loader = adv_data_loader
        self.adv = adv
        if adv:
            self.adv_cost = nn.CrossEntropyLoss()
            self.d = d
            self.d.cuda()

        # torch.autograd.set_detect_anomaly(True)

        # self.recover = RecoverabilityMeter(ks=(2, 3, 5), margin_eps=(0.1, 0.2, 0.5, 1.0), normalize=True)

    def __load_model__(self, ckpt):
        '''
        ckpt: Path of the checkpoint
        return: Checkpoint dict
        '''
        if os.path.isfile(ckpt):
            checkpoint = torch.load(ckpt)
            print("Successfully loaded checkpoint '%s'" % ckpt)
            return checkpoint
        else:
            raise Exception("No checkpoint found at '%s'" % ckpt)

    def item(self, x):
        '''
        PyTorch before and after 0.4
        '''
        torch_version = torch.__version__.split('.')
        if int(torch_version[0]) == 0 and int(torch_version[1]) < 4:
            return x[0]
        else:
            return x.item()

    def train(self,
              model,
              model_name,
              B, N_for_train, N_for_eval, K, Q,
              na_rate=0,
              learning_rate=1e-5,
              lr_step_size=20000,
              weight_decay=1e-5,

              train_iter=30000,
              val_iter=1000,
              val_step=2000, 
              test_iter=1000,

              load_ckpt=None,
              save_ckpt=None,
              pytorch_optim=optim.SGD,
              bert_optim=False,
              warmup=True,
              warmup_step=300,
              grad_iter=1,
              fp16=False,
              pair=False,
              adv_dis_lr=1e-1,
              adv_enc_lr=1e-1,
              use_sgd_for_bert=False):
        '''
        model: a FewShotREModel instance
        model_name: Name of the model
        B: Batch size
        N: Num of classes for each batch
        K: Num of instances for each class in the support set
        Q: Num of instances for each class in the query set
        ckpt_dir: Directory of checkpoints
        learning_rate: Initial learning rate
        lr_step_size: Decay learning rate every lr_step_size steps
        weight_decay: Rate of decaying weight
        train_iter: Num of iterations of training
        val_iter: Num of iterations of validating
        val_step: Validate every val_step steps
        test_iter: Num of iterations of testing
        '''
        print("Start training...")

        torch.autograd.set_detect_anomaly(True) 
        # Init
        if bert_optim:
            print('Use bert optim!')
            parameters_to_optimize = list(model.named_parameters())
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            parameters_to_optimize = [
                {'params': [p for n, p in parameters_to_optimize
                            if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
                {'params': [p for n, p in parameters_to_optimize
                            if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
            ]
            if use_sgd_for_bert:
                optimizer = torch.optim.SGD(parameters_to_optimize, lr=learning_rate)
            else:
                optimizer = AdamW(parameters_to_optimize, lr=learning_rate, correct_bias=False)
            if self.adv:
                optimizer_encoder = AdamW(parameters_to_optimize, lr=1e-5, correct_bias=False)
            scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_step,
                                                        num_training_steps=train_iter)
        else:
            optimizer = pytorch_optim(model.parameters(),
                                      learning_rate, weight_decay=weight_decay)
            if self.adv:
                optimizer_encoder = pytorch_optim(model.parameters(), lr=adv_enc_lr)

            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=lr_step_size)
        if self.adv:
            optimizer_dis = pytorch_optim(self.d.parameters(), lr=adv_dis_lr)

        if load_ckpt:
            state_dict = self.__load_model__(load_ckpt)['state_dict']
            own_state = model.state_dict()
            for name, param in state_dict.items():
                if name not in own_state:
                    print('ignore {}'.format(name))
                    continue
                print('load {} from {}'.format(name, load_ckpt))
                own_state[name].copy_(param)
            start_iter = 0
        else:
            start_iter = 0

        if fp16:
            from apex import amp
            model, optimizer = amp.initialize(model, optimizer, opt_level='O1')

        model.train()
        if self.adv:
            self.d.train()

        # Training
        best_acc = 0
        iter_loss = 0.0
        iter_loss_dis = 0.0
        iter_right = 0.0
        iter_right_dis = 0.0
        iter_sample = 0.0

        stage1_epochs = 10000

        all_area = []
        all_sigma = []

        # print("epoch:Current system time:", datetime.datetime.now())
        for it in range(start_iter, start_iter + train_iter):
            # N_for_train = randint(3, 9)
            if pair:
                batch, label = next(self.train_data_loader)
                if torch.cuda.is_available():
                    for k in batch:
                        batch[k] = batch[k].cuda()
                    label = label.cuda()
                logits, pred = model(batch, N_for_train, K,
                                     Q * N_for_train + na_rate * Q)
            else:
                support, query, label, rel_text, support_head_entity, support_till_entity, query_head_entity, query_till_entity = next(
                    self.train_data_loader)
                if torch.cuda.is_available():
                    for k in support:
                        support[k] = support[k].cuda()
                    for k in query:
                        query[k] = query[k].cuda()

                    for k in rel_text:
                        rel_text[k] = rel_text[k].cuda()

                    label = label.cuda()

                logits, pred = model(support, query, rel_text, support_head_entity, support_till_entity,
                                                   query_head_entity, query_till_entity, N_for_train, K,
                                                   Q * N_for_train + na_rate * Q, label, flag, it, train_iter, stage1_epochs)


            loss = model.loss(logits, label) / float(grad_iter)
            right = model.accuracy(pred, label)
            

            if fp16:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
                # torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), 10)
            else:
                # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10)

            if it % grad_iter == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            # Adv part
            if self.adv:
                support_adv = next(self.adv_data_loader)
                if torch.cuda.is_available():
                    for k in support_adv:
                        support_adv[k] = support_adv[k].cuda()

                features_ori = model.sentence_encoder(support)
                features_adv = model.sentence_encoder(support_adv)
                features = torch.cat([features_ori, features_adv], 0)
                total = features.size(0)
                dis_labels = torch.cat([torch.zeros((total // 2)).long().cuda(),
                                        torch.ones((total // 2)).long().cuda()], 0)
                dis_logits = self.d(features)
                loss_dis = self.adv_cost(dis_logits, dis_labels)
                _, pred = dis_logits.max(-1)
                right_dis = float((pred == dis_labels).long().sum()) / float(total)

                loss_dis.backward(retain_graph=True)
                optimizer_dis.step()
                optimizer_dis.zero_grad()
                optimizer_encoder.zero_grad()

                loss_encoder = self.adv_cost(dis_logits, 1 - dis_labels)

                loss_encoder.backward(retain_graph=True)
                optimizer_encoder.step()
                optimizer_dis.zero_grad()
                optimizer_encoder.zero_grad()

                iter_loss_dis += self.item(loss_dis.data)
                iter_right_dis += right_dis

            iter_loss += self.item(loss.data)
            iter_right += self.item(right.data)
            iter_sample += 1
            if self.adv:
                sys.stdout.write(
                    'step: {0:4} | loss: {1:2.6f}, accuracy: {2:3.2f}%, dis_loss: {3:2.6f}, dis_acc: {4:2.6f}'
                    .format(it + 1, iter_loss / iter_sample,
                            100 * iter_right / iter_sample,
                            iter_loss_dis / iter_sample,
                            100 * iter_right_dis / iter_sample) + '\r')
            else:
                # self.record_train_epoch.append(it + 1)
                # save(it + 1, 'epoch.txt')
                # self.record_train_loss.append(iter_loss / iter_sample)
                # save(iter_loss / iter_sample, 'loss.txt')

                sys.stdout.write(
                    'step: {0:4} | loss: {1:2.6f}, accuracy: {2:3.2f}%'.format(it + 1, iter_loss / iter_sample,
                                                                               100 * iter_right / iter_sample) + '\r')
            sys.stdout.flush()

            if (it + 1) % val_step == 0:
                acc = self.eval(model, B, N_for_eval, K, Q, val_iter,
                                na_rate=na_rate, pair=pair, currt=it, epoch=train_iter, max_epoch=stage1_epochs)
                model.train()
                if acc > best_acc:
                    print('Best checkpoint')
                    torch.save({'state_dict': model.state_dict()}, save_ckpt)
                    best_acc = acc
                iter_loss = 0.
                iter_loss_dis = 0.
                iter_right = 0.
                iter_right_dis = 0.
                iter_sample = 0.
            # torch.save({'state_dict': model.state_dict()}, save_ckpt)
            # print("epoch:Current system time:", datetime.datetime.now())
            # breakpoint()

        # all_area = torch.cat(all_area, dim=0)  # [num_total_triplets]
        # all_sigma = torch.cat(all_sigma, dim=0)
        # print(all_area.min().item())
        # print(all_sigma.min().item())
        print("\n####################\n")
        print("Finish training " + model_name)
        # paint(record_train_epoch, record_train_loss)

    def train_stag2(self,
              model,
              model_name,
              B, N_for_train, N_for_eval, K, Q,
              na_rate=0,
              learning_rate=1e-3,  # stage2 训练插件，lr 可以比原来大一点
              lr_step_size=20000,
              weight_decay=1e-5,
              train_iter=30000,
              val_iter=1000,
              val_step=1000,
              test_iter=3000,
              load_ckpt=None,
              save_ckpt=None,
              pytorch_optim=optim.SGD,
              bert_optim=False,
              warmup=True,
              warmup_step=300,
              grad_iter=1,
              fp16=False,
              pair=False,
              adv_dis_lr=1e-1,
              adv_enc_lr=1e-1,
              use_sgd_for_bert=False,
              trainable_keywords=('head.'),):  
        """
        Stage2 plugin-only training:
          

        
        print("Start stage2 plugin-only training...")
        torch.autograd.set_detect_anomaly(True)

        # =========================

        if load_ckpt:
            state_dict = self.__load_model__(load_ckpt)['state_dict']
            own_state = model.state_dict()
            for name, param in state_dict.items():
                if name not in own_state:
                    print('ignore {}'.format(name))
                    continue
                print('load {} from {}'.format(name, load_ckpt))
                own_state[name].copy_(param)
            start_iter = 0
            print('stag_1')
        else:
            start_iter = 0
            print("[WARNING] stage2 stage1/base checkpoint")

        # =========================

        for name, param in model.named_parameters():
            param.requires_grad = False


        # =========================
        trainable_names = []
        trainable_params = []

        for name, param in model.named_parameters():
            if name.startswith("head."):
                print(name)
                param.requires_grad = True
                trainable_names.append(name)
                trainable_params.append(param)

        if len(trainable_params) == 0:
            raise ValueError(
                "please check trainable_keywords，"
            )

        print("\nTrainable parameters (plugin only):")
        for n in trainable_names:
            print("  ", n)
        print("Trainable param num:", sum(p.numel() for p in trainable_params))

        # =========================
        if bert_optim:
            print('Use bert optim for plugin params only!')
            named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            parameters_to_optimize = [
                {'params': [p for n, p in named_params if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
                {'params': [p for n, p in named_params if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
            ]
            if use_sgd_for_bert:
                optimizer = torch.optim.SGD(parameters_to_optimize, lr=learning_rate)
            else:
                optimizer = AdamW(parameters_to_optimize, lr=learning_rate, correct_bias=False)

            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_step,
                num_training_steps=train_iter
            )
        else:
            optimizer = pytorch_optim(trainable_params, learning_rate, weight_decay=weight_decay)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=lr_step_size)

        if self.adv:
            optimizer_dis = pytorch_optim(self.d.parameters(), lr=adv_dis_lr)
            optimizer_encoder = pytorch_optim(trainable_params, lr=adv_enc_lr)

        # =========================
        # 5) fp16
        # =========================
        if fp16:
            from apex import amp
            model, optimizer = amp.initialize(model, optimizer, opt_level='O1')

        model.train()
        # FewShotREFramework.train_stag2(model)
        if self.adv:
            self.d.train_stag2()

        # =========================
        # 6) Training
        # =========================
        best_acc = 0
        iter_loss = 0.0
        iter_loss_dis = 0.0
        iter_right = 0.0
        iter_right_dis = 0.0
        iter_sample = 0.0

        for it in range(start_iter, start_iter + train_iter):
            if pair:
                batch, label = next(self.train_data_loader)
                if torch.cuda.is_available():
                    for k in batch:
                        batch[k] = batch[k].cuda()
                    label = label.cuda()
                logits, pred = model(batch, N_for_train, K, Q * N_for_train + na_rate * Q)
                loss = model.loss(logits, label) / float(grad_iter)
            else:
                support, query, label, rel_text, support_head_entity, support_till_entity, query_head_entity, query_till_entity = next(
                    self.train_data_loader)

                if torch.cuda.is_available():
                    for k in support:
                        support[k] = support[k].cuda()
                    for k in query:
                        query[k] = query[k].cuda()
                    for k in rel_text:
                        rel_text[k] = rel_text[k].cuda()
                    label = label.cuda()

                flag = 'train'
                logits, pred, a, b = model(
                    support, query, rel_text,
                    support_head_entity, support_till_entity,
                    query_head_entity, query_till_entity,
                    N_for_train, K, Q * N_for_train + na_rate * Q,
                    label, flag
                )

                # loss = model.loss(logits, label) / float(grad_iter)
                loss = total_loss

            right = model.accuracy(pred, label)

            if fp16:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 10)

            if it % grad_iter == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            iter_loss += self.item(loss.data)
            iter_right += self.item(right.data)
            iter_sample += 1

            if self.adv:
                sys.stdout.write(
                    'step: {0:4} | loss: {1:2.6f}, accuracy: {2:3.2f}%, dis_loss: {3:2.6f}, dis_acc: {4:2.6f}'
                    .format(it + 1,
                            iter_loss / iter_sample,
                            100 * iter_right / iter_sample,
                            iter_loss_dis / iter_sample,
                            100 * iter_right_dis / iter_sample) + '\r')
            else:
                sys.stdout.write(
                    'step: {0:4} | loss: {1:2.6f}, accuracy: {2:3.2f}%'
                    .format(it + 1,
                            iter_loss / iter_sample,
                            100 * iter_right / iter_sample) + '\r')
            sys.stdout.flush()

            if (it + 1) % val_step == 0:
                acc = self.eval(
                    model, B, N_for_eval, K, Q, val_iter,
                    na_rate=na_rate, pair=pair
                )

                for name, param in model.named_parameters():
                    param.requires_grad = False
                if hasattr(model, "sentence_encoder"):
                    for p in model.sentence_encoder.parameters():
                        p.requires_grad = False
                for name, param in model.named_parameters():
                    if name.startswith("head."):
                        param.requires_grad = True
                model.train()

                if acc > best_acc:
                    print('Best checkpoint')
                    torch.save({'state_dict': model.state_dict()}, save_ckpt)
                    best_acc = acc

                iter_loss = 0.
                iter_loss_dis = 0.
                iter_right = 0.
                iter_right_dis = 0.
                iter_sample = 0.

        print("\n####################\n")
        print("Finish stage2 plugin-only training " + model_name)

    def uncer(self, logits, label, iter_nll, iter_brier, iter_ece):
        logits = logits.view(-1, logits.size(-1))
        nll = F.cross_entropy(logits, label, reduction="mean")
        iter_nll += self.item(nll.data)

        probs = torch.softmax(logits, dim=-1)  # [NQ, N]
        NQ, N = probs.shape
        one_hot = torch.zeros_like(probs)  # [NQ, N]
        one_hot.scatter_(1, label.view(-1, 1), 1.0)
        brier = torch.mean((one_hot - probs) ** 2)
        iter_brier += self.item(brier.data)

        n_bins = 10
        confidences, predictions = probs.max(dim=1)  # [NQ]
        accuracies = (predictions == label).float()
        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
        ece = torch.zeros(1, device=probs.device)
        for i in range(n_bins):
            low = bin_boundaries[i]
            high = bin_boundaries[i + 1]
            if i < n_bins - 1:
                in_bin = (confidences >= low) & (confidences < high)
            else:
                in_bin = (confidences >= low) & (confidences <= high)
            num_in_bin = in_bin.sum().item()
            if num_in_bin == 0:
                continue
            acc_in_bin = accuracies[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            ece += (num_in_bin / NQ) * torch.abs(acc_in_bin - conf_in_bin)
        iter_ece += self.item(ece.data)
        return iter_nll, iter_brier, iter_ece

    def eval(self,
             model,
             B, N, K, Q,
             eval_iter,
             na_rate=0,
             pair=False,
             ckpt=None,
             currt=0,
             epoch=0,
             max_epoch=0):
        '''
        model: a FewShotREModel instance
        B: Batch size
        N: Num of classes for each batch
        K: Num of instances for each class in the support set
        Q: Num of instances for each class in the query set
        eval_iter: Num of iterations
        ckpt: Checkpoint path. Set as None if using current model parameters.
        return: Accuracy
        '''
        print("")

        model.eval()
        if ckpt is None:
            print("Use val dataset")
            eval_dataset = self.val_data_loader
            # eval_dataset = self.test_data_loader
        else:
            print("Use test dataset")
            if ckpt != 'none':
                state_dict = self.__load_model__(ckpt)['state_dict']
                own_state = model.state_dict()
                for name, param in state_dict.items():
                    if name not in own_state:
                        continue
                    own_state[name].copy_(param)
            eval_dataset = self.test_data_loader
            # eval_dataset = self.val_data_loader

        ###TODO
        # import pdb
        # pdb.set_trace()
        # import pdb
        # pdb.set_trace()

        iter_right = 0.0
        iter_sample = 0.0

        iter_nll = 0.0
        iter_brier = 0.0
        iter_ece = 0.0


        l_pos, l_neg_max, margin = 0.0, 0.0, 0.0
        # l_pos, l_neg_max, margin = [], [], []
        all_e_dist = 0.0
        all_dist = 0.0
        all_prob = 0.0

        all_area = []
        all_sigma = []

        with torch.no_grad():
            for it in range(eval_iter):
                if pair:
                    batch, label = next(eval_dataset)
                    if torch.cuda.is_available():
                        for k in batch:
                            batch[k] = batch[k].cuda()  # batch[k].shape [400, 128]
                            # import pdb
                            # pdb.set_trace()
                        label = label.cuda()  # label.shape [80]
                    logits, pred = model(batch, N, K, Q * N + Q * na_rate)             

                else:
                    # support, query, label, rel_text = next(eval_dataset)
                    support, query, label, rel_text, support_head_entity, support_till_entity, query_head_entity, query_till_entity = next(
                        eval_dataset)
                    if torch.cuda.is_available():
                        for k in support:
                            support[k] = support[k].cuda()
                        for k in query:
                            query[k] = query[k].cuda()

                        for k in rel_text:
                            rel_text[k] = rel_text[k].cuda()

                        label = label.cuda()
                    flag = 'test'
                    logits, pred = model(support, query, rel_text, support_head_entity,
                                                        support_till_entity,
                                                        query_head_entity, query_till_entity, N, K, Q * N + Q * na_rate,
                                                        label, flag, currt=it, epoch=epoch, stage1_epochs=max_epoch)

                right = model.accuracy(pred, label)
                # print("Start:Current system time:", datetime.datetime.now())
                # breakpoint()
                iter_right += self.item(right.data)
                iter_sample += 1

                sys.stdout.write(
                    '[EVAL] step: {0:4} | accuracy: {1:3.2f}%'.format(it + 1, 100 * iter_right / iter_sample) + '\r')
                sys.stdout.flush()

            print("")

        return iter_right / iter_sample

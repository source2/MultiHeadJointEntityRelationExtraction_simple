# -*- coding: utf-8 -*-

# @Author  : xmh
# @Time    : 2021/4/13 22:28
# @File    : trainer_std.py

"""
file description:：

"""
import sys

sys.path.append('/home/xieminghui/Projects/MultiHeadJointEntityRelationExtraction_simple/')  # 添加路径

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from utils.config import Config, USE_CUDA

from data_loader.data_process import ModelDataPreparation
import math

from seqeval.metrics import f1_score
from seqeval.metrics import precision_score
from seqeval.metrics import accuracy_score
from seqeval.metrics import recall_score
from seqeval.metrics import classification_report
import numpy as np
import codecs
import random
# import neptune
from torch.utils.tensorboard import SummaryWriter
import os
from mains.trainer_base import BaseTrainer
from utils.common import get_embedding_pre, compute_relation_accuracy

config_global = Config()
if config_global.use_adv:
    from modules.joint_model_adv import JointModel
else:
    from modules.joint_model import JointModel

writer = SummaryWriter('../record/log')  # tensorboard日志文件的存储目录


class Trainer(BaseTrainer):
    def convert2StandardOutput(self, data_item, loc, token_pred, pred_rel_list):
        return super().convert2StandardOutput(data_item, loc, token_pred, pred_rel_list, include_types=True)

    def resume_work(self):
        # 恢复模型，继续训练
        checkpoint = torch.load(self.config.checkpoint_path_resume)
        self.model.load_state_dict(checkpoint['model_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_dict'])
        
        return checkpoint['epoch'] + 1
        
    def controller(self):
        
        self.print_model()
        # 断点继续训练的代码
        epoch_start = 0
        if self.config.use_resume:
            print("resume training...")
            epoch_start = self.resume_work()
        if self.config.use_adv:
            model_name = 'adv'
        elif self.config.encode_name == 'gru':
            model_name = 'gru'
        elif self.config.encode_name == 'albert':
            model_name = 'albert'
        elif self.config.encode_name == 'bert':
            model_name = 'bert'
            
        precision_score_final_eval_best = 0
        for epoch in range(epoch_start, self.config.epochs):
            print("Epoch: {}".format(epoch))
            ner_loss_final_train, rel_loss_final_train, f1_ner_final_train, precision_score_final_train \
                = self.train(epoch)
            
            if (epoch + 1) % 1 == 0:
                self.predict_sample()

            if (epoch + 1) % 1 == 0:
                ner_loss_final_eval, rel_loss_final_eval, f1_ner_final_eval, precision_score_final_eval \
                    = self.evaluate(epoch)
                # 模型保存模块
                if epoch > 8 and precision_score_final_eval > precision_score_final_eval_best:
                    precision_score_final_eval_best = precision_score_final_eval
                    torch.save({
                        'epoch': epoch + 1, 'model_dict': model.state_dict(), 'precision_best': precision_score_final_eval_best,
                        'f1_best': f1_ner_final_eval,
                        'optimizer': self.optimizer.state_dict(),
                    },
                        self.config.model_best_save_path + model_name + str(epoch) + 'm-' + 'p' + str(
                            "%.2f" % precision_score_final_eval) +
                        'f' + str("%.2f" % f1_ner_final_eval) + 'n' + str(
                            "%.2f" % ner_loss_final_eval) +
                        'r' + str("%.2f" % rel_loss_final_eval) + '.pth'
                    )
            # 用于断点继续训练, 这里面保存的是训练时的评价指标，因为目前checkpoint不和eval过程产生联系
            if epoch > 0 and (epoch+1) % 2 == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_dict': self.model.state_dict(), 'optimizer_dict': self.optimizer.state_dict(),
                    'scheduler_dict': self.scheduler.state_dict(),
                    'precision_score': precision_score_final_train,
                    'f1_score': f1_ner_final_train,
                    'ner_loss': ner_loss_final_train,
                    'rel_loss': rel_loss_final_train,
                }
                if not os.path.exists(self.config.checkpoint_path):
                    os.mkdir(self.config.checkpoint_path)
                torch.save(checkpoint,
                           self.config.checkpoint_path + model_name + str(epoch) + 'm-' + 'ck' + 'p' + str(
                               "%.2f" % precision_score_final_train) +
                           'f' + str("%.2f" % f1_ner_final_train) + 'n' + str(
                               "%.2f" % ner_loss_final_train) +
                           'r' + str("%.2f" % rel_loss_final_train) + '.pth'
                           )
    
    def recorder(self, epoch, ner_loss_final, rel_loss_final, f1_ner_final, precision_score_final, mode):
        # 实验效果记录模块 tensorboard 记录代码
        writer.add_scalar('Loss/'+mode+'_ner_loss', ner_loss_final, epoch)
        writer.add_scalar('Loss/'+mode+'_rel_loss', rel_loss_final, epoch)
        writer.add_scalar('Accuracy/'+mode+'_ner_f1', f1_ner_final, epoch)
        writer.add_scalar('Accuracy/'+mode+'_rel_ps', precision_score_final, epoch)

        # pbar.set_description('TRAIN LOSS: {}'.format(loss_total/self.num_sample_total))

        # neptune 记录代码
        # neptune.log_metric("train ner loss", loss_ner_total/self.num_sample_total)
        # neptune.log_metric("train ner f1 score", f1_ner_total/self.num_sample_total*self.config.batch_size)
        # neptune.log_metric("train rel precission score", correct_score_total / len(self.train_dataset))
    
    def update(self, loss):
        self.optimizer.zero_grad()
        loss.backward()  # retain_graph=True
        self.optimizer.step()
    
    def train(self, epoch):
        print('STARTING TRAIN...')
        self.num_sample_total = len(self.train_dataset) * self.config.batch_size
        pbar = tqdm(enumerate(self.train_dataset), total=len(self.train_dataset))
        loss_total, loss_ner_total, loss_rel_total, f1_ner_total, correct_score_total = 0, 0, 0, 0, 0
        for i, data_item in pbar:
            loss_ner, loss_rel, pred_ner, pred_rel = self.model(data_item)
            # loss_ner, loss_rel, pred_ner, pred_rel, f1_ner = self.train_batch(data_item)
            pred_token_type = self.restore_ner(pred_ner, data_item['mask_tokens'])
            f1_ner = f1_score(data_item['token_type_origin'], pred_token_type)
            
            loss_total += (float(loss_ner) + float(loss_rel))
            loss_ner_total += float(loss_ner)
            loss_rel_total += float(loss_rel)
            f1_ner_total += f1_ner
            
            correct_score = compute_relation_accuracy(pred_rel, data_item['pred_rel_matrix'])
            correct_score_total += correct_score

            loss = (loss_ner + loss_rel)
            self.update(loss)
        
        ner_loss_final_train = loss_ner_total / self.num_sample_total
        rel_loss_final_train = loss_rel_total / self.num_sample_total
        f1_ner_final_train = f1_ner_total / self.num_sample_total * self.config.batch_size
        precision_score_final_train = correct_score_total / len(self.train_dataset)
        print(
            "train ner loss: {0}, rel loss: {1}, f1 score: {2}, precission score: {3}".format(ner_loss_final_train,
                                                                                              rel_loss_final_train,
                                                                                              f1_ner_final_train,
                                                                                              precision_score_final_train))

        self.recorder(epoch, ner_loss_final_train, rel_loss_final_train, f1_ner_final_train, precision_score_final_train,
                     mode='train')
        
        return ner_loss_final_train, rel_loss_final_train, f1_ner_final_train, precision_score_final_train
    
    def evaluate(self, epoch):
        ner_loss_final_eval, rel_loss_final_eval, f1_ner_final_eval, precision_score_final_eval = super().evaluate()
        self.recorder(epoch, ner_loss_final_eval, rel_loss_final_eval, f1_ner_final_eval, precision_score_final_eval,
                      mode='eval')
        return ner_loss_final_eval, rel_loss_final_eval, f1_ner_final_eval, precision_score_final_eval


if __name__ == '__main__':
    # neptune.init(
    #     api_token='eyJhcGlfYWRkcmVzcyI6Imh0dHBzOi8vdWkubmVwdHVuZS5haSIsImFwaV91cmwiOiJodHRwczovL3VpLm5lcHR1bmUuYWkiLCJhcGlfa2V5IjoiNTM3OTQzY2ItMzRhNC00YjYzLWJhMTktMzI0NTk4NmM4NDc3In0=',
    #     project_qualified_name='mangopudding/MultiHeadJointEntityRelationExtraction-simple')
    # neptune.create_experiment('rel_train')
    config = Config()
    if config.use_attention:
        print("use attention")
    if config.use_jieba:
        print("use jieba")
    print("do not use tanh")
    print("学习率：{}".format(config.lr))
    print("teach_rate: {}".format(config.teach_rate))
    if config.use_pred_embedding:
        embedding_pre = get_embedding_pre()
    else:
        embedding_pre = None
    data_processor = ModelDataPreparation(config)
    train_loader, dev_loader, test_loader = data_processor.get_train_dev_data(
        '../data/train_data.json',
        '../data/dev_data.json',
        '../data/predict.json')
    print(len(train_loader), len(dev_loader), len(test_loader))
    model = JointModel(config, embedding_pre)
    # train_loader, dev_loader, test_loader = data_processor.get_train_dev_data('../data/train_data_small.json')
    trainer = Trainer(model, config, train_loader, dev_loader, test_loader, data_processor.token2id)
    trainer.controller()

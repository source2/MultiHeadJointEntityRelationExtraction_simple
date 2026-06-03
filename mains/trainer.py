# -*- coding: utf-8 -*-

# @Author  : xmh
# @Time    : 2021/3/3 17:28
# @File    : trainer.py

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
from modules.joint_model import JointModel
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
from mains.trainer_base import BaseTrainer
from utils.common import get_embedding_pre, compute_relation_accuracy

writer = SummaryWriter('../record/log')  # tensorboard日志文件的存储目录

class Trainer(BaseTrainer):
    def train(self):
        print('STARTING TRAIN...')
        self.num_sample_total = len(train_loader) * self.config.batch_size
        f1_ner_total_best = 0
        self.print_model()
        for epoch in range(self.config.epochs):
            print("Epoch: {}".format(epoch))
            pbar = tqdm(enumerate(self.train_dataset), total=len(self.train_dataset))
            loss_ner_total, loss_rel_total, f1_ner_total, correct_score_total = 0, 0, 0, 0
            for i, data_item in pbar:
                loss_ner, loss_rel, pred_ner, pred_rel, f1_ner = self.train_batch(data_item)

                # loss_total += (float(loss_ner) + float(loss_rel))
                # loss_ner_total += loss_ner
                # loss_rel_total += loss_rel
                loss_ner_total += float(loss_ner)
                loss_rel_total += float(loss_rel)
                f1_ner_total += f1_ner
                
                correct_score = compute_relation_accuracy(pred_rel, data_item['pred_rel_matrix'])
                correct_score_total += correct_score
                
            ner_loss_final_train = loss_ner_total/self.num_sample_total
            rel_loss_final_train = loss_rel_total/self.num_sample_total
            f1_ner_final_train = f1_ner_total/self.num_sample_total*self.config.batch_size
            precision_score_final_train = correct_score_total / len(self.train_dataset)
            print("train ner loss: {0}, rel loss: {1}, f1 score: {2}, precission score: {3}".format(ner_loss_final_train, rel_loss_final_train,
                    f1_ner_final_train, precision_score_final_train))
            # pbar.set_description('TRAIN LOSS: {}'.format(loss_total/self.num_sample_total))
            
            # neptune 记录代码
            # neptune.log_metric("train ner loss", loss_ner_total/self.num_sample_total)
            # neptune.log_metric("train ner f1 score", f1_ner_total/self.num_sample_total*self.config.batch_size)
            # neptune.log_metric("train rel precission score", correct_score_total / len(self.train_dataset))

            # 实验效果记录模块 tensorboard 记录代码
            writer.add_scalar('Loss/train_ner_loss', ner_loss_final_train, epoch)
            writer.add_scalar('Loss/train_rel_loss', rel_loss_final_train, epoch)
            writer.add_scalar('Accuracy/train_ner_f1', f1_ner_final_train, epoch)
            writer.add_scalar('Accuracy/train_rel_ps', precision_score_final_train, epoch)
            if (epoch+1) % 1 == 0:
                self.predict_sample()
            if (epoch+1) % 1 == 0:
                ner_loss_final_eval, rel_loss_final_eval, f1_ner_final_eval, precision_score_final_eval = self.evaluate()
                # tensorboard 记录代码
                writer.add_scalar('Loss/eval_ner_loss', ner_loss_final_eval, epoch)
                writer.add_scalar('Loss/eval_rel_loss', rel_loss_final_eval, epoch)
                writer.add_scalar('Accuracy/eval_ner_f1', f1_ner_final_eval, epoch)
                writer.add_scalar('Accuracy/eval_rel_ps', precision_score_final_eval, epoch)
            
            # 模型保存模块
            if epoch > 16 and f1_ner_final_train > f1_ner_total_best:
                f1_ner_total_best = f1_ner_final_train
                torch.save({
                    'epoch': epoch+1, 'state_dict': model.state_dict(), 'f1_best': f1_ner_total,
                    'optimizer': self.optimizer.state_dict(),
                },
                self.config.model_best_save_path + str(epoch) + 'm-' + 'p' + str("%.2f"%(correct_score_total / len(self.train_dataset))) +
                'f'+str("%.2f"%(f1_ner_total/self.num_sample_total*self.config.batch_size)) + 'n'+str("%.2f"%(loss_ner_total/self.num_sample_total)) +
                'r'+str("%.2f"%(loss_rel_total/self.num_sample_total)) + '.pth'
                )
                
    def train_batch(self, data_item):
        self.optimizer.zero_grad()
        loss_ner, loss_rel, pred_ner, pred_rel = self.model(data_item)
        pred_token_type = self.restore_ner(pred_ner, data_item['mask_tokens'])
        f1_ner = f1_score(data_item['token_type_origin'], pred_token_type)
        loss = (loss_ner + loss_rel)
        # loss_ner.backward(retain_graph=True)
        # loss_rel.backward()
        loss.backward()  # retain_graph=True
        self.optimizer.step()
        
        return loss_ner, loss_rel, pred_ner, pred_rel, f1_ner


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
    print(len(train_loader),len(dev_loader), len(test_loader))
    model = JointModel(config, embedding_pre)
    # train_loader, dev_loader, test_loader = data_processor.get_train_dev_data('../data/train_data_small.json')
    trainer = Trainer(model, config, train_loader, dev_loader, test_loader, data_processor.token2id)
    trainer.train()

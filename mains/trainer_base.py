# -*- coding: utf-8 -*-

"""
Base trainer class with shared methods extracted from trainer.py and trainer_std.py.
"""

import torch
import math
import random
from tqdm import tqdm
from seqeval.metrics import f1_score
from utils.config import USE_CUDA
from utils.common import compute_relation_accuracy


class BaseTrainer:
    def __init__(self,
                 model,
                 config,
                 train_dataset=None,
                 dev_dataset=None,
                 test_dataset=None,
                 token2id=None
                 ):
        self.model = model
        self.train_dataset = train_dataset
        self.dev_dataset = dev_dataset
        self.test_dataset = test_dataset
        self.config = config
        self.token2id = token2id

        # 初始优化器
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        # 学习率调控
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, factor=0.5,
                                                                    patience=8, min_lr=1e-5, verbose=True)
        if USE_CUDA:
            self.model = self.model.cuda()

        self.get_id2rel()

    def get_id2rel(self):
        self.id2rel = {}
        for i, rel in enumerate(self.config.relations):
            self.id2rel[i] = rel
        self.id2token_type = {}
        for i, token_type in enumerate(self.config.token_types):
            self.id2token_type[i] = token_type

    def print_model(self):
        print("Total")
        self.get_parameters_number()

    def get_parameters_number(self):
        total_num = sum(p.numel() for p in self.model.parameters())
        trainable_num = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print("Total number of parameters is {0}M, Trainable number is {1}M".format(total_num / 1e6, trainable_num / 1e6))

    def restore_ner(self, pred_ner, mask_tokens):
        """将预测的结果还原成命名实体识别的结果"""
        pred_token_type = []
        for i in range(len(pred_ner)):
            list_tmp = []
            for j in range(len(pred_ner[i])):
                if mask_tokens[i, j] == 0:
                    break
                list_tmp.append(self.id2token_type[pred_ner[i][j]])
            pred_token_type.append(list_tmp)
        return pred_token_type

    def convert2StandardOutput(self, data_item, loc, token_pred, pred_rel_list, include_types=False):
        """
        根据文本，命名实体识别结果和关系抽取结果，得到最终的关系三元组
        """
        subject_all, object_all, rel_all = [], [], []
        subject_type_all, object_type_all = [], []
        text = [c for c in data_item['text'][loc]]
        for item in pred_rel_list:
            subject, object, rel = [], [], []
            s_start, o_start = item[0], item[1]
            if s_start == o_start:  # 防止自己和自己构成关系
                continue
            if s_start >= len(text) or o_start >= len(text) or token_pred[s_start][0] != 'B' or token_pred[o_start][0] != 'B':
                continue
            if include_types:
                subject_type_all.append(token_pred[s_start][2:])
                object_type_all.append(token_pred[o_start][2:])
            subject.append(text[s_start])
            object.append(text[o_start])
            s_start += 1
            o_start += 1
            while s_start < len(text) and (token_pred[s_start][0] == 'I'):
                subject.append(text[s_start])
                s_start += 1
            while o_start < len(text) and (token_pred[o_start][0] == 'I'):
                object.append(text[o_start])
                o_start += 1
            subject = ''.join(subject)
            object = ''.join(object)
            is_repeated = False
            if rel_all is not None:
                for i in range(len(rel_all)):
                    if subject == subject_all[i] and object == object_all[i] and item[2] == rel_all[i]:
                        is_repeated = True
                        break
            if not is_repeated:
                subject_all.append(subject)
                object_all.append(object)
                rel_all.append(item[2])
        rel_triple = [[] for _ in range(len(rel_all))]
        for i in range(len(rel_all)):
            if include_types:
                rel_triple[i] = [object_all[i], subject_all[i], rel_all[i], object_type_all[i], subject_type_all[i]]
            else:
                rel_triple[i] = [object_all[i], subject_all[i], rel_all[i]]
        return rel_triple

    def predict(self):
        """
        predict接收的只有一个批次，用于实际部署时候的预测。
        """
        print('STARTING TESTING...')
        self.model.train(False)
        pbar = tqdm(enumerate(self.test_dataset), total=len(self.test_dataset))
        for i, data_item in pbar:
            pred_ner, pred_rel = self.model(data_item, is_test=True)
        pred_rel_list = [[] for _ in range(self.config.batch_size)]
        loc = pred_rel.nonzero()  # 得到关系矩阵中1的位置
        for item in loc:
            item = item.cpu().numpy()
            if math.fabs(item[3]) < 0.1:  # 排除空关系
                continue
            pred_rel_list[item[0]].append([item[1], item[2], self.id2rel[item[3]]])
        texts = [text for text in data_item['text']]
        token_pred = self.restore_ner(pred_ner, data_item['mask_tokens'])
        self.model.train(True)
        rel_triple_list = []
        for i in range(self.config.batch_size):
            rel_triple = self.convert2StandardOutput(data_item, i, token_pred[i], pred_rel_list[i])
            rel_triple_list.append(rel_triple)
        return texts, token_pred, rel_triple_list

    def predict_sample(self):
        """
        predict_sample接受的是predict.json的所有样本，
        然后从中随机选择一个样本进行输出，用于训练的时候查看模型效果。
        """
        print('STARTING TESTING...')
        self.model.train(False)
        pbar = tqdm(enumerate(self.test_dataset), total=len(self.test_dataset))
        data_item0 = None
        for i, data_item in pbar:
            pred_ner, pred_rel = self.model(data_item, is_test=True)
            if random.random() > 0.7:
                data_item0 = data_item
                pred_ner0, pred_rel0 = pred_ner, pred_rel

        if data_item0 is None:
            data_item0 = data_item
            pred_ner0, pred_rel0 = pred_ner, pred_rel
        x = random.randint(0, self.config.batch_size - 1)
        pred_ner, pred_rel = pred_ner0[x], pred_rel0[x]
        pred_rel_list = []
        length = len([c for c in data_item0['text'][x]])

        loc = pred_rel.nonzero()
        for item in loc:
            item = item.cpu().numpy()
            if math.fabs(item[2]) < 0.1:
                continue
            if item[0] >= length or item[1] >= length:  # 预测不能超过句子长度
                continue
            pred_rel_list.append([item[0], item[1], self.id2rel[item[2]]])
        token_pred = []
        cnt = 0
        for i in pred_ner:
            if cnt >= length:
                break
            token_pred.append(self.id2token_type[i])
            cnt += 1
        print("token_pred: {}".format(token_pred))
        print(data_item0['text'][x])
        print("pred_rel_list: {}".format(pred_rel_list))
        self.model.train(True)
        rel_triple = self.convert2StandardOutput(data_item0, x, token_pred, pred_rel_list)
        print("提取得到的关系三元组:\n {}".format(rel_triple))

    def evaluate(self):
        print('STARTING EVALUATION...')
        self.model.train(False)
        pbar_dev = tqdm(enumerate(self.dev_dataset), total=len(self.dev_dataset))

        loss_ner_total, loss_rel_total, f1_ner_total, correct_score_total = 0, 0, 0, 0
        samle_num = len(self.dev_dataset) * self.config.batch_size
        for i, data_item in pbar_dev:
            loss_ner, loss_rel, pred_ner, pred_rel = self.model(data_item, is_eval=True)
            pred_token_type = self.restore_ner(pred_ner, data_item['mask_tokens'])
            f1_ner = f1_score(data_item['token_type_origin'], pred_token_type)
            f1_ner_total += f1_ner
            loss_ner_total += float(loss_ner)  # 使用float类型转换去掉梯度，可以节省几百兆的显存
            loss_rel_total += float(loss_rel)

            correct_score = compute_relation_accuracy(pred_rel, data_item['pred_rel_matrix'])
            correct_score_total += correct_score

        ner_loss_final_eval = loss_ner_total / samle_num
        rel_loss_final_eval = loss_rel_total / samle_num
        f1_ner_final_eval = f1_ner_total / len(self.dev_dataset)
        precision_score_final_eval = correct_score_total / len(self.dev_dataset)
        print("eval ner loss: {0}, rel loss: {1}, f1 score: {2}, precission score: {3}".format(
            ner_loss_final_eval, rel_loss_final_eval, f1_ner_final_eval, precision_score_final_eval))
        self.model.train(True)

        return ner_loss_final_eval, rel_loss_final_eval, f1_ner_final_eval, precision_score_final_eval

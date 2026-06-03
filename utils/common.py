# -*- coding: utf-8 -*-

"""
Shared utility functions extracted from duplicated code across
modules/joint_model.py, modules/joint_model_adv.py,
mains/trainer.py, and mains/trainer_std.py.
"""

import torch
import torch.nn.functional as F
import numpy as np
import codecs
from utils.config import USE_CUDA


def setup_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_embedding_pre(vec_path='../data/vec.txt'):
    """Load pretrained word embeddings from file."""
    word2id = {}
    with codecs.open(vec_path, 'r', encoding='utf-8') as f:
        cnt = 0
        for line in f.readlines():
            word2id[line.split()[0]] = cnt
            cnt += 1

    word2vec = {}
    with codecs.open(vec_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            word2vec[line.split()[0]] = list(map(eval, line.split()[1:]))
        unkown_pre = []
        unkown_pre.extend([1] * 100)
    embedding_pre = []
    embedding_pre.append(unkown_pre)
    for word in word2id:
        if word in word2vec:
            embedding_pre.append(word2vec[word])
        else:
            embedding_pre.append(unkown_pre)
    embedding_pre = np.array(embedding_pre)
    return embedding_pre


def masked_bce_loss(mask, selection_logits, selection_gold, weights_rel, pos_weights_rel, num_relations):
    """Compute masked binary cross-entropy loss for relation extraction."""
    selection_mask = (mask.unsqueeze(2) *
                      mask.unsqueeze(1)).unsqueeze(3).expand(-1, -1, -1, num_relations)
    gold_predicate_matrix_one_hot = F.one_hot(selection_gold, num_relations)
    selection_loss = F.binary_cross_entropy_with_logits(selection_logits,
                                                        gold_predicate_matrix_one_hot.float(),
                                                        weight=weights_rel,
                                                        pos_weight=pos_weights_rel,
                                                        reduction='none')
    selection_loss = selection_loss.masked_select(selection_mask).sum()
    selection_loss /= mask.sum()
    return selection_loss


def create_relation_weights(num_relations, weight_val, first_val, use_cuda=USE_CUDA):
    """Create relation weight tensor with specified value and first-element override."""
    if use_cuda:
        weights = (torch.ones(num_relations) * weight_val).cuda()
    else:
        weights = torch.ones(num_relations) * weight_val
    weights[0] = first_val
    return weights


def compute_relation_accuracy(pred_rel, gold_rel_matrix):
    """Compute relation prediction accuracy from prediction and gold tensors."""
    pred_rel_max = -torch.argmax(pred_rel, dim=-1)
    one = torch.ones_like(pred_rel_max)
    pred_rel_max = torch.where(pred_rel_max > -0.5, one, pred_rel_max)
    pred_rel_max = -pred_rel_max
    correct = torch.eq(pred_rel_max, gold_rel_matrix.data).cpu().sum().numpy()
    num_non_zero = gold_rel_matrix.nonzero().size(0)
    correct_score = correct / num_non_zero
    return correct_score

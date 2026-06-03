import pytest
import sys
import os
import torch
from unittest.mock import patch, MagicMock
from utils.config import Config


def _make_config():
    config = Config()
    config.encode_name = 'gru'
    config.use_attention = False
    config.use_jieba = False
    config.use_adv = False
    config.use_dropout = False
    config.batch_size = 2
    return config


def _make_trainer():
    """Create a Trainer with minimal setup (no data loading).

    Patches ReduceLROnPlateau to avoid 'verbose' kwarg error on newer torch.
    """
    config = _make_config()

    from modules.joint_model import JointModel
    model = JointModel(config)

    import mains.trainer
    from mains.trainer import Trainer

    # The Trainer.__init__ calls ReduceLROnPlateau with verbose=True which is
    # removed in newer PyTorch. Patch the scheduler creation.
    original_init = Trainer.__init__

    def patched_init(self, model, config, **kwargs):
        self.model = model
        self.config = config
        self.train_dataset = kwargs.get('train_dataset')
        self.dev_dataset = kwargs.get('dev_dataset')
        self.test_dataset = kwargs.get('test_dataset')
        self.token2id = kwargs.get('token2id')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, factor=0.5, patience=8, min_lr=1e-5
        )
        self.get_id2rel()

    with patch.object(Trainer, '__init__', patched_init):
        trainer = Trainer(model, config)
    return trainer, config


class TestTrainerGetId2Rel:
    def test_id2rel_mapping(self):
        trainer, config = _make_trainer()
        assert trainer.id2rel[0] == "N"
        for i, rel in enumerate(config.relations):
            assert trainer.id2rel[i] == rel

    def test_id2token_type_mapping(self):
        trainer, config = _make_trainer()
        for i, tt in enumerate(config.token_types):
            assert trainer.id2token_type[i] == tt


class TestTrainerRestoreNer:
    def test_restore_ner_basic(self):
        trainer, config = _make_trainer()
        pred_ner = [
            [0, 1, config.num_token_type - 1],
            [2, 3, config.num_token_type - 1],
        ]
        mask_tokens = torch.tensor([
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ], dtype=torch.float)

        result = trainer.restore_ner(pred_ner, mask_tokens)
        assert len(result) == 2
        assert len(result[0]) == 3
        assert len(result[1]) == 2
        assert result[0][-1] == "O"

    def test_restore_ner_empty_mask(self):
        trainer, _ = _make_trainer()
        pred_ner = [[0, 1, 2]]
        mask_tokens = torch.tensor([[0, 0, 0]], dtype=torch.float)
        result = trainer.restore_ner(pred_ner, mask_tokens)
        assert result == [[]]


class TestTrainerConvert2StandardOutput:
    def test_basic_conversion(self):
        trainer, config = _make_trainer()
        text_list = ["李彦宏百度"]
        data_item = {'text': text_list}
        token_pred = ["B-人物", "I-人物", "I-人物", "B-企业", "I-企业"]
        pred_rel_list = [[0, 3, "创始人"]]
        result = trainer.convert2StandardOutput(data_item, 0, token_pred, pred_rel_list)
        assert len(result) == 1
        triple = result[0]
        # Format: [object, subject, relation]
        assert triple[2] == "创始人"
        assert triple[0] == "百度"
        assert triple[1] == "李彦宏"

    def test_self_relation_filtered(self):
        trainer, config = _make_trainer()
        data_item = {'text': ["AB"]}
        token_pred = ["B-人物", "B-企业"]
        pred_rel_list = [[0, 0, "创始人"]]
        result = trainer.convert2StandardOutput(data_item, 0, token_pred, pred_rel_list)
        assert len(result) == 0

    def test_no_relations(self):
        trainer, config = _make_trainer()
        data_item = {'text': ["AB"]}
        token_pred = ["O", "O"]
        pred_rel_list = []
        result = trainer.convert2StandardOutput(data_item, 0, token_pred, pred_rel_list)
        assert len(result) == 0

    def test_non_b_start_filtered(self):
        """If start position doesn't begin with B-, should be filtered."""
        trainer, config = _make_trainer()
        data_item = {'text': ["ABC"]}
        token_pred = ["O", "B-人物", "O"]
        pred_rel_list = [[0, 1, "创始人"]]
        result = trainer.convert2StandardOutput(data_item, 0, token_pred, pred_rel_list)
        assert len(result) == 0

    def test_duplicate_relation_filtered(self):
        trainer, config = _make_trainer()
        data_item = {'text': ["李彦宏百度"]}
        token_pred = ["B-人物", "I-人物", "I-人物", "B-企业", "I-企业"]
        pred_rel_list = [[0, 3, "创始人"], [0, 3, "创始人"]]
        result = trainer.convert2StandardOutput(data_item, 0, token_pred, pred_rel_list)
        assert len(result) == 1


class TestTrainerGetParametersNumber:
    def test_prints_parameters(self, capsys):
        trainer, _ = _make_trainer()
        trainer.get_parameters_number()
        captured = capsys.readouterr()
        assert "Total number of parameters" in captured.out
        assert "Trainable number" in captured.out

import pytest
import sys
import torch
import copy
from unittest.mock import patch, MagicMock
from utils.config import Config


class TestModelDataPreparationLabeling:
    """Test the subject_object_labeling and helper methods of ModelDataPreparation."""

    @pytest.fixture
    def config(self):
        config = Config()
        config.encode_name = 'gru'
        return config

    @pytest.fixture
    def processor(self, config):
        """Create a ModelDataPreparation with a mock token2id."""
        from data_loader.data_process import ModelDataPreparation

        with patch("builtins.open", MagicMock()):
            proc = ModelDataPreparation.__new__(ModelDataPreparation)
            proc.config = config
            # Build type/rel mappings manually
            proc.token_type2id = {}
            for i, tt in enumerate(config.token_types):
                proc.token_type2id[tt] = i
            proc.rel2id = {}
            for i, rel in enumerate(config.relations):
                proc.rel2id[rel] = i
            # Minimal token2id with common Chinese characters
            vocab = list("李彦宏百度创始人董事长汉族山西阳泉1968年11月abc")
            proc.token2id = {c: idx for idx, c in enumerate(vocab)}
        return proc

    def test_subject_object_labeling_basic(self, processor):
        spo_list = [
            {
                "subject": "李彦宏",
                "subject_type": "人物",
                "object": "百度",
                "object_type": "企业",
                "predicate": "创始人",
            }
        ]
        text_tokened = list("李彦宏创建了百度公司")
        # Only keep tokens in token2id
        text_tokened_clean = [c for c in text_tokened if c in processor.token2id]

        labeling, pred_val, pred_loc, error = processor.subject_object_labeling(
            spo_list, text_tokened_clean
        )
        assert not error
        assert len(labeling) == len(text_tokened_clean)

    def test_subject_object_labeling_empty_spo(self, processor):
        text_tokened = list("百度")
        labeling, pred_val, pred_loc, error = processor.subject_object_labeling(
            [], text_tokened
        )
        assert not error
        assert labeling == ["O", "O"]
        # All positions should have "N" predicate
        for pv in pred_val:
            assert pv == ["N"]

    def test_subject_object_labeling_missing_entity_returns_error(self, processor):
        """If entity can't be found in text, should return error."""
        # Use characters that ARE in token2id but don't appear in text_tokened
        spo_list = [
            {
                "subject": "山西",
                "subject_type": "人物",
                "object": "阳泉",
                "object_type": "企业",
                "predicate": "创始人",
            }
        ]
        # text_tokened does not contain "山西" or "阳泉"
        text_tokened = list("李彦宏百度")
        labeling, pred_val, pred_loc, error = processor.subject_object_labeling(
            spo_list, text_tokened
        )
        assert error

    def test_get_rid_unknown_word(self, processor):
        text = list("李彦宏xyz百度")
        result = processor.get_rid_unkonwn_word(text)
        # 'x', 'y', 'z' not in token2id, should be removed
        for c in result:
            assert c in processor.token2id

    def test_get_type_rel2id(self, processor):
        assert len(processor.token_type2id) == len(processor.config.token_types)
        assert len(processor.rel2id) == len(processor.config.relations)
        assert processor.rel2id["N"] == 0

    def test_labeling_bio_format(self, processor):
        """Entities longer than 1 char should get B-type + I-type labels."""
        spo_list = [
            {
                "subject": "李彦宏",
                "subject_type": "人物",
                "object": "百度",
                "object_type": "企业",
                "predicate": "创始人",
            }
        ]
        text_tokened = list("李彦宏百度")
        labeling, _, _, error = processor.subject_object_labeling(
            spo_list, text_tokened
        )
        assert not error
        # "李彦宏" -> B-人物, I-人物, I-人物
        assert labeling[0] == "B-人物"
        assert labeling[1] == "I-人物"
        assert labeling[2] == "I-人物"
        # "百度" -> B-企业, I-企业
        assert labeling[3] == "B-企业"
        assert labeling[4] == "I-企业"


class TestDataset:
    def test_dataset_len(self):
        from data_loader.data_process import Dataset

        data = [
            {
                "text_tokened": [1, 2, 3],
                "token_type_list": [0, 0, 0],
                "predict_rel_list": [[0], [0], [0]],
                "predict_location_list": [[0], [1], [2]],
                "text": "abc",
                "spo_list": [],
                "token_type_origin": ["O", "O", "O"],
            }
        ]
        ds = Dataset(data)
        assert len(ds) == 1

    def test_dataset_getitem(self):
        from data_loader.data_process import Dataset

        data = [
            {
                "text_tokened": [1, 2, 3],
                "token_type_list": [0, 0, 0],
                "predict_rel_list": [[0], [0], [0]],
                "predict_location_list": [[0], [1], [2]],
                "text": "abc",
                "spo_list": [],
                "token_type_origin": ["O", "O", "O"],
            }
        ]
        ds = Dataset(data)
        item = ds[0]
        assert item["text"] == "abc"
        assert "text_tokened" in item

    def test_get_multiple_predicate_matrix(self):
        from data_loader.data_process import Dataset

        data = [
            {
                "text_tokened": [1, 2],
                "token_type_list": [0, 0],
                "predict_rel_list": [[0], [0]],
                "predict_location_list": [[0], [1]],
                "text": "ab",
                "spo_list": [],
                "token_type_origin": ["O", "O"],
            }
        ]
        ds = Dataset(data)
        # predict_rel_list_batch with a relation at position (0,0) -> (0,1)
        pred_rel_batch = [[[1], [0]]]  # batch=1, seq_len=2
        pred_loc_batch = [[[1], [1]]]
        matrix = ds._get_multiple_predicate_matrix(pred_rel_batch, pred_loc_batch, 2)
        assert matrix.shape == (1, 2, 2)
        assert matrix[0, 0, 1].item() == 1  # relation 1 from pos 0 to pos 1

    def test_collate_fn_batch(self):
        from data_loader.data_process import Dataset

        data = [
            {
                "text_tokened": [1, 2, 3],
                "token_type_list": [0, 0, 0],
                "predict_rel_list": [[0], [0], [0]],
                "predict_location_list": [[0], [1], [2]],
                "text": "abc",
                "spo_list": [],
                "token_type_origin": ["O", "O", "O"],
            },
            {
                "text_tokened": [4, 5],
                "token_type_list": [1, 1],
                "predict_rel_list": [[0], [0]],
                "predict_location_list": [[0], [1]],
                "text": "de",
                "spo_list": [],
                "token_type_origin": ["O", "O"],
            },
        ]
        ds = Dataset(data)
        batch = ds.collate_fn([ds[0], ds[1]])
        assert "text_tokened" in batch
        assert "mask_tokens" in batch
        # text_tokened should be padded to same length
        assert batch["text_tokened"].shape[0] == 2
        assert batch["text_tokened"].shape[1] == 3  # max seq len
        # mask_tokens: first sample all 1s, second sample [1,1,0]
        assert batch["mask_tokens"][0].sum().item() == 3
        assert batch["mask_tokens"][1].sum().item() == 2

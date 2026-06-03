import pytest
import torch
from utils.config import Config


def _make_config():
    config = Config()
    config.encode_name = 'gru'
    config.use_attention = False
    config.use_jieba = False
    config.use_adv = False
    config.use_dropout = False
    config.batch_size = 2
    config.max_seq_length = 10
    return config


def _make_data_item(config, seq_len=10):
    """Create a minimal data_item dict for forward pass."""
    B = config.batch_size
    text_tokened = torch.randint(0, config.vocab_size, (B, seq_len))
    mask_tokens = torch.ones(B, seq_len, dtype=torch.bool)
    token_type_list = torch.zeros(B, seq_len, dtype=torch.int64)
    pred_rel_matrix = torch.zeros(B, seq_len, seq_len, dtype=torch.int64)
    return {
        'text_tokened': text_tokened,
        'mask_tokens': mask_tokens,
        'token_type_list': token_type_list,
        'pred_rel_matrix': pred_rel_matrix,
    }


class TestJointModel:
    def test_init(self):
        config = _make_config()
        from modules.joint_model import JointModel
        model = JointModel(config)
        assert model.vocab_size == config.vocab_size
        assert model.hidden_dim == config.hidden_dim_lstm
        assert model.num_layers == config.num_layers
        assert model.num_token_type == config.num_token_type

    def test_forward_train(self):
        config = _make_config()
        from modules.joint_model import JointModel
        model = JointModel(config)
        model.train()
        data_item = _make_data_item(config)
        loss_ner, loss_rel, pred_ner, pred_rel = model(data_item, is_test=False)
        assert isinstance(loss_ner, torch.Tensor)
        assert isinstance(loss_rel, torch.Tensor)
        assert len(pred_ner) == config.batch_size
        assert pred_rel.shape[0] == config.batch_size

    def test_forward_test_mode(self):
        config = _make_config()
        from modules.joint_model import JointModel
        model = JointModel(config)
        model.eval()
        data_item = _make_data_item(config)
        result = model(data_item, is_test=True)
        pred_ner, pred_rel = result
        assert len(pred_ner) == config.batch_size
        assert pred_rel.shape[0] == config.batch_size

    def test_masked_bceloss(self):
        config = _make_config()
        from modules.joint_model import JointModel
        model = JointModel(config)
        seq_len = 10
        B = config.batch_size
        mask = torch.ones(B, seq_len, dtype=torch.bool)
        selection_logits = torch.randn(B, seq_len, seq_len, config.num_relations)
        selection_gold = torch.zeros(B, seq_len, seq_len, dtype=torch.int64)
        weights_rel = model.weights_rel
        loss = model.masked_BCEloss(mask, selection_logits, selection_gold, weights_rel)
        assert loss.dim() == 0
        assert loss.item() >= 0

    def test_forward_with_pretrained_embeddings(self):
        config = _make_config()
        from modules.joint_model import JointModel
        embedding_pre = torch.randn(config.vocab_size, config.embedding_dim).numpy()
        model = JointModel(config, embedding_pre=embedding_pre)
        data_item = _make_data_item(config)
        loss_ner, loss_rel, pred_ner, pred_rel = model(data_item, is_test=False)
        assert isinstance(loss_ner, torch.Tensor)

    def test_output_shapes(self):
        config = _make_config()
        seq_len = 8
        config.batch_size = 4
        from modules.joint_model import JointModel
        model = JointModel(config)
        data_item = _make_data_item(config, seq_len=seq_len)
        loss_ner, loss_rel, pred_ner, pred_rel = model(data_item)
        assert len(pred_ner) == 4
        for seq in pred_ner:
            assert len(seq) == seq_len
        assert pred_rel.shape == (4, seq_len, seq_len, config.num_relations)


class TestJointModelAdv:
    def test_init(self):
        config = _make_config()
        config.use_adv = True
        from modules.joint_model_adv import JointModel as JointModelAdv
        model = JointModelAdv(config)
        assert model.vocab_size == config.vocab_size

    def test_forward_train_no_adv(self):
        config = _make_config()
        config.use_adv = False
        from modules.joint_model_adv import JointModel as JointModelAdv
        model = JointModelAdv(config)
        model.train()
        data_item = _make_data_item(config)
        loss_ner, loss_rel, pred_ner, pred_rel = model(data_item, is_test=False)
        assert isinstance(loss_ner, torch.Tensor)
        assert isinstance(loss_rel, torch.Tensor)

    def test_forward_train_with_adv(self):
        config = _make_config()
        config.use_adv = True
        config.use_dropout = True
        from modules.joint_model_adv import JointModel as JointModelAdv
        model = JointModelAdv(config)
        model.train()
        data_item = _make_data_item(config)
        loss_ner, loss_rel, pred_ner, pred_rel = model(data_item, is_test=False)
        assert isinstance(loss_ner, torch.Tensor)

    def test_forward_test_mode(self):
        config = _make_config()
        from modules.joint_model_adv import JointModel as JointModelAdv
        model = JointModelAdv(config)
        model.eval()
        data_item = _make_data_item(config)
        pred_ner, pred_rel = model(data_item, is_test=True)
        assert len(pred_ner) == config.batch_size

    def test_forward_eval_mode(self):
        config = _make_config()
        config.use_adv = True
        from modules.joint_model_adv import JointModel as JointModelAdv
        model = JointModelAdv(config)
        data_item = _make_data_item(config)
        loss_ner, loss_rel, pred_ner, pred_rel = model(data_item, is_test=False, is_eval=True)
        assert isinstance(loss_ner, torch.Tensor)

    def test_masked_bceloss(self):
        config = _make_config()
        from modules.joint_model_adv import JointModel as JointModelAdv
        model = JointModelAdv(config)
        seq_len = 10
        B = config.batch_size
        mask = torch.ones(B, seq_len, dtype=torch.bool)
        logits = torch.randn(B, seq_len, seq_len, config.num_relations)
        gold = torch.zeros(B, seq_len, seq_len, dtype=torch.int64)
        loss = model.masked_BCEloss(mask, logits, gold, model.weights_rel)
        assert loss.dim() == 0
        assert loss.item() >= 0

import pytest
from utils.config import Config


class TestConfig:
    def test_default_init(self):
        config = Config()
        assert config.lr == 1e-3
        assert config.epochs == 100
        assert config.embedding_dim == 100
        assert config.num_layers == 3
        assert config.batch_size == 8
        assert config.layer_size == 64
        assert config.token_type_dim == 12

    def test_custom_init(self):
        config = Config(lr=5e-4, epochs=50, batch_size=16)
        assert config.lr == 5e-4
        assert config.epochs == 50
        assert config.batch_size == 16

    def test_relations(self):
        config = Config()
        assert "N" in config.relations
        assert config.relations[0] == "N"
        assert config.num_relations == len(config.relations)
        assert config.num_relations == 50

    def test_token_types_origin(self):
        config = Config()
        assert len(config.token_types_origin) == 28
        assert "人物" in config.token_types_origin
        assert "企业" in config.token_types_origin

    def test_get_token_types(self):
        config = Config()
        token_types = config.token_types
        # Each origin type produces B- and I- prefixed versions, plus one "O"
        assert len(token_types) == 2 * len(config.token_types_origin) + 1
        assert "O" in token_types
        assert "B-人物" in token_types
        assert "I-人物" in token_types
        assert token_types[-1] == "O"

    def test_num_token_type(self):
        config = Config()
        assert config.num_token_type == len(config.token_types)

    def test_dropout_defaults(self):
        config = Config()
        assert config.dropout_embedding == 0.1
        assert config.dropout_lstm == 0.1
        assert config.dropout_lstm_output == 0.1
        assert config.dropout_head == 0.1
        assert config.dropout_ner == 0.1

    def test_gru_encode_settings(self):
        """When encode_name is gru, vocab_size and hidden_dim should be set accordingly."""
        import sys
        sys.argv = [sys.argv[0], '-encode', 'gru']
        # Need to reimport to pick up the new args
        import importlib
        import utils.arg_config
        importlib.reload(utils.arg_config)
        import utils.config
        importlib.reload(utils.config)
        from utils.config import Config as ConfigReloaded
        config = ConfigReloaded()
        assert config.vocab_size == 16116
        assert config.hidden_dim_lstm == 64
        assert config.encode_name == 'gru'
        # Reset
        sys.argv = [sys.argv[0]]
        importlib.reload(utils.arg_config)
        importlib.reload(utils.config)

    def test_threshold_and_teach_rate(self):
        config = Config()
        assert config.threshold_rel == 0.9
        assert config.teach_rate == 0.9

    def test_rel_emb_size(self):
        config = Config()
        assert config.rel_emb_size == 64
        assert config.pad_token_id == 0

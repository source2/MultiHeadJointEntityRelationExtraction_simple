import pytest
import sys
import importlib


class TestArgConfig:
    def test_default_args(self):
        sys.argv = [sys.argv[0]]
        import utils.arg_config
        importlib.reload(utils.arg_config)
        args = utils.arg_config.args
        assert args['encode_name'] == 'gru'
        assert args['use_pred_embedding'] == 0
        assert args['use_adv'] == 0

    def test_custom_encode_name(self):
        sys.argv = [sys.argv[0], '-encode', 'albert']
        import utils.arg_config
        importlib.reload(utils.arg_config)
        args = utils.arg_config.args
        assert args['encode_name'] == 'albert'
        # Reset
        sys.argv = [sys.argv[0]]
        importlib.reload(utils.arg_config)

    def test_custom_adv_flag(self):
        sys.argv = [sys.argv[0], '-adv', '1']
        import utils.arg_config
        importlib.reload(utils.arg_config)
        args = utils.arg_config.args
        assert args['use_adv'] == 1
        # Reset
        sys.argv = [sys.argv[0]]
        importlib.reload(utils.arg_config)

    def test_custom_pre_flag(self):
        sys.argv = [sys.argv[0], '-pre', '1']
        import utils.arg_config
        importlib.reload(utils.arg_config)
        args = utils.arg_config.args
        assert args['use_pred_embedding'] == 1
        # Reset
        sys.argv = [sys.argv[0]]
        importlib.reload(utils.arg_config)

    def test_parse_args_returns_dict(self):
        sys.argv = [sys.argv[0]]
        import utils.arg_config
        importlib.reload(utils.arg_config)
        from utils.arg_config import parse_args
        result = parse_args()
        assert isinstance(result, dict)
        assert 'encode_name' in result
        assert 'use_pred_embedding' in result
        assert 'use_adv' in result

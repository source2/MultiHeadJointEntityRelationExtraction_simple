import pytest
import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def _get_change_list2json():
    """Import change_list2json while mocking heavy deps of manage.py."""
    # manage.py imports deploy.demo and utils.neo4j_util which pull in
    # heavy dependencies. Mock them at the module level.
    with patch.dict('sys.modules', {
        'py2neo': MagicMock(),
        'utils.neo4j_util': MagicMock(),
        'deploy.demo': MagicMock(),
    }):
        from deploy_flask.manage import change_list2json
    return change_list2json


def _get_sent_split():
    with patch.dict('sys.modules', {
        'py2neo': MagicMock(),
        'utils.neo4j_util': MagicMock(),
        'deploy.demo': MagicMock(),
    }):
        from deploy_flask.manage import sent_split
    return sent_split


class TestChangeList2Json:
    def test_empty_input(self):
        fn = _get_change_list2json()
        result = fn([])
        assert result == {"nodes": [], "edges": []}

    def test_single_triple(self):
        fn = _get_change_list2json()
        rel_triple_list = [
            [["李彦宏", "百度", "创始人"]]
        ]
        result = fn(rel_triple_list)
        assert len(result["nodes"]) == 2
        assert len(result["edges"]) == 1
        assert result["nodes"][0] == {"data": {"id": "李彦宏"}}
        assert result["nodes"][1] == {"data": {"id": "百度"}}
        assert result["edges"][0]["data"]["source"] == "李彦宏"
        assert result["edges"][0]["data"]["target"] == "百度"
        assert result["edges"][0]["data"]["relationship"] == "创始人"

    def test_multiple_triples(self):
        fn = _get_change_list2json()
        rel_triple_list = [
            [["A", "B", "rel1"], ["C", "D", "rel2"]],
            [["E", "F", "rel3"]],
        ]
        result = fn(rel_triple_list)
        assert len(result["nodes"]) == 6
        assert len(result["edges"]) == 3

    def test_none_in_list(self):
        fn = _get_change_list2json()
        rel_triple_list = [None, [["A", "B", "rel1"]]]
        result = fn(rel_triple_list)
        assert len(result["nodes"]) == 2
        assert len(result["edges"]) == 1

    def test_empty_inner_list(self):
        fn = _get_change_list2json()
        rel_triple_list = [[], [["A", "B", "rel1"]]]
        result = fn(rel_triple_list)
        assert len(result["nodes"]) == 2
        assert len(result["edges"]) == 1


class TestSentSplit:
    def test_basic_split(self):
        fn = _get_sent_split()
        result = fn("hello\nworld")
        assert result == ["hello", "world"]

    def test_empty_lines_removed(self):
        fn = _get_sent_split()
        result = fn("hello\n\n\nworld\n")
        assert result == ["hello", "world"]

    def test_whitespace_lines_removed(self):
        fn = _get_sent_split()
        result = fn("hello\n   \nworld")
        assert result == ["hello", "world"]

    def test_single_sentence(self):
        fn = _get_sent_split()
        result = fn("hello")
        assert result == ["hello"]

    def test_empty_string(self):
        fn = _get_sent_split()
        result = fn("")
        assert result == []

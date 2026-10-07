import numpy as np
import pytest

from asa.saver import JSONSaver


class TestJSONSaver:

    def test_roundtrip_plain_dict(self, tmp_path):
        data = {'a': 1, 'b': [1, 2, 3], 'c': 'text', 'd': 2.5}
        file_path = tmp_path / 'plain.json'

        JSONSaver.dump(data, file_path)
        loaded = JSONSaver.load(file_path)

        assert loaded == data

    def test_roundtrip_numpy_types(self, tmp_path):
        data = {
            'int': np.int64(3),
            'float': np.float64(1.5),
            'array': np.array([1.0, 2.0, 3.0]),
            'array_2d': np.arange(6).reshape(2, 3),
            'bool': np.bool_(True),
        }
        file_path = tmp_path / 'numpy.json'

        JSONSaver.dump(data, file_path)
        loaded = JSONSaver.load(file_path)

        assert loaded['int'] == 3
        assert loaded['float'] == 1.5
        assert np.allclose(loaded['array'], [1.0, 2.0, 3.0])
        assert np.array(loaded['array_2d']).shape == (2, 3)
        assert loaded['bool'] is True

    def test_dump_overwrites_existing_file(self, tmp_path):
        file_path = tmp_path / 'overwrite.json'

        JSONSaver.dump({'old': 1}, file_path)
        JSONSaver.dump({'new': 2}, file_path)

        assert JSONSaver.load(file_path) == {'new': 2}

    def test_dump_indent_is_four_spaces(self, tmp_path):
        file_path = tmp_path / 'indent.json'
        JSONSaver.dump({'a': 1}, file_path)

        text = file_path.read_text(encoding='utf-8')
        assert '\n    "a": 1' in text

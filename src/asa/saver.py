"""JSON persistence helpers with numpy-safe encoding."""

import json
from typing import Any

from numpyencoder import NumpyEncoder


class JSONSaver:
    """Static dump/load helpers writing and reading JSON, encoding numpy types through numpyencoder's NumpyEncoder."""

    @staticmethod
    def dump(data: dict[Any, Any], file_path: str) -> None:
        """Write data to file_path as indented UTF-8 JSON, encoding numpy types via NumpyEncoder."""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, cls=NumpyEncoder)

    @staticmethod
    def load(file_path: str) -> Any:
        """Read and return the JSON object stored at file_path."""
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        return data

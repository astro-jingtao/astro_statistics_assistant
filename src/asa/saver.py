"""JSON persistence helpers with numpy-safe encoding."""

import json
from typing import Any

from numpyencoder import NumpyEncoder


class JSONSaver:
    """Static dump/load helpers writing and reading JSON.

    numpy types are encoded through numpyencoder's NumpyEncoder.
    """

    @staticmethod
    def dump(data: dict[Any, Any], file_path: str) -> None:
        """Write data to file_path as indented UTF-8 JSON, encoding numpy types via NumpyEncoder.

        Parameters
        ----------
        data : dict
            The JSON object to write.
        file_path : str
            The path of the file, overwritten when it exists.
        """
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, cls=NumpyEncoder)

    @staticmethod
    def load(file_path: str) -> Any:
        """Read and return the JSON object stored at file_path.

        Parameters
        ----------
        file_path : str
            The path of the JSON file to read.

        Returns
        -------
        Any
            The decoded JSON object.
        """
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        return data

"""Dataset subpackage of asa: pandas-based dataset management with astropy unit support (`Dataset`) and formatted axis labels (`Labels`).

The re-export below is on purpose: this __init__ is the public API of the package, and users import `Dataset` and `Labels` from `asa.dataset`.
"""

from asa.dataset.dataset import Dataset
from asa.dataset.labels import Labels

__all__ = ["Dataset", "Labels"]

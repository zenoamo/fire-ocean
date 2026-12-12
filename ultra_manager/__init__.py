"""In-process control plane for OKU kernel runs.

This package does not change Fire Ocean's reservoir or the frozen
evaluation. Network transport stays local unless a caller deliberately
builds something else; the default configuration refuses that.
"""

from ultra_manager.core.manager import UltraManager

__version__ = "0.2.0"
__all__ = ["UltraManager", "__version__"]

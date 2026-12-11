from abc import ABC, abstractmethod

import numpy as np

from ..core.state import ObjectState


class VMCComponent(ABC):
    """Abstract base class for all Virtual Model Control elements."""

    def __init__(self) -> None:
        self.enabled = True

    @abstractmethod
    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        """Compute force on ``source`` from ``target`` in the current frame."""
        pass

    def update(self, **parameters: object) -> None:
        for name, value in parameters.items():
            if not hasattr(self, name):
                raise AttributeError(f"{type(self).__name__} has no parameter {name!r}")
            setattr(self, name, value)
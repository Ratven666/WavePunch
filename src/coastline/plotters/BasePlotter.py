from __future__ import annotations

from abc import ABC, abstractmethod


class BasePlotter(ABC):
    
    @abstractmethod
    def plot(self, coastline, **kwargs):
        pass

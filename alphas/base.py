"""Alpha 模型基类。所有策略信号源都实现这个接口。"""
from __future__ import annotations
from abc import ABC, abstractmethod
from sop.schemas import FactorRow, AlphaSignal


class BaseAlpha(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        """给定当前因子行和历史窗口，返回信号或 None（不交易）。"""
        ...

    def __repr__(self):
        return f"{self.name}"

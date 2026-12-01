"""Training configuration and orchestration for pulmonary nodule classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pulmonary_cad.training.config import TrainingConfig, build_arg_parser

if TYPE_CHECKING:
    from pulmonary_cad.training.classifier import NoduleClassifierTrainer, main

__all__ = [
    "TrainingConfig",
    "NoduleClassifierTrainer",
    "build_arg_parser",
    "main",
]


def __getattr__(name: str) -> Any:
    if name in ("NoduleClassifierTrainer", "main"):
        from pulmonary_cad.training.classifier import NoduleClassifierTrainer, main

        globals()["NoduleClassifierTrainer"] = NoduleClassifierTrainer
        globals()["main"] = main
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

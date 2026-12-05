"""Pluggable local AI runner adapters for Roshi's Model Manager."""

from .base import LaunchSpec, RunnerAdapter
from .registry import RunnerRegistry

__all__ = ["LaunchSpec", "RunnerAdapter", "RunnerRegistry"]

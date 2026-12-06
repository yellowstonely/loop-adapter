"""Retrofit recurrent depth onto a frozen Hugging Face causal LM."""

from .adapter import LoopConfig, LoopedModel, WorkspaceEntry, LoRALinear

__all__ = ["LoopConfig", "LoopedModel", "WorkspaceEntry", "LoRALinear"]
__version__ = "0.1.0"

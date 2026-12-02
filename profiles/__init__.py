"""Runtime profile configuration and ChatOpenAI factory for MeshMind."""

from profiles.base import ProfileConfig, build_chat_model
from profiles.cloud_openrouter import (
    AVAILABLE_CLOUD_MODELS,
    build_langfuse_handler,
    get_cloud_profile,
)
from profiles.edge_local import get_edge_profile

__all__ = [
    "ProfileConfig",
    "build_chat_model",
    "AVAILABLE_CLOUD_MODELS",
    "build_langfuse_handler",
    "get_cloud_profile",
    "get_edge_profile",
]

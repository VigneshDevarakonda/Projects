"""LLM gateway: one OpenAI-compatible proxy for every model call."""

from .gateway import Gateway
from .config import GatewayConfig, default_config, load_config_file

__version__ = "0.1.0"
__all__ = ["Gateway", "GatewayConfig", "default_config", "load_config_file", "__version__"]

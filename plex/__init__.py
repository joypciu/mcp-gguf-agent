"""
Plex - Parallel Learning & Execution eXchange
=============================================
Universal LLM agent framework.
Works on any hardware: CPU-only 1B models to GPU-accelerated 70B models.
"""

__version__ = "3.1.0"
__author__ = "Plex Community"
__license__ = "MIT"

from plex.core.engine import PlexEngine
from plex.providers import create_provider, list_providers, ModelProfile
from plex.memory import PlexMemory
from plex.builder import AutonomousBuilder
from plex.agents.swarm import SwarmOrchestrator
from plex.bus import MessageBus

__all__ = [
    "PlexEngine", "create_provider", "list_providers",
    "ModelProfile", "PlexMemory", "AutonomousBuilder",
    "SwarmOrchestrator", "MessageBus",
]

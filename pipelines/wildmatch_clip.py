"""
Backward compatibility shim for WildMatchCLIP.
Core implementation has moved to pipelines.visual.
"""

from pipelines.visual import WildMatchCLIP

__all__ = ["WildMatchCLIP"]

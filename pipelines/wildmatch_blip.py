"""
Backward compatibility shim for WildMatchBLIP.
Core implementation has moved to pipelines.visual.
"""

from pipelines.visual import WildMatchBLIP

__all__ = ["WildMatchBLIP"]

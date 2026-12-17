"""Zero-upward-dependency shared kernel for Universal Agents.

Holds pure value records, repository Protocols, and dependency-free leaf
utilities shared across layers. Keep this package initializer free of eager
imports so CLI paths loading stdlib-only leaves (such as ``instance_layout``
and ``safe_open``) stay fast.
"""

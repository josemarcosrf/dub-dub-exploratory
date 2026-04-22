#!/usr/bin/env python3
"""Entry point for dubdub CLI."""

# MPS compat must run before any transformers import
import dubdub.compat  # noqa: F401

from dubdub.cli import cli

if __name__ == "__main__":
    cli()

#!/usr/bin/env python3
"""Thin entry point, so the planner can be run without installing a package."""

from layer_planner.cli import main


if __name__ == "__main__":
    raise SystemExit(main())

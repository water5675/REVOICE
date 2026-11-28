#!/usr/bin/env python3
"""Entry point launched by the REVOICE plugin:  python revoice_engine_cli.py --job <job.json>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from revoice_engine.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

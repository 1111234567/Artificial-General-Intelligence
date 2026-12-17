"""Package entrypoint for ``python -m experiments.evo``."""

from __future__ import annotations

from experiments.evo.runner import main


if __name__ == "__main__":
    raise SystemExit(main())

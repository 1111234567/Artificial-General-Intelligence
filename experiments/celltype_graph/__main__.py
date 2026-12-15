"""Package CLI entrypoint forwarding `python -m experiments.celltype_graph` to `celltype_interface.main`."""

from experiments.celltype_graph.celltype_interface import main

if __name__ == "__main__":
    raise SystemExit(main())

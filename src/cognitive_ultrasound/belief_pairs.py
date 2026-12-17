"""Read-only reduction of just the missing primary pairs."""
from pathlib import Path
import sys
from .belief_fusion import reduce


if __name__ == "__main__":
    reduce(*map(Path,sys.argv[1:]),missing=True)

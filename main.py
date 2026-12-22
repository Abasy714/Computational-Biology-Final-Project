import sys
from pathlib import Path

# lets `python main.py` work without installing the package
sys.path.insert(0, str(Path(__file__).parent / "src"))

from evosim import main

sys.exit(main())

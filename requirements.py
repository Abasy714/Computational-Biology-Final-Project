import subprocess
import sys
from pathlib import Path

# installs everything in requirements.txt with the python that runs this file
requirements = Path(__file__).parent / "requirements.txt"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(requirements)])
print("all requirements installed, now run: python main.py")

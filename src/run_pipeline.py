import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent

# Demo mode builds fake data first. Add --real to use a shop's own
# data/sales_messy.csv and data/products.csv instead.
STEPS = ["generate_data.py", "make_messy.py", "clean.py", "build_db.py"]
if "--real" in sys.argv:
    STEPS = ["clean.py", "build_db.py"]

for step in STEPS:
    print(f"\n=== {step} ===")
    result = subprocess.run([sys.executable, str(SRC / step)])
    if result.returncode != 0:
        print(f"\nStopped: {step} failed. Fix that step and run again.")
        sys.exit(1)

print("\nPipeline finished. Database is at data/shop.db")
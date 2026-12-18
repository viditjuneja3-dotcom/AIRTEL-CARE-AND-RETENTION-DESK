import sys
import subprocess
import os

result = subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "/content/tests/test_charts.py"
    ],
    capture_output=True,
    text=True
)

print(result.stdout)
print(result.stderr)
os.makedirs("outputs", exist_ok=True)

with open("outputs/pytest_charts.txt", "w") as f:
    f.write(result.stdout)
    f.write(result.stderr)

print("Test results saved!")

"""Run the full F1 analysis pipeline in order."""
import subprocess, sys

scripts = [
    "01_data_cleaning.py",
    "02_eda_dashboards.py",
    "03_predictive_analysis.py",
]

for script in scripts:
    print(f"\n{'='*60}\nRunning {script}\n{'='*60}")
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"[ERROR] {script} failed with exit code {result.returncode}")
        sys.exit(result.returncode)

print("\n[ALL DONE] Full pipeline completed successfully.")

# main.py

import subprocess
import sys

scripts = [
    "src/eda_pipeline.py",
    "src/prepare.py",
    "src/model.py",
    "src/evaluate.py",
    "src/shap_analysis.py",
    "src/scorecard.py",
    "src/lgd_pipeline.py",
    "src/lgd_model.py",
    "src/ead.py",
    "src/expected_loss.py",
    "src/montecarlo_creditrisk.py",
]

def run_script(script):
    print(f"\n===== RUNNING {script} =====\n")
    result = subprocess.run([sys.executable, script], check=True)
    return result

def main():
    for script in scripts:
        run_script(script)

    print("\nPIPELINE COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()
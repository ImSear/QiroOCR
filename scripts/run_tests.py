import json
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
env=os.environ.copy()
env.update(PYTHONPATH=str(ROOT/"src"),PYTHONUTF8="1",QT_QPA_PLATFORM="offscreen")
results=[]
for path in sorted((ROOT/"tests").glob("test_*.py")):
    if path.name=="test_gpu_validation.py": continue
    run=subprocess.run([sys.executable,str(path)],cwd=ROOT,env=env,capture_output=True,timeout=120)
    (ROOT/"reports"/(path.stem+".txt")).write_bytes(run.stdout+run.stderr)
    results.append({"test":path.name,"exit":run.returncode})
    print(path.name,run.returncode,flush=True)
run=subprocess.run([sys.executable,"-m","pytest","tests/test_gpu_validation.py","-q"],cwd=ROOT,env=env,capture_output=True,timeout=120)
(ROOT/"reports/tests-new.txt").write_bytes(run.stdout+run.stderr)
results.append({"test":"test_gpu_validation.py","exit":run.returncode})
(ROOT/"reports/tests.json").write_text(json.dumps(results,indent=2))
sys.exit(1 if any(r["exit"] for r in results) else 0)

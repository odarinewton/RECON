"""Rerun a recorded experiment from its own settings and diff it against the committed record."""

import json
import subprocess
import sys
from pathlib import Path


def differences(old, new, path=""):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            yield from differences(old.get(key), new.get(key), f"{path}.{key}")
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for index, (a, b) in enumerate(zip(old, new)):
            yield from differences(a, b, f"{path}[{index}]")
    elif old != new:
        yield path, old, new


record_path = Path(sys.argv[1])
record = json.loads(record_path.read_text())
trials = record["trials"]
seeds = [str(s) for s in sorted({t["seed"] for t in trials})]
kind = record_path.parent.name
command = ["recon", "experiment"]
if kind.startswith("deep-extraction"):
    command += ["deep-extraction", "--sizes", *map(str, record["architecture"]), "--seeds", *seeds]
    command += ["--config", *[f"{k}={v}" for k, v in record.get("config", {}).items()]]
elif kind == "relu-extraction":
    i, h, o = map(str, record["architecture"])
    command += [kind, "--inputs", i, "--hidden", h, "--outputs", o, "--seeds", *seeds]
elif kind == "orientation":
    command += [kind, "--sizes", *map(str, trials[0]["layer_sizes"]), "--seeds", *seeds]
else:
    command += ["verification-power"]

run = subprocess.run(command, capture_output=True, text=True)
print(f"## {record_path}\n`{' '.join(command[:6])} ...` exit {run.returncode}")
if not run.stdout:
    print(run.stderr[-2000:])
    sys.exit(0)
new = json.loads(run.stdout)
Path("out").mkdir(exist_ok=True)
Path("out", f"{kind}-{record_path.name}").write_text(run.stdout)
diff = list(differences(trials, new["trials"]))
print(f"recorded numpy {record.get('software', {}).get('numpy')}, now {new['software']['numpy']}")
print(f"cpu now: {new['software']['cpu']}")
print(f"trials {len(trials)} recorded, {len(new['trials'])} rerun, {len(diff)} differing values")
for path, a, b in diff[:12]:
    print(f"- `{path}`: {str(a)[:90]} -> {str(b)[:90]}")

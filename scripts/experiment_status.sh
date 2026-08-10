#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
state="$repo_dir/results/experiments/studyloop-full-source-grounded-v2-final/state.json"
if [[ ! -f "$state" ]]; then
  echo "StudyLoop full experiment has not created a checkpoint."
  exit 1
fi
python3 - "$state" <<'PY'
import json, statistics, sys
from datetime import datetime, timezone
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
cells=s['cells']; total=len(cells)
done=[c for c in cells if c['status'] in {'completed','failed'} and (c['status']=='completed' or c['attempts']>=s['configuration']['max_attempts'])]
ok=[c for c in cells if c['status']=='completed']; failed=[c for c in cells if c['status']=='failed' and c['attempts']>=s['configuration']['max_attempts']]
running=next((c for c in cells if c['status']=='running'),None)
dur=[]
for c in ok:
 try: dur.append((datetime.fromisoformat(c['completed_at'])-datetime.fromisoformat(c['started_at'])).total_seconds())
 except (KeyError,ValueError): pass
print(f"Status: {s.get('status','unknown')}")
print(f"Progress: {len(done)} / {total} terminal")
print(f"Successful: {len(ok)}")
print(f"Failed after retries: {len(failed)}")
print(f"Started: {s.get('run_started_at',s.get('created_at'))}")
print(f"Mean completed trajectory: {statistics.mean(dur)/60:.1f} min" if dur else "Mean completed trajectory: n/a")
if running: print(f"Current: {running['condition']} / {running['budget']} / {running['question_id']} / thinking={running['evaluation_thinking']} / attempt={running['attempts']}")
elif s.get('current_cell_id'): print(f"Current: {s['current_cell_id']}")
else: print("Current: none")
if failed:
 print("Failed cells:")
 for c in failed: print(f"  {c['cell_id']}: {c.get('error','unknown')}")
PY
echo
systemctl is-active studyloop-full-experiment.service 2>/dev/null || true
curl -fsS --max-time 3 http://127.0.0.1:11434/api/ps | python3 -c 'import json,sys; d=json.load(sys.stdin); print("Ollama models:", ", ".join(m["name"] for m in d.get("models",[])) or "idle")' 2>/dev/null || echo "Ollama health: unavailable"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true

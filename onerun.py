import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
print("BASE_URL:", os.getenv("VALIDATOR_BASE_URL"))
print("MODEL   :", os.getenv("VALIDATOR_MODEL"))
print("KEY set :", bool(os.getenv("VALIDATOR_API_KEY")))

from validator.runner import Run
import validator.model as model
import validator.baseline as baseline

orig = model.complete
def traced(messages, **kw):
    r = orig(messages, **kw)
    print("  usage:", r.get("usage"))
    return r
model.complete = traced
baseline.complete = traced

run = Run.load(Path("artifacts/001"), Path("."))
print("\nrun:", run.run_id, "| has figure:", run.figure is not None)
print("task:", run.instructions[:120], "...")
print("\nerrors:")
for e in baseline.validate(run):
    print(" -", e.family.value, "|", e.evidence[:300])


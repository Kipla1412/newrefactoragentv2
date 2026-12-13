# Endoscopy Triage

The endoscopy usecase runs six image tools in ephemeral Modal Sandboxes: detect,
classify, segment, enhance, visual QA, and report. This document is the operational
guide — what to set up once, what happens on every call, and how to tell whether a
result is real or a fallback.

| Piece | Location |
|---|---|
| Sandbox runner | `sandbox/modal_runner.py` |
| Tools | `tools/builtin/endo_*_tool.py` |
| Workflow | `customagents/endoscopy/endo_triage_workflow.py` |
| Weight uploader | `sandbox/download_weights.py` |

## Prerequisites (do these once)

### 1. Authenticate with Modal

The CLI reads `~/.modal.toml`. Confirm it is working:

```bash
uv run modal profile current
```

### 2. Create the weights volume

`endo-weights` is created on first use (`Volume.from_name(..., create_if_missing=True)`),
but you can create it explicitly:

```bash
uv run modal volume create endo-weights
```

### 3. Put the weights **into the volume**

This is the step people skip. The sandbox runs with `block_network=True`, so
**nothing is downloaded inside the container** — weights must already be on the
volume at `/weights`.

Public checkpoints — download server-side, into the volume:

```bash
uv run modal run sandbox/download_weights.py \
  --source hf --repo-id <repo-id> --filename <file> --save-as afacnet_cls.pth
```

Private or institutional checkpoints — they only exist on your machine, so upload:

```bash
uv run modal volume put endo-weights ./afacnet_cls.pth /afacnet_cls.pth
```

Filenames must match what the tools expect:

| Tool | Path |
|---|---|
| `endo_detect` | `/weights/yolov8_endo.pt` |
| `endo_classify` | `/weights/afacnet_cls.pth` |
| `endo_segment` | `/weights/uniendo_seg.pt` |
| `endo_enhance` | `/weights/polyp_gen_enhance.pth` |
| `endo_vqa` | `/weights/llava_med_endo.pt` |

Verify:

```bash
uv run modal volume ls endo-weights /
```

## What happens on every tool call

You invoke a tool locally:

```bash
uv run python -c "… EndoClassifyTool(Config()).execute(…) …"
```

`sandbox/modal_runner.py` then performs these steps:

| # | Step | Code |
|---|---|---|
| 1 | The async tool hands off to a worker thread so the event loop is never blocked | `await asyncio.to_thread(run_in_modal_sandbox, …)` |
| 2 | Find or create the app | `modal.App.lookup("endo-agent-sandbox", create_if_missing=True)` |
| 3 | Build the image — **cached after the first run** | `.debian_slim("3.11").apt_install(…).pip_install("torch", "ultralytics", …)` |
| 4 | Resolve the persistent volume | `modal.Volume.from_name("endo-weights")` |
| 5 | Start an **ephemeral** sandbox | `modal.Sandbox.create(app=…, image=…, volumes={"/weights": vol}, timeout=180, gpu=…)` |
| 6 | Create the work directory | `sb.exec("mkdir", "-p", "/workspace")` → `.wait()` → check `returncode` |
| 7 | Upload the script and the image | `sb.filesystem.write_text(…)`, `sb.filesystem.write_bytes(…)` |
| 8 | Run inference inside the container | `sb.exec("python3", "/workspace/run_task.py")` → `.wait()`; on non-zero, raise with `stderr` |
| 9 | Read the result | `sb.filesystem.read_text("/workspace/result.json")` → `json.loads` |
| 10 | Copy back any artifact (the enhanced PNG) | `sb.filesystem.read_bytes` → write to `download_local_path` |
| 11 | **Always** destroy the container | `sb.terminate()` in a `finally` block |

The dict returns to your process, the tool wraps it in
`ToolResult.success_result(…)`, and the sandbox is gone.

## Three things that trip people up

1. **`gpu="T4"` requires a payment method on the Modal account.** Without one you get
   *"Please add a payment method to use T4 GPU sandboxes."* Pass `gpu=None` to run on
   CPU; the runner omits the `gpu` argument entirely so no GPU is billed.
2. **The volume must be populated.** If `/weights` is empty, every tool silently takes
   its fallback path and reports `used_checkpoint: False`. Results are then meaningless
   — the classifier is an untrained network, so its scores are noise.
3. **The first call after an image change is slow.** Step 3 rebuilds the image; later
   calls reuse the cache.

## Verifying a deployment

Cheapest first.

### 1. Wiring only — no Modal call, ~1 second

```bash
uv run python -c "
from config.config import Config
from tools.registry import create_default_registry
r = create_default_registry(Config())
endo = [t for t in r.get_tools() if t.name.startswith('endo_')]
print('registered:', sorted(t.name for t in endo))
print('schemas ok:', [t.validate_params({'image_path': '/tmp/x.jpg', 'gpu': None}) == [] for t in endo])
"
```

Expected: all six registered, every schema `True`.

### 2. One tool — real sandbox, CPU

```bash
uv run python -c "
import asyncio, pathlib
from PIL import Image
from config.config import Config
from tools.base import ToolInvocation
from tools.builtin.endo_classify_tool import EndoClassifyTool
Image.new('RGB', (512, 512), (140, 90, 80)).save('/tmp/endo_sample.jpg')
r = asyncio.run(EndoClassifyTool(Config()).execute(ToolInvocation(
    params={'image_path': '/tmp/endo_sample.jpg', 'gpu': None},
    cwd=pathlib.Path.cwd())))
print(r.success, '|', r.error or '')
print(r.output)
"
```

Healthy output:

```
True |
Predicted: Polyp (confidence: 0.644)
Probabilities: Adenoma=0.0, Cancer=0.0001, Normal=0.3559, Polyp=0.644
Specialist review required: True
Checkpoint loaded (/weights/afacnet_cls.pth): False | Device: cpu
```

`Checkpoint loaded … False` here means the fallback path ran. Once weights are
uploaded it must read `True`.

### 3. The whole pipeline

```bash
uv run python -c "
import asyncio
from customagents.endoscopy.endo_triage_workflow import run_endo_triage
r = asyncio.run(run_endo_triage('/tmp/endo_sample.jpg', case_id='END-001', gpu=None))
print(r['priority'], r['requires_specialist_review'])
print(r['report_markdown'])
"
```

Expected: a priority (`ROUTINE` / `MEDIUM` / `HIGH`) and an
`# Endoscopy Triage Summary — END-001` block.

## Reading a result correctly

`used_checkpoint` is the only reliable signal that real weights ran:

| Value | Meaning |
|---|---|
| `True` | the checkpoint was found at `/weights/…` and loaded |
| `False` | not found — the tool ran its smoke path; **do not trust the numbers** |

One trap: `endo_classify` loads with `strict=False`, so `used_checkpoint: True` does
**not** by itself prove the weights applied — a shape mismatch loads nothing and still
returns `True`. Check the probabilities:

- **Trained weights** → uneven distribution (e.g. `Polyp=0.91, Normal=0.07`)
- **Silently unloaded** → roughly uniform `0.25` across all four classes

Template for the three inference tools:

```bash
uv run python -c "
import asyncio, pathlib
from config.config import Config
from tools.base import ToolInvocation
from tools.builtin.endo_detect_tool import EndoDetectTool
from tools.builtin.endo_classify_tool import EndoClassifyTool
from tools.builtin.endo_segment_tool import EndoSegmentTool

async def main():
    cwd, cfg, img = pathlib.Path.cwd(), Config(), '/tmp/endo_sample.jpg'
    for label, tool, extra in [
        ('detect',   EndoDetectTool(cfg),   {}),
        ('classify', EndoClassifyTool(cfg), {}),
        ('segment',  EndoSegmentTool(cfg),  {'bbox': [100, 100, 400, 400]}),
    ]:
        r = await tool.execute(ToolInvocation(
            params={'image_path': img, 'gpu': None, **extra}, cwd=cwd))
        m = r.metadata
        print(f\"{label:9s} ok={r.success} used_checkpoint={m.get('used_checkpoint')} \"
              f\"count={m.get('count')} label={m.get('predicted_label')} \"
              f\"coverage={m.get('coverage_percent')}\")
        if not r.success:
            print('   error:', (r.error or '')[:200])
asyncio.run(main())
"
```

Pass a real `bbox` to `segment` — without one it segments the whole frame and
`coverage_percent` approaches 100%, which tells you nothing.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Please add a payment method to use T4 GPU sandboxes` | `gpu="T4"` on an account without billing | pass `gpu=None` |
| `ImportError: libxcb.so.1: cannot open shared object file` | slim image lacks the GL/X libs `opencv-python` links against | the runner installs `libgl1`/`libxcb1`/… and `opencv-python-headless`; keep `DEFAULT_APT_PACKAGES` intact |
| `Sandbox script failed (exit 1)` | the task raised inside the container | the message includes the container `stderr` — read it |
| `Image not found` | bad local path | checked before Modal is called |
| `Failed creating /workspace` | `mkdir` failed in the container | infrastructure issue, not your image |
| `used_checkpoint: False` | weights not on the volume, or filename mismatch | `uv run modal volume ls endo-weights /` |
| probabilities all ≈ `0.25` | state dict didn't apply (`strict=False` is silent) | diff the checkpoint keys against the model |

## Scope note

`endo_detect` and `endo_classify` are required by the workflow; `endo_segment`,
`endo_vqa` and `endo_enhance` are best-effort and are skipped when there is no lesion
and no `bbox`. `endo_enhance` costs an extra sandbox, so it is off by default
(`enhance=False`).

# Invoice extractor — Qwen2-VL-2B + LoRA

Run a vision-language model on invoice PDFs to get the fields back as JSON.
Three things you can do:

1. **Test the base model on one invoice** (no adapter).
2. **Create training data + fine-tune to make an adapter.**
3. **Test the adapter on one invoice.**

All commands run from `D:\dev\lora\fine_tuning_protein\` in PowerShell.

---

## One-time setup

You only do this once. Skip to the next section if your setup already works.

### 0.1  Install CUDA PyTorch

The default `pip install torch` gives you a CPU-only build. For your GPU you
need the CUDA build:

```powershell
python -m pip uninstall -y torch torchvision
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

(If your NVIDIA driver is older than ~525, use `cu118` instead of `cu121`.)

### 0.2  Install the rest

```powershell
python -m pip install -r requirements.txt
```

### 0.3  Verify the GPU is visible

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected output:
```
True NVIDIA GeForce GTX 1650 Ti
```

If it says `False`, your PyTorch is still CPU-only — repeat step 0.1.

### 0.4  Download the base model (~4.5 GB)

```powershell
python modeldl.py
```

Writes the model files to `./models/Qwen2-VL-2B-Instruct/`. Skip this step
if that folder already has `model.safetensors`.

---

## 1.  Test the base model on one invoice (no adapter)

```powershell
python test.py "invoice_dataset\invoice_Aaron Bergman_36258.pdf" --no-adapter
```

What this does:
- renders page 1 of the PDF to an image,
- feeds the image + extraction prompt to **base Qwen2-VL-2B** (no adapter),
- prints the JSON extraction to the terminal.

You should see:
```
Device: cuda
... (model loading)
Extracted JSON:
{
  "vendor_name": "...",
  "invoice_number": "36258",
  ...
}
```

Takes roughly 10–30 seconds on a GTX 1650 Ti. Works on any invoice PDF, not
just the ones in `invoice_dataset/`:

```powershell
python test.py "C:\path\to\any_invoice.pdf" --no-adapter
```

---

## 2.  Create training data and fine-tune the adapter

This is three steps: auto-label some PDFs, eyeball the labels, then train.

### 2.1  Auto-label PDFs

```powershell
python create_json.py --limit 50
```

This runs the **base** model on the first 50 PDFs in `invoice_dataset/` and
writes `training_data.json`. Roughly 10–30 minutes total.

Other options:
```powershell
python create_json.py --limit 200          # label first 200
python create_json.py --limit 0            # label ALL 1009 (takes hours)
python create_json.py --limit 0 --resume   # continue an interrupted run
```

### 2.2  Spot-check the labels (important)

Open `training_data.json` and look at 10–20 random entries against the
matching PDFs:

```powershell
notepad training_data.json
```

Fix any wrong field values by hand. **Bad labels here → bad adapter.**
Watch especially for:
- wrong dates / wrong date format,
- totals confused with subtotals,
- vendor name vs. "bill to" address mix-up.

### 2.3  Fine-tune

```powershell
python finetune.py
```

Trains a LoRA adapter (~10–30 MB) on the JSON labels. Default is 2 epochs;
on a GTX 1650 Ti with 50 samples expect roughly 20–40 minutes total.

Final line you want to see:
```
============================================================
Adapter saved to: vlm_adapter\final
============================================================
```

The adapter lives at `./vlm_adapter/final/`.

**If you OOM during training**, lower the image size — open `finetune.py`
and change:
```python
MAX_PIXELS = 512 * 512
```
to `384 * 384` or `256 * 256`, then re-run.

---

## 3.  Test the adapter on one invoice

```powershell
python test.py "invoice_dataset\invoice_Aaron Bergman_36258.pdf"
```

**No flag this time.** `test.py` automatically loads `./vlm_adapter/final/`
on top of the base model. You'll see:

```
Loading adapter: ./vlm_adapter/final
...
Extracted JSON:
{ ... }
```

Compare the adapter's output against the base model's output on the same
PDF to see what the fine-tune actually changed:

```powershell
python test.py "invoice_dataset\invoice_Aaron Bergman_36258.pdf" --no-adapter
python test.py "invoice_dataset\invoice_Aaron Bergman_36258.pdf"
```

---

## Quick reference

| What you want | Command |
|---|---|
| Test without adapter | `python test.py "<pdf>" --no-adapter` |
| Label data | `python create_json.py --limit 50` |
| Fine-tune adapter | `python finetune.py` |
| Test with adapter | `python test.py "<pdf>"` |

## Troubleshooting

- **`ModuleNotFoundError: No module named 'fitz'`** — run
  `python -m pip install -r requirements.txt` (not bare `pip`, which may
  install into a different Python).
- **`Device: cpu` printed** — your PyTorch is CPU-only; redo step 0.1.
- **`torch.cuda.OutOfMemoryError`** — lower `MAX_PIXELS` in the script that
  failed.
- **`bitsandbytes` import error** — `python -m pip install -U bitsandbytes`.
- **Adapter folder is missing** — make sure step 2.3 finished and there are
  files in `./vlm_adapter/final/`. `test.py` falls back to base model with a
  warning if it can't find them.

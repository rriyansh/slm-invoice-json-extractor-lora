# Invoice Text to JSON with Ollama, Pydantic and LoRA

This Python prototype extracts structured fields from invoice text using a local Ollama model, then validates the JSON response with Pydantic. The repository also includes an experimental LoRA fine-tuning configuration for Llama 3.2 3B Instruct and a quantized GGUF export path.

It answers two separate questions: **How do I convert plain invoice text to validated JSON?** and **What does a LoRA training workflow for invoice extraction look like?** The source defines those paths. It does not establish a trained artifact, benchmark accuracy, OCR support, or a production deployment.

## Architecture preview

![The optional training path requests a quantized GGUF export. The separate inference path accepts text and validates Ollama output with Pydantic.](docs/architecture.svg)

<details>
<summary>Expand the detailed workflow diagram</summary>

```mermaid
flowchart TD
    D["Labeled JSONL examples"] --> T["Run LoRA adaptation on pretrained Llama 3.2 3B"]
    T --> G["Requested GGUF Q4_K_M export"]
    G --> M["Register compatible local model with Ollama"]
    I["Text extracted outside this repo"] --> O["Request JSON from invoice-extractor"]
    M --> O
    O --> V{"JSON parse and Pydantic validation pass?"}
    V -->|"Yes"| S["Return structured record"]
    V -->|"No"| E["Return validation error and raw model output"]
```

</details>

## What fields does the extractor return?

| Field | Current contract |
| --- | --- |
| `invoice_number` | Required string |
| `date` | Required string; there is no ISO date validator in the current schema |
| `vendor_name` | Required string |
| `gstin` | Optional string for an Indian goods-and-services tax identifier |
| `total_amount` | Required float; currency and decimal accounting rules are not enforced |

The [Pydantic schema](src/schema.py) checks incoming types and required fields. It does not prove that the model copied values faithfully from the invoice.

## How does local invoice extraction work?

1. Supply text that was extracted from an invoice separately. Photos, scans and PDFs require a separate OCR or text extraction step.
2. The [inference script](src/inference.py) asks the locally configured `invoice-extractor` Ollama model for JSON.
3. The script decodes the model output and validates it against `InvoiceSchema`.
4. A valid record is returned with a success status. Invalid JSON or a schema error is returned as an error, not a successful extraction.

The example in the inference script is a text-only smoke-test input, not a benchmark. It requires a running Ollama installation and an available `invoice-extractor` model.

## What does LoRA fine-tuning configure?

The [training script](src/train.py) loads the pretrained Unsloth Llama 3.2 3B Instruct checkpoint in 4-bit mode, configures a small LoRA adapter and reads supervised examples from [the JSONL dataset](data/train_invoices.jsonl). The script requests a Q4_K_M GGUF export after training. The [Ollama Modelfile](Modelfile) expects the exported file at its configured path.

The included dataset contains one example, sufficient to demonstrate the instruction/input/output structure but not to demonstrate generalization. The script is an adaptation of a pretrained model, not pretraining from scratch. Check compatible versions and hardware before attempting to reproduce it; dependencies in [requirements.txt](requirements.txt) are not pinned.

## Choose a verification path

- **Offline schema and inference contract:** [GitHub Actions](.github/workflows/ci.yml) uses fake Ollama responses to check valid data, invalid JSON, and missing fields. No model weights, Ollama service, or GPU are needed.
- **Local model smoke test:** follow the instructions below when you have a compatible GGUF. This checks model integration, not field accuracy.
- **Training experiment:** read [the training configuration](#what-does-lora-fine-tuning-configure) and confirm compatible versions and hardware. A training run and export are not part of CI.

## Run the text-only smoke example

Install and start [Ollama](https://ollama.com/) separately. Use a virtual environment for the inference dependencies; the complete requirements list also pulls in training libraries. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "ollama<1" "pydantic>=2,<3"
# Once you have the compatible GGUF locally at the path in Modelfile:
ollama create invoice-extractor -f Modelfile
python src/inference.py
```

Inspect the included sample for a returned `status` and expected schema fields. `python -m compileall -q src` checks syntax only. The offline CI smoke check exercises the schema and inference result handling, not an accuracy benchmark. Successful validation is not proof of extraction accuracy. Do not expose raw model output from failed validation in a production API or log.

## What should be verified before a production rollout?

- Build a permitted, redacted dataset spanning multiple suppliers and templates, and hold entire suppliers or templates out of training.
- Compare field-level and full-record accuracy against labeled invoices and an untuned baseline. Report format failures, invented values and manual-review rates separately.
- Check quantized output against the same held-out examples. Record model version and export checksum, latency and memory.
- Validate decimal totals and dates against source text, route uncertain cases to human review, and avoid logging private invoices or raw model output.

Read the [full invoice model fine-tuning case study](https://iamreyansh.online/projects/invoice-model-fine-tuning) for the workflow and the distinction between the prototype and the tests needed for a production release.

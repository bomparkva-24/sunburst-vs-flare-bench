# Sunburst vs. Flare Bench

Compare GPT Image 2.6 Sunburst and Flare using your own prompts. The benchmark generates paired images and records latency, failures, and reported token usage.

OpenAI positions:

- `gpt-image-2.6-sunburst` for detailed visual work
- `gpt-image-2.6-flare` for faster iteration

> This project uses CometAPI’s OpenAI-compatible endpoint. Confirm that your account supports both model IDs and the parameters below before running a large benchmark.

## What It Measures

For each generation:

- Model and prompt
- Generation time
- Success or failure
- Reported input and output tokens, when available
- Output filename
- Request ID, when available

Image quality is not scored automatically. Compare the paired outputs yourself using the suggested rubric below.

## Setup

Requires Python 3.9 or later:

```bash
python -m pip install --upgrade openai
export COMETAPI_KEY="your_api_key_here"
```

Create `prompts.txt` with one prompt per line:

```text
A studio photograph of a red ceramic mug on a white background
A travel poster for Kyoto in spring, no text
A technical cutaway illustration of a mechanical wristwatch
```

Blank lines and lines beginning with `#` are ignored.

## Run

```bash
python bench.py prompts.txt --quality medium --size 1024x1024
```

For a more useful comparison, run each prompt several times:

```bash
python bench.py prompts.txt \
  --quality medium \
  --complexity low \
  --size 1024x1024 \
  --runs 3
```

Results are saved to:

```text
out/
results.csv
```

## Script

Create `bench.py`:

```python
import argparse
import base64
import csv
import os
import random
import time
from pathlib import Path

from openai import APIError, APITimeoutError, OpenAI, RateLimitError

MODELS = [
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare GPT Image 2.6 Sunburst and Flare."
    )
    parser.add_argument(
        "prompts",
        type=Path,
        help="Text file containing one prompt per line",
    )
    parser.add_argument(
        "--quality",
        choices=["low", "medium", "high", "xhigh", "max", "auto"],
        default="medium",
    )
    parser.add_argument(
        "--complexity",
        choices=["low", "medium", "high"],
        default="low",
    )
    parser.add_argument(
        "--size",
        default="1024x1024",
        help="Output dimensions, such as 1024x1024",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Generations per prompt and model",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used to shuffle request order",
    )
    return parser.parse_args()


def load_prompts(path):
    if not path.is_file():
        raise SystemExit(f"Prompt file not found: {path}")

    prompts = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    if not prompts:
        raise SystemExit("No prompts found.")

    return prompts


def usage_value(usage, *names):
    if usage is None:
        return ""

    for name in names:
        value = getattr(usage, name, None)

        if value is not None:
            return value

        if isinstance(usage, dict) and usage.get(name) is not None:
            return usage[name]

    return ""


def main():
    args = parse_args()

    if args.runs < 1:
        raise SystemExit("--runs must be at least 1.")

    api_key = os.environ.get("COMETAPI_KEY")
    if not api_key:
        raise SystemExit("Set COMETAPI_KEY before running this script.")

    prompts = load_prompts(args.prompts)
    output_dir = Path("out")
    output_dir.mkdir(exist_ok=True)

    client = OpenAI(
        base_url="https://api.cometapi.com/v1",
        api_key=api_key,
        timeout=180,
        max_retries=2,
    )

    jobs = [
        (prompt_id, prompt, run, model)
        for prompt_id, prompt in enumerate(prompts, start=1)
        for run in range(1, args.runs + 1)
        for model in MODELS
    ]

    random.Random(args.seed).shuffle(jobs)
    rows = []

    for prompt_id, prompt, run, model in jobs:
        variant = model.rsplit("-", 1)[-1]
        filename = (
            f"prompt-{prompt_id:03d}-run-{run:02d}-{variant}.png"
        )
        output_path = output_dir / filename

        started = time.perf_counter()
        status = "ok"
        error = ""
        input_tokens = ""
        output_tokens = ""
        request_id = ""

        try:
            result = client.images.generate(
                model=model,
                prompt=prompt,
                quality=args.quality,
                size=args.size,
                extra_body={"complexity": args.complexity},
            )

            elapsed = time.perf_counter() - started
            image_base64 = result.data[0].b64_json

            if not image_base64:
                raise RuntimeError("The response contained no base64 image.")

            output_path.write_bytes(
                base64.b64decode(image_base64)
            )

            usage = getattr(result, "usage", None)
            input_tokens = usage_value(
                usage,
                "input_tokens",
                "prompt_tokens",
            )
            output_tokens = usage_value(
                usage,
                "output_tokens",
                "completion_tokens",
            )
            request_id = (
                getattr(result, "_request_id", None)
                or getattr(result, "request_id", None)
                or ""
            )

        except (
            APITimeoutError,
            RateLimitError,
            APIError,
            RuntimeError,
        ) as exc:
            elapsed = time.perf_counter() - started
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            output_path = Path("")

        rows.append({
            "prompt_id": prompt_id,
            "run": run,
            "model": model,
            "quality": args.quality,
            "complexity": args.complexity,
            "size": args.size,
            "seconds": f"{elapsed:.3f}",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "status": status,
            "file": str(output_path),
            "request_id": request_id,
            "error": error,
            "prompt": prompt,
        })

        print(
            f"{status.upper():5} "
            f"{model:26} "
            f"{elapsed:7.2f}s "
            f"{output_path}"
        )

    fieldnames = [
        "prompt_id",
        "run",
        "model",
        "quality",
        "complexity",
        "size",
        "seconds",
        "input_tokens",
        "output_tokens",
        "status",
        "file",
        "request_id",
        "error",
        "prompt",
    ]

    with Path("results.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nSuccessful-request latency:")

    for model in MODELS:
        timings = [
            float(row["seconds"])
            for row in rows
            if row["model"] == model and row["status"] == "ok"
        ]

        if timings:
            average = sum(timings) / len(timings)
            print(
                f"{model}: {average:.2f}s average "
                f"across {len(timings)} images"
            )
        else:
            print(f"{model}: no successful requests")


if __name__ == "__main__":
    main()
```

## Comparing Image Quality

Review each Sunburst–Flare pair without looking at the model name first.

| Criterion | Score |
|---|---:|
| Prompt adherence | 1–5 |
| Composition | 1–5 |
| Fine detail | 1–5 |
| Text accuracy, if relevant | 1–5 |
| Freedom from visual artifacts | 1–5 |
| Overall preference | Sunburst / Flare / Tie |

For a fairer comparison:

- Use identical prompts and settings.
- Generate several samples from each model.
- Randomize request order.
- Hide model names during review.
- Use prompts from your real workload.
- Record failed requests.
- Avoid conclusions based on one image pair.

Image generation is nondeterministic, so several runs are more informative than a single result.

## Cost

The benchmark records token usage when CometAPI returns it, but it does not hard-code pricing.

Check current CometAPI rates before calculating cost. Equal per-token rates do not necessarily mean equal per-image cost because token consumption can differ by model, quality, size, and prompt.

## Limitations

- Network conditions and provider load affect latency.
- Initial requests may be slower.
- Provider-side retries may affect elapsed time.
- Usage fields can vary by provider or SDK version.
- Image quality requires human or task-specific evaluation.
- Moderation may block some prompts.
- Generated images can contain inaccuracies or artifacts.

## Compatibility

Before running the benchmark, confirm that CometAPI supports:

- `gpt-image-2.6-sunburst`
- `gpt-image-2.6-flare`
- The Images API generation endpoint
- The selected quality, complexity, and size settings
- Base64 image responses
- Usage reporting for image requests
- Current pricing and rate limits

The script sends `complexity` through `extra_body` for compatibility with SDK versions that do not expose the parameter directly.

## Links

- [GPT Image 2.6 on CometAPI](https://www.cometapi.com/models/openai/gpt-image-2-6/?utm_source=google&utm_medium=github&utm_campaign=bom)
- [CometAPI documentation](https://apidoc.cometapi.com)
- [Official OpenAI image-generation documentation](https://developers.openai.com/api/docs/guides/image-generation)

## License

MIT. Add a `LICENSE` file containing the MIT License before publishing.

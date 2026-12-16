"""Command line entry point: bee-judgy --config config.toml."""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from . import brand
from .artifact_store import ArtifactStore
from .config import load_config
from .errors import JudgyError
from .llm import build_client
from .pipeline import Pipeline
from .reports import write_reports


def _display(result: dict, config: dict) -> str:
    candidate = result.get("candidate") or {}
    fields = config["dataset"]["id_fields"]
    return " / ".join(str(candidate.get(field, "")) for field in fields if candidate.get(field)) or result["id"]


def _progress(config: dict):
    def report(result: dict, cached: bool) -> None:
        name = _display(result, config)
        if result.get("status") != "ok":
            print(f"  x {name}: evaluation failed")
        elif not result.get("eligible"):
            print(f"  - {name}: ineligible ({', '.join(result['blocking_reasons'])})")
        else:
            mark = "cache" if cached else "ok"
            print(f"  + {name}: {result['final_score']:.2f}/10 ({mark})")

    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=brand.NAME, description=brand.TAGLINE)
    parser.add_argument("--config", default="config.toml", help="Path to the TOML config (default: config.toml)")
    parser.add_argument("--no-cache", action="store_true", help="Ignore previous evaluations")
    parser.add_argument("--concurrency", type=int, default=None, help="Max evaluations in flight")
    parser.add_argument(
        "--prune-artifacts",
        action="store_true",
        help="Delete unreferenced artifact blobs and ontologies, then exit",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"{brand.BEE} {brand.NAME} · {brand.TAGLINE}")

    try:
        config = load_config(args.config)
        load_dotenv(Path(config["base_dir"]) / ".env")
        load_dotenv()
        if args.concurrency is not None:
            if args.concurrency < 1:
                parser.error("--concurrency must be >= 1")
            config["llm"]["max_concurrency"] = args.concurrency

        if args.prune_artifacts:
            removed = ArtifactStore(config["artifacts"]["dir"]).prune()
            print(
                f"Pruned {removed['blobs']} blobs, {removed['ontologies']} ontologies, "
                f"{removed['files']} stray files."
            )
            return 0

        client = build_client(config)
        pipeline = Pipeline(config, client, use_cache=not args.no_cache)
        if config["llm"]["validate"]:
            print(f"Validating provider {config['llm']['model']}...")
            client.validate()

        ranking = pipeline.run(progress=_progress(config))
        output = write_reports(ranking, config)
    except JudgyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

    selected = [result for result in ranking if result.get("selected")]
    print(f"\nEvaluated {len(ranking)} candidates, selected {len(selected)}.")
    for result in selected[:10]:
        print(f"  {result['rank']:>3}. {_display(result, config)}: {result['final_score']:.2f}/10")
    print(f"Reports written to {output}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

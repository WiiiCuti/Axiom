"""Run the reviewer-labelled scientific extraction gold set against the configured LLM."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from src.evaluation.research_gold import run_scientific_extraction_gold
from src.extraction.scientific_extractor import ScientificExtractor


async def main() -> None:
    path = Path(__file__).parents[2] / "tests" / "fixtures" / "research_gold_set.json"
    gold = json.loads(path.read_text(encoding="utf-8"))
    result = await run_scientific_extraction_gold(ScientificExtractor(), gold["cases"])
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":  # pragma: no cover - explicit operator command
    asyncio.run(main())

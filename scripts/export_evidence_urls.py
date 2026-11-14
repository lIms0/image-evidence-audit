"""Export retrieved URLs without redistributing article text."""

import argparse
import csv
import json
from pathlib import Path


def export_urls(evidence_path, output_path):
    records = []
    with Path(evidence_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = sample.get("sample_id", sample.get("id"))
            for rank, item in enumerate(sample.get("evidence") or [], start=1):
                url = item.get("url")
                if url:
                    records.append((str(sample_id), rank, url))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "rank", "url"])
        writer.writerows(records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence_path", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    count = export_urls(args.evidence_path, args.output)
    print(f"Exported {count} URLs to {args.output}")


if __name__ == "__main__":
    main()

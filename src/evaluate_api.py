
import csv
import json
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data" / "wall-painting-assignment-samples" / "images"
LABELS_FILE = ROOT / "data" / "wall-painting-assignment-samples" / "labels.csv"

OUTPUT_DIR = ROOT / "outputs" / "final_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "http://127.0.0.1:8002/analyze"


def build_required_json(api_result):
    """
    Convert API response into the assignment's required JSON schema.
    """

    if not api_result.get("painting_found", False):
        return {
            "painting_found": False,
            "dimensions": None,
            "painting_clarity": None,
            "surroundings": None,
            "debug_image_url": api_result.get("debug_image_url")
        }

    raw_dimensions = api_result.get("dimensions") or {}

    dimensions = {
        "height_ft": raw_dimensions.get("height_ft"),
        "width_ft": raw_dimensions.get("width_ft"),
        "corners_px": raw_dimensions.get("corners_px", []),
        "scale_source": raw_dimensions.get("scale_source"),
        "confidence": raw_dimensions.get("confidence", 0.0)
    }

    painting_clarity = api_result.get("painting_clarity") or {
        "status": "needs_review",
        "obstructed_pct": None,
        "obstructions": [],
        "quality_issues": ["Clarity analysis unavailable."],
        "confidence": 0.0
    }

    surroundings = api_result.get("surroundings") or {
        "status": "needs_review",
        "hindrances": [],
        "confidence": 0.0
    }

    return {
        "painting_found": True,
        "dimensions": dimensions,
        "painting_clarity": painting_clarity,
        "surroundings": surroundings,
        "debug_image_url": api_result.get("debug_image_url")
    }


def main():

    with open(
        LABELS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        labels = list(csv.DictReader(file))

    successful = 0
    failed = []

    print("\nWALLVISION-AI REQUIRED JSON GENERATION")
    print("=" * 60)

    for index, row in enumerate(labels, start=1):

        filename = row["file"]
        image_path = IMAGE_DIR / filename

        if not image_path.exists():
            print(f"[SKIP] Missing image: {filename}")
            failed.append(filename)
            continue

        try:
            with open(image_path, "rb") as image_file:
                response = requests.post(
                    API_URL,
                    files={
                        "image": (
                            filename,
                            image_file,
                            "image/jpeg"
                        )
                    },
                    timeout=30
                )

            response.raise_for_status()
            api_result = response.json()

            required_result = build_required_json(api_result)

            output_filename = Path(filename).stem + ".json"
            output_path = OUTPUT_DIR / output_filename

            with open(
                output_path,
                "w",
                encoding="utf-8"
            ) as output_file:
                json.dump(
                    required_result,
                    output_file,
                    indent=4,
                    ensure_ascii=False
                )

            successful += 1

            print(
                f"[{index:02d}/{len(labels)}] "
                f"{filename} -> {output_filename} "
                f"| painting_found="
                f"{required_result['painting_found']}"
            )

        except Exception as exc:
            print(f"[ERROR] {filename}: {exc}")
            failed.append(filename)

    summary = {
        "total_images": len(labels),
        "json_files_created": successful,
        "failed_images": failed,
        "output_directory": str(OUTPUT_DIR)
    }

    with open(
        OUTPUT_DIR / "generation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("JSON GENERATION SUMMARY")
    print("=" * 60)
    print(f"Total images       : {len(labels)}")
    print(f"JSON files created : {successful}")
    print(f"Failed images      : {len(failed)}")
    print(f"Output directory   : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

"""List the external map inputs or check a local copy against the reference hashes."""
import argparse
import hashlib
import json
import sys

sys.dont_write_bytecode = True
from local_cache import DATA, cache_argument


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def inventory():
    return json.loads((DATA / "sources.json").read_bytes())


def verify(cache):
    inputs = inventory()
    issues = []
    for name, record in inputs.items():
        path = (cache if "url" in record else DATA) / name
        if not path.is_file():
            issues.append(f"Missing file: {name}")
        elif path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            issues.append(f"Size or SHA-256 mismatch: {name}")
    if issues:
        raise SystemExit("\n".join(issues) + "\nSee fig1/README.md for the input list.")
    return inputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cache_argument(parser)
    parser.add_argument("--check", action="store_true", help="Verify all files offline")
    args = parser.parse_args()
    if args.check:
        print(f"{len(verify(args.cache_dir))} inputs verified.")
    else:
        for record in inventory().values():
            if "url" in record:
                print(record["url"])

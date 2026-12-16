#!/usr/bin/env python3
"""Check that every container image in a Dockerfile or workflow is in ci/images.lock.yaml (#1680).

The images in the lock file are pinned by digest and do not come from Docker Hub. Needs no network.
An image that a third-party action pulls by itself cannot be seen here.
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOCK = "ci/images.lock.yaml"
REGISTRIES = ("public.ecr.aws/docker/library/", "mirror.gcr.io/")
PINNED = re.compile(r"[a-z0-9./_-]+@sha256:[0-9a-f]{64}")
WORKFLOW_PATTERNS = (
    r"^\s*(?:-\s*)?(?:image|container):\s*['\"]?([^\s'\"#]+)",
    r"\buses:\s*['\"]?docker://([^\s'\"#]+)",
    r"\bimage=([^\s'\",]+)",
)


def locked_images(text):
    return re.findall(r"^\s+image:\s*(\S+)\s*$", text, re.MULTILINE)


def lock_problems(images):
    problems = [] if images else [f"{LOCK} lists no images"]
    for image in images:
        if not image.startswith(REGISTRIES):
            problems.append(f"{LOCK}: {image} must come from {' or '.join(REGISTRIES)}")
        if not PINNED.fullmatch(image):
            problems.append(f"{LOCK}: {image} must be <repository>@sha256:<64 hex digits>, without a tag")
    return problems


def dockerfile_images(text):
    stages = {"scratch"}
    for number, line in enumerate(text.splitlines(), 1):
        match = re.match(r"\s*FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?", line, re.IGNORECASE)
        if match:
            if match[1].lower() not in stages:
                yield number, match[1]
            if match[2]:
                stages.add(match[2].lower())


def workflow_images(text):
    for number, line in enumerate(text.splitlines(), 1):
        if not line.lstrip().startswith("#"):
            for pattern in WORKFLOW_PATTERNS:
                for image in re.findall(pattern, line):
                    yield number, image


def reference_problems(name, text, images):
    path = pathlib.PurePosixPath(name)
    if path.name.startswith("Dockerfile") or path.suffix == ".dockerfile":
        found = dockerfile_images(text)
    elif name.startswith((".github/workflows/", ".github/actions/")) and path.suffix in (".yml", ".yaml"):
        found = workflow_images(text)
    else:
        return []
    return [f"{name}:{number}: {image} is not in {LOCK}" for number, image in found if image not in images]


def main():
    images = locked_images((ROOT / LOCK).read_text(encoding="utf-8"))
    problems = lock_problems(images)
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for name in filter(None, files.split("\0")):
        if "ockerfile" in name or name.startswith(".github/"):
            problems += reference_problems(name, (ROOT / name).read_text(encoding="utf-8"), images)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"{len(images)} images in {LOCK}; every image in a Dockerfile or workflow is one of them")
    return 0


if __name__ == "__main__":
    sys.exit(main())

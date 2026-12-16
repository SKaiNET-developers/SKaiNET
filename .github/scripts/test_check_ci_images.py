"""Run with: python3 -m unittest discover -s .github/scripts"""
import unittest

import check_ci_images as check

GOOD = "public.ecr.aws/docker/library/node@sha256:" + "1" * 64
OTHER = "public.ecr.aws/docker/library/node@sha256:" + "2" * 64


class CheckCiImagesTest(unittest.TestCase):
    def test_the_lock_file(self):
        self.assertEqual([GOOD], check.locked_images(f"images:\n  # image: no\n  - original: x\n    image: {GOOD}\n"))
        self.assertEqual([], check.lock_problems([GOOD]))
        for bad in ([], ["docker.io/library/node@sha256:" + "1" * 64], [GOOD[:-1]], ["mirror.gcr.io/moby/buildkit:latest"]):
            self.assertTrue(check.lock_problems(bad), bad)

    def test_dockerfiles(self):
        for text in (f"FROM {GOOD}", f"FROM --platform=linux/amd64 {GOOD} AS build\nFROM build", "FROM scratch"):
            self.assertEqual([], check.reference_problems("a/Dockerfile", text, [GOOD]), text)
        for text in ("FROM node:22", "from node:22 as build", f"FROM {OTHER}"):
            self.assertEqual(1, len(check.reference_problems("a/Dockerfile", text, [GOOD])), text)

    def test_workflows(self):
        name = ".github/workflows/x.yml"
        self.assertEqual([], check.reference_problems(name, f"container: {GOOD}\n# image: nginx\n", [GOOD]))
        for text in ("    image: postgres:16", "- uses: docker://alpine:3", "driver-opts: image=moby/buildkit:latest"):
            self.assertEqual(1, len(check.reference_problems(name, text, [GOOD])), text)

    def test_other_files_are_ignored(self):
        self.assertEqual([], check.reference_problems("docs/x.yml", "image: nginx", [GOOD]))


if __name__ == "__main__":
    unittest.main()

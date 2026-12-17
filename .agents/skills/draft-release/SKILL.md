---
name: draft-release
description: Create a draft GitHub release with version tag and release notes. Use when requested to prepare or draft a release. Ignore when publishing, editing, or deleting existing releases.
---

# Draft a release

Create a **draft** release. Never publish, do not create a pull request, and do not request a review. Publishing is
the human's decision.

## Prerequisites

- `gh` CLI installed and logged in. The org policy forbids classic PATs and forbids fine-grained PATs with a lifetime
  greater than 366 days. A fine-grained PAT with `Releases: Read and write` on this repository is required.
- Working tree clean, `main` checked out, and in sync with `origin/main`.

## Steps

1. Determine the next version. This project uses `setuptools-scm`, so the version is derived from git tags: inspect
   `git tag --sort=-v:refname` and propose the next version (e.g. `v1.10` -> `v1.11.0`). Confirm the version with the
   user before creating anything.
2. Collect the changes since the previous tag: `git log --no-merges --pretty=%s <previous-tag>..main`. Group them by
   type into sections such as New features, Fixes, and Documentation, referencing issue numbers (`#NNN`) where the
   commit message contains one.
3. Write the release notes to a temporary file, e.g. `/tmp/opencode/release_notes.md`.
4. Create the **local** tag on `main`: `git tag <version>`.
5. Push the tag: `git push origin <version>`.
6. Create the draft release via the GitHub API. Prepare a JSON body with `tag_name`, `name`, `draft: true`,
   `prerelease: false`, and `body` (the release notes), then POST it:
   `gh api repos/<owner>/<repo>/releases -X POST --input /tmp/opencode/release_body.json`.
7. Verify the release: confirm `tag_name`, `name`, `draft: true`, and that the tag's SHA on the remote matches
   `git rev-list -n1 <version>` locally.

## Notes

- Create the release body from the notes file with `python3 -c` or `jq` to correctly embed multi-line content; do not
  hand-escape.
- If the release `html_url` shows `untagged-...` even though `tag_name` is correct, that is a cosmetic artifact of
  having created the draft before the tag was pushed. Pushing the tag resolves it; do not recreate the release.
- Prefix the release notes heading with the version, e.g. `## v1.11.0`.
- Do not push any commit, create a branch, or open a pull request as part of this task.

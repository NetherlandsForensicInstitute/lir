---
name: refine-issue
description: Refine a GitHub issue by analyzing the codebase and proposing an improved issue description. Use when
  requested to refine, clarify, or improve a numbered issue. Do not start implementing the issue.
---

# Refine issue

Agent-resolvable issues are often terse, which limits the performance of any agent that works on them. This skill
refines an issue *before* it is resolved: it produces a proposal for an improved issue description that a maintainer
can review and apply. Use it only when explicitly requested, as a preparation step before the coding-agent workflows
described in `CONTRIBUTING.md`.

Do not implement the issue. Do not modify the issue itself (title, body, labels, or state); propose changes in a
comment instead, so a maintainer can review them. Do not assign or otherwise address other users.

## Procedure

1. Read the issue, including its comments and any linked issues and pull requests.
2. Investigate the relevant parts of the repository to understand the problem: code, documentation, tests, and the
   conventions in `AGENTS.md`.
3. Assess the issue. If it is not actionable (for example a question, a duplicate, or an issue that is already
   closed), post a short comment explaining why no refinement is needed, then stop. If it is already specific
   enough for an agent to resolve directly, post a short comment saying so and listing what makes it sufficient,
   then stop.
4. Otherwise, draft a refined version of the issue as described below.
5. Post the draft as a single comment on the issue, prefixed with: "This comment is AI-generated."

If the issue already contains earlier refinement comments, incorporate any information added since and post the
updated proposal as a new comment. If no new information has been added since the last refinement, do not post a
duplicate comment.

## Draft

Structure the refined issue as follows:

- **Summary**: one or two sentences that state the problem.
- **Scope**: what is affected, and what is explicitly out of scope.
- **Current behavior**: what happens today, with references to the code (file paths, symbols, or related issues).
- **Expected behavior**: what should happen instead.
- **Proposed resolution**: a suggested approach, if you can identify one.
- **Acceptance criteria**: how a maintainer can verify that the issue is resolved.
- **Open questions**: anything that requires a maintainer's decision; be specific.

Where relevant, also propose:

- a more specific issue title,
- labels from the repository's label set (for example `bug`, `enhancement`, `documentation`, or `refactor`),
- related issues or pull requests to link.

Keep the original issue text accessible by quoting or referencing it, and do not lose information that is not
captured in the draft. Mark anything uncertain explicitly rather than inventing details.

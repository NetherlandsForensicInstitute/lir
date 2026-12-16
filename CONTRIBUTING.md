# Contributing Guide

Thank you for your interest in contributing to this project!

This guide outlines the process for setting up the project, reporting issues, proposing features, and submitting pull requests.

## Table of Contents

1. [Setting up the project locally](#setting-up-the-project-locally)
2. [Ways to contribute](#ways-to-contribute)
3. [Using coding agents](#using-coding-agents)


## Setting up the project locally

When cloning and setting up the project for the first time, please follow these steps (once).

### Source code

Clone the repository as follows:

```shell
git clone https://github.com/NetherlandsForensicInstitute/lir.git
```

This project uses [pdm](https://pdm-project.org/en/latest/) as a dependency manager. For installation of PDM, please consult the
[PDM project website](https://pdm-project.org/en/latest/#installation). It is encouraged to use PDM when contributing to this package.

Having PDM installed, install all dependencies of the project, run the following command to install the project
dependencies and `dev` dependencies used in local development.

```shell
pdm sync -G dev
```

A `.venv` directory will be created and used by PDM by default to run the python code as defined in the PDM run scripts.

This will give you the command to launch LIR with all settings in place:

```shell
pdm run lir --help
```

### Adding new dependencies
New dependencies should be installed through `pdm add <dependency_name>`.
New development-only, i.e. "dev", dependencies should be added using `pdm add <dev_dependency_name> -G dev`.

When developing locally, the following PDM scripts can be employed:
- Run linting / formatting / static analysis: `pdm check`
- Run tests: `pdm test`
- Run all checks and tests: `pdm all`

Dependencies can be upgraded using `pdm install` which also updates the `pdm.lock` lockfile.
Please only use `pdm install` if you want/need to update the package constraints and know what you're doing, otherwise
use `pdm sync` (or `pdm sync -G dev` to include the development dependencies).

### Setting up git pre-commit hook (Optional)
To run all checks before committing, you can optionally add a git pre-commit hook which ensures all checks and balances are green
before making a new commit.

Copy the `pre-commit.example` file to the `.git/hooks` folder within this project and rename it to `pre-commit`.
Next, make sure the `pre-commit` file is executable. You can run the following shell commands in the (PyCharm) terminal
from the root of the project:

```shell
cp pre-commit.example .git/hooks/pre-commit
chmod +x .git/hooks/pre-commit
```

---

## Ways to Contribute

You can contribute in several ways:

- Reporting bugs
- Requesting new features
- Improving documentation
- Submitting code via pull requests
- Testing or reviewing existing PRs
- Donate a forensic dataset or link an existing dataset
- Share your story of using this package
- Cite this package in publications or presentations


### 1. Issues

- Check existing issues before opening a new one
- Use clear titles and detailed descriptions
- Include steps to reproduce bugs whenever possible
- If applicable, please add appropriate labels (e.g., `bug`, `enhancement`, `documentation`)
  - There are multiple project specific labels as well, e.g. `module:plotting`

### 2. Working on New Features

- Discuss large changes in an issue before starting development
- Create a dedicated branch, e.g., `feature/your-feature-name`
- Keep your code consistent with the project’s style and structure

### 3. Pull Requests

- Make sure your fork/branch is up to date with the `main` branch
- Provide a clear explanation of what the PR does and why
- Add tests if the project includes test coverage
- Ensure all existing tests pass
- Keep PRs small and focused to make reviews easier

### 4. Code Style & Conventions

- Follow the project’s established coding standards as configured in `pyproject.toml`
  - This project recommends using `pdm` as the preferred package manager, which provides access to `pdm run all`, performing the checks automatically.
- Use clear and descriptive commit messages. These form the basis of the project’s changelog and help others understand the history of changes.
- Add comments or documentation where necessary. This should be done following the `numpy` docstring style, as configured in `pyproject.toml`. You can run `pdm run lint-docs` to validate the docstring style of your code.

### 5. Documentation

Please update the documentation when adding or modifying functionality. The documentation is built from the ReStructured Text (RST) files
in the `docs/` directory using [Sphinx](https://www.sphinx-doc.org/) and published to GitHub pages. The latest version of
the documentation resides at https://netherlandsforensicinstitute.github.io/lir/.

For each Pull Request, please include any relevant updates in the `docs/*.rst` files (preferably in a separate commit). The
documentation will be rebuilt upon merging the work into the `main` branch, as part of a GitHub workflow.

The documentation can be generated locally (for inspection) as follows:
 - `pdm run generate-docs` to regenerate all documentation

The documentation will be saved to the `build/html` directory which can be inspected, by opening the `index.html` file within a browser.

Alternatively, you can also build and serve the documentation as follows:
- `pdm run serve-docs` to generate all documentation and start a local webserver (using python http.server) that serves the `build/html` directory.

Please also modify the README, wiki, or inline documentation as needed.

### 6. Releases

- Releases are handled by the maintainers
- All releases follow semantic versioning: `major.minor.patch`

### 7. Contact

- If you have any questions or suggestions, please open an issue

---

## Using coding agents

Coding agents (for example LLM-based coding assistants) can be a great help when working in this repository, but they
require the same care as any other contributor. The following principles and workflows apply when using coding agents.

When a coding agent works in this repository, point it at the `AGENTS.md` file in the repository root, which contains
the general instructions and conventions for agents working on this project.

### Basic principles

- All code should be seen, understood, and approved by two pairs of eyes, either author or reviewer (e.g. one author
  and one reviewer)
- Coding agents can assist, but they do not replace human eyes
- It should be transparent which tasks are executed by AI, e.g. by marking a pull request or a review as AI-generated,
  such as starting its description with `This pull request is AI-generated` or `This review is AI-generated`

### Workflow 1: AI-assisted code generation

1. The agent turns an issue into a draft pull request
2. The human owner of the issue works on the pull request, optionally with the help of the agent
3. When satisfied, the owner marks the pull request "ready for review"
4. A human reviews the pull request
5. Return to step 2 until all comments are resolved and the pull request is approved and ready to be merged

### Workflow 2: AI-assisted review

1. A human developer turns an issue into a pull request
2. The agent reviews the pull request
3. The author revises the pull request and/or responds to the review comments
4. A human reviews the pull request
5. Return to step 3 until all comments are resolved and the pull request is approved and ready to be merged

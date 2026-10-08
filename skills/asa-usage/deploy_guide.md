# Deploying the asa-usage Skill

This directory follows the two-layer skills-source layout:

```text
skills/asa-usage/            container — repository concept, never linked itself
├── skill/                   the skill proper — the ONLY deploy unit
│   ├── SKILL.md
│   ├── references/
│   └── CHANGELOG.md
├── meta.yaml                external metadata — never deployed, never required
└── deploy_guide.md          this file
```

Deploying means creating ONE directory symlink named `asa-usage` inside
a Claude skills directory whose target is this `skill/` subdirectory.
The link makes the skill load in sessions of the target scope; links
reflect this repository's state without copying. `meta.yaml` and this
guide stay outside the deployment by design — the skill is complete
without them.

Two scopes:

| Target | Destination | Effect |
| ------ | ----------- | ------ |
| this project | `<repo>/.claude/skills/asa-usage` | available in sessions inside this repository |
| user level | `~/.claude/skills/asa-usage` | available in every project on the machine |

## Route A — with a skills source repository (preferred)

If a skills source repository providing `skill-deploy` is available
(any checkout containing `skills/skill-deploy/skill/scripts/`), use its
guardrailed scripts instead of hand-written link commands. Both accept
an explicit `--skills-root`, which is how this repository's `skills/`
directory is checked:

```powershell
# 1. read-only external-dependency check (meta.yaml of this skill)
python <skills-repo>/skills/skill-deploy/skill/scripts/check_meta.py asa-usage --project <this-repo> --skills-root <this-repo>/skills

# 2. dry-run the link plan
python <skills-repo>/skills/skill-deploy/skill/scripts/deploy_skills.py asa-usage --project <this-repo> --skills-root <this-repo>/skills

# 3. link
python <skills-repo>/skills/skill-deploy/skill/scripts/deploy_skills.py asa-usage --project <this-repo> --skills-root <this-repo>/skills --apply
```

Replace `--project <this-repo>` with `--user` for the user-level
scope. The scripts dry-run by default, never delete real directories,
handle Windows symlink elevation (gsudo retry / guidance), and
re-run idempotently — re-running heals interrupted deploys.

## Route B — without any skills repository (bare clone)

Create the symlink by hand. The target is always the `skill/`
subdirectory, never the container:

```powershell
# Windows PowerShell (Developer Mode enabled, or an elevated shell)
New-Item -ItemType SymbolicLink -Path <this-repo>\.claude\skills\asa-usage -Target <this-repo>\skills\asa-usage\skill
```

```bash
# Linux / macOS
mkdir -p <this-repo>/.claude/skills
ln -s <this-repo>/skills/asa-usage/skill <this-repo>/.claude/skills/asa-usage
```

Rules that matter even without tooling:

- **Directory symlinks only; never a junction.** Recursive removers
  (`git worktree remove`, `git clean`) walk through a junction into the
  target and delete the repository content; a symlink is removed as
  the link itself.
- Windows symlink creation needs Developer Mode, or
  `SeCreateSymbolicLinkPrivilege`, or an elevated shell — a failure
  with WinError 1314 means the privilege is missing, not a bad path.
- A pre-existing real directory named `asa-usage` at the destination is
  a conflict: rename it aside rather than deleting it.

## Consuming `meta.yaml` by hand

`meta.yaml` declares this skill's dependencies on the world outside
itself; it is optional data for deploy time (absence declares nothing,
a malformed copy is an error to fix, not to skip).

- `requires:` — the `asa` python package, declared `home: project-env`
  because it lives in each target project's environment. The deploy
  flow therefore does not probe it; verify at the point of use inside
  the target project (an `import asa` probe under that project's
  interpreter) and install per that project's own setup when missing.
- `claude-md:` — a `scope: project` entry: content that belongs in the
  target project's CLAUDE.md. To land it, insert the `content` text
  into the project CLAUDE.md wrapped in the marker pair so later
  checks recognize it as landed:

  ```markdown
  <!-- agent-skill:asa-usage/consult-asa-usage-skill -->
  ...content...
  <!-- /agent-skill:asa-usage/consult-asa-usage-skill -->
  ```

  Judge first whether equivalent content already exists (hand-written
  rules predate markers) — satisfied beats duplicated.

## Verifying a deployment

Start a Claude session in the target scope and confirm `asa-usage`
appears in the skill list; its frontmatter `description` is the trigger
surface — requests about asa usage, module choice, or pitfalls load
it. The skill body resolves its `references/` paths relative to
itself, so it works identically from any deployment location.

# Deploying the asa-usage Skill

The skill ships with the `asa` package, inside the importable package
itself:

```text
<asa-package>/skills/          the skills root (package data)
├── SKILL-DEPLOY.md            this file
└── asa-usage/                 container — package concept, never linked itself
    ├── skill/                 the skill proper — the ONLY deploy unit
    │   ├── SKILL.md
    │   ├── references/
    │   └── CHANGELOG.md
    └── meta.yaml              external metadata — never deployed, never required
```

Find the skills root on any machine with the package installed:

```powershell
python -m asa.skills
```

It prints the absolute path of the installed skills directory and a
pointer to this guide. (Editable installs resolve to the repository
checkout; regular installs resolve to `site-packages`.)

Deploying means creating ONE directory symlink named `asa-usage` inside
a Claude skills directory whose target is the installed `skill/`
subdirectory. The link makes the skill load in sessions of the target
scope; links reflect the installed package's state without copying.
`meta.yaml` and this guide stay outside the deployment by design — the
skill is complete without them.

Two scopes:

| Target | Destination | Effect |
| ------ | ----------- | ------ |
| a project | `<project>/.claude/skills/asa-usage` | available in sessions inside that repository |
| user level | `~/.claude/skills/asa-usage` | available in every project on the machine |

## Linking by hand

The target is always the `skill/` subdirectory, never the container:

```powershell
$root = python -m asa.skills | Select-Object -First 1
# Windows PowerShell (Developer Mode enabled, or an elevated shell)
New-Item -ItemType SymbolicLink -Path <project>\.claude\skills\asa-usage -Target "$root\asa-usage\skill"
```

```bash
# Linux / macOS
root=$(python -m asa.skills | head -n 1)
mkdir -p <project>/.claude/skills
ln -s "$root/asa-usage/skill" <project>/.claude/skills/asa-usage
```

Rules that matter even without tooling:

- **Directory symlinks only; never a junction.** Recursive removers
  (`git worktree remove`, `git clean`) walk through a junction into the
  target and delete the package content; a symlink is removed as the
  link itself.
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

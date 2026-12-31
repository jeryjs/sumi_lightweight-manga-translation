# AGENTS.md — start here

This repo is **Sumi**: a self-hostable manga processing engine + server, and the home of the specs
for the **translation connector** in the owner's TachiyomiSY fork. Read in this order:

1. `docs/README.md` – map of the docs, repos/branches, glossary.
2. `docs/DECISIONS.md` – every decision with its reasoning. Do not re-litigate a decision without new
   evidence; if you have evidence, write it down and raise it with the owner.
3. `docs/ENGINE.md`, `docs/PROTOCOL.md`, `docs/TACHI-CONNECTOR.md` – the specs.
4. `docs/RESEARCH.md` – prior art and verified facts (Koharu, Yakuyomi, LemonMTL, …).
5. `docs/ROADMAP.md` – phases, gates, open questions.

## Hard rules
- **Check prior art before building anything sizeable.** This project exists because a whole pipeline
  was reinvented before discovering Koharu and Yakuyomi. Search GitHub (topic `manga-translation`,
  Mihon/Tachiyomi forks) and record findings in `docs/RESEARCH.md`. Push back on the owner when a
  decision looks like wasted effort – that is explicitly requested.
- **No technical debt.** No "temporary" hack without a removal task in `docs/ROADMAP.md`.
- **Never claim something is verified unless it was run.** Mark unverified items as such.
- Scratch work (clones, spikes, temp scripts) goes in `./.research/`, never in the repos.
- The CLI (`cli/`) is a working, published tool. Its maintainer skill is
  `.pi/skills/sumi-maintainer/SKILL.md`; refactors must keep outputs byte-identical.
- Shell quirk on this machine: commands run through an `eval` wrapper – avoid `${PIPESTATUS[..]}` and
  large heredocs; write files with the write tool. Use `rg`/`find`, never grep/find from the home dir.

- TachiyomiSY builds: `./gradlew` is broken in git-bash (JAVA_HOME has only java.exe); see the java.exe wrapper command in `docs/TACHI-CONNECTOR.md`.

- Building Koharu crates: LLVM ≥22.1.8 + NASM + run cargo inside `vcvars64.bat`; copy Koharu's Cargo.lock and its [patch.crates-io] (see RESEARCH.md P0a).

## Where research goes
- ./.research/ (gitignored): scratch - clones, venvs, model downloads, temp runs. May be wiped.
- ./.references/ (gitignored): durable agent corpus - final reports (reports/<run-id>.md), report files, evals, metrics,
  sheets worth keeping (research/<task>/...). Every research subagent writes its final report and key artifacts here.
  Not meant for humans; docs/ stays the human-facing summary.

## Visual verification rule (owner, 2026-12-30)
- Every test, benchmark and quality claim must be checked visually as well as numerically: open the actual output
  images (compressed first), confirm text is erased, translated and lettered where the numbers say so, and record what
  was seen (with the sheet/crop paths). A metric that disagrees with what the image shows is a bug in the metric or the
  run - report it, never pass it. Subagents on claude-auto and deepseek-v4.1 can read images.

## Suggestions (owner, 2026-12-30)
- While working, note any clear improvement or risk you happen to notice (don't go hunting for them). Put worthwhile
  ones in a short '## Suggestions' section of your report.

## Changelog
- `CHANGELOG.md` (repo root) covers the whole of sumi (CLI, engine, server, crates). Only the orchestrator
  edits it. Subagents never touch it; they list user-facing changes in their report and the orchestrator writes them.

## Subagent collaboration (owner, 2026-12-31)
- Every subagent brief starts with the agent's name (e.g. `U6 -`), so the owner and other agents can tell runs apart.
- When parallel subagents share anything (files, the GPU, a task or ideas), the brief names the other run's address and
  says they may talk to each other directly via `communicate`: agree who edits which file and in what order, schedule
  GPU time, share findings. Report agreed decisions in the final report.

## Working model
- The main agent is the **orchestrator**: owns the specs, splits work, reviews results, keeps docs
  current. A subagent executes tests, research, experiments and implementation on request.
- Every finished task updates the relevant doc (decision, fact, or roadmap status) in the same commit.

## Owner
Jery (jeryjs). Prefers concise bullets he can ask to expand; deep technical detail welcome; hates
wasted effort and hidden debt.

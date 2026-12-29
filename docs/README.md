# Sumi docs

| File | What |
|---|---|
| `DECISIONS.md` | Decision log (what, why, rejected alternatives). Source of truth. |
| `ENGINE.md` | Sumi engine + `sumi-server` (Rust). |
| `PROTOCOL.md` | Sumi protocol v1 (HTTP + SSE) between clients and server. |
| `TACHI-CONNECTOR.md` | The `:translation` module + Sumi connection in the TachiyomiSY fork. |
| `RESEARCH.md` | Prior art and verified facts, with dates and commits. |
| `ROADMAP.md` | Phases, gates, open questions. |

## Repos and branches
| Repo | Path | Branch | Merges into |
|---|---|---|---|
| Sumi (this) | `Y:/All-Projects/sumi_manga-translate` (github `jeryjs/sumi_lightweight-manga-translation`) | `feat/sumi-engine` | `main` |
| TachiyomiSY fork | `Y:/AndroidStudioProjects/TachiyomiSY` (github `jeryjs/TachiyomiSY-with-discord-RPC`, upstream `jobobby04/TachiyomiSY`) | `sumi-translation` (off the fork's `master`) | `master` via PR |

All work, including the Tachi side, is driven from this folder. Discussing the Tachi fork openly in
these docs is fine; the owner cleans up at the end, once the integration works to his satisfaction.

## Layout of this repo
- `cli/` – the original Sumi CLI/TUI (crate `manga-translate`, bin+lib `sumi`). Kept as the "lighter
  pipeline" whose unique strength is painted-SFX. Root is a Cargo workspace; `target/` and `.cargo/`
  stay at the root. `cli/docs/` holds the CLI's own baseline/bench reports.
- `crates/` – shared model-free crates used by the CLI and the engine: `sumi-letter` (bubble lettering),
  `sumi-sfx` (painted-SFX lexicon + lettering), `sumi-text` (reading order, detection labels, prompts),
  `sumi-koharu` (vendored Koharu pure files, synced by `scripts/sync-koharu.py`, D21).
- `docs/` – these specs.
- Planned: `engine/` (engine crate), `server/` (sumi-server bin), `protocol/` (schema + test vectors).
  Names are provisional until P1.

## Glossary
- **Sumi** – the engine + server (a backend). Not the Tachi module name.
- **Translation connector / `:translation`** – the Gradle module in TachiyomiSY. Backend-agnostic;
  Sumi is its first backend. Name chosen for lack of a better one; it also covers editing/inpainting.
- **Stage** – detect, ocr, mask, inpaint, translate, letter, sfx.
- **Stream mode** (`stream:true`) – live progressive results in the reader. **One-shot**
  (`stream:false`) – final image only; used for background work.
- **Plate** – the page with source text removed.
- **Source** – a Tachiyomi source/extension (e.g. ExHentai), identified by source id.

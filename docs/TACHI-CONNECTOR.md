# Translation connector in TachiyomiSY (draft)

Repo `Y:/AndroidStudioProjects/TachiyomiSY`, branch `feat/sumi`. Facts verified 2026-12-28.

## Module
- New Gradle module `:translation`: backend interface, Sumi client (OkHttp + SSE), protocol models,
  cache/storage, queue (WorkManager, like downloads), stream overlay, settings screens, blacklist.

## Hooks into upstream files (tiny, marked `// Sumi -->`)
| File | Hook |
|---|---|
| `data/connections/ConnectionsManager.kt` (21 lines) | add `SUMI` id + service (Discord is `201L`) |
| `presentation/more/settings/screen/SettingsConnectionsScreen.kt` | Sumi `ConnectionsPreference` → Sumi settings screen (Discord pattern) |
| `ui/reader/loader/ChapterLoader.kt` `getPageLoader` (~102) | wrap the chosen loader when enabled |
| `viewer/pager/PagerPageHolder.kt` `setImage` (~170), `viewer/webtoon/WebtoonPageHolder.kt` `setImage` (~184) | attach stream overlay |
| `data/download/Downloader.kt` (`DOWNLOADED` ~452/530) | enqueue background translation |
| `data/download/DownloadManager.kt` | delete translation with chapter |
| `presentation/manga/components/ChapterDownloadIndicator.kt` | swipe mode switch + a11y actions (D11) |
| Reader menu | translate page/chapter, show original |

## Sumi connection settings
- Endpoint URL, token, test connection.
- Languages, profile, stage flags, debug overlays (show boxes).
- Stream in reader (on); translate after download (off).
- Compression shared by upload + download (D9): WebP/JPEG/Auto, quality 80, accuracy note.
- Server-fetch opt-in privacy switch + per-source blacklist view (D8).
- After translating: keep/delete original (D10). Only on Wi-Fi (`connected_to_wifi`).

## Codebase facts
- `ConnectionsService` stores username/password/token prefs; `ConnectionsPreferences` holds Discord
  prefs by key. DI: Metro (`@Inject @SingleIn(AppScope::class)`) plus Injekt.
- `PageLoader` (46 lines): `getPages`, `loadPage`, `retryPage`, `recycle`. `Page.State` has no
  translation state → overlay state lives in `:translation`.
- `HttpSource.getImage(page)` / `imageRequest(page)` / `headers` provide server-fetch inputs.
- ExHentai: `app/src/main/java/eu/kanade/tachiyomi/source/online/all/EHentai.kt`.
- No ExtensionManager.kt in this fork. Strings: moko, `i18n*/src/commonMain/moko-resources/base/strings.xml`.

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

## Test device (state this in EVERY device brief)
- Gate phone "M52" = 192.168.137.176:5555, UN1CA custom ROM (reports SM-S901E), ROOTED: adb shell su -c is allowed
  for inspection (SAF storage, logs, job state). Debug app only (eu.kanade.tachiyomi.sy.debug); never touch the owner's main app.
- PC server bound to 192.168.137.1:5031 (token from DATA_DIR/token); firewall allows the server port from 192.168.137.0/24. Never use adb reverse.

## Sumi connection settings
- Lesson (P3b): LAN/loopback endpoints bypass the system proxy (Proxy.NO_PROXY); /v1/info calls run off the main thread.
- SY's Injekt only resolves types listed in `MetroInjektRegistrar` – new injectables need a binding there (`// Sumi -->`).
- One small upstream hook: `TextPreference.icon` exposed in Preference.kt (`// Sumi -->`).
- Endpoint URL, token, test connection.
- Languages, profile, stage flags, debug overlays (show boxes).
- Stream in reader (on); translate after download (off).
- Compression shared by upload + download (D9): WebP/JPEG/Auto, quality 80, accuracy note.
- Server-fetch opt-in privacy switch + per-source blacklist view (D8).
- After translating: keep/delete original (D10). Only on Wi-Fi (`connected_to_wifi`).

## P0c recon results (2026-12-28, feat/sumi @ eacf861f10)
### Build
- Baseline green: `:app:assembleDebug` 1m42s incremental; universal APK 154 MB in `app/build/outputs/apk/debug/`.
  No flavors; build types debug/release/foss/benchmark; applicationId `eu.kanade.tachiyomi.sy.debug`.
- **Quirk:** `./gradlew` in git-bash fails (`JAVA_HOME=Z:/Applications/Android/jbr` has only `java.exe`). Use
  `"Z:/Applications/Android/jbr/bin/java.exe" -Xmx4g -classpath gradle/wrapper/gradle-wrapper.jar org.gradle.wrapper.GradleWrapperMain <task> --console=plain`.
### Module wiring (no cycle: :app → :translation)
- `settings.gradle.kts`: add `include(":translation")` after l.58; `app/build.gradle.kts`: `implementation(projects.translation)` after l.191. Both in `// Sumi -->` markers.
- Plugins: `mihonx.plugins.android.library`, `mihonx.plugins.compose`, `mihonx.plugins.spotless`, `kotlin.serialization`, `metro`. Namespace `eu.kanade.tachiyomi.translation`.
- Deps allowed: `:core:common`, `:source-api`, `:domain`, `:i18n`, `:i18n-sy` (strings via `SYMR`), optional `:presentation-core`; okhttp/coroutines/serialization bundles, work, compose, metro, moko.
- **Must not import :app types** (ConnectionsService, PageLoader, ReaderPage, ReaderPageImageView, Downloader/Download*, AppGraph). :translation exposes APIs; :app supplies adapters in tiny hooks.
- DI: Metro `@Inject @SingleIn(AppScope::class)` classes in :translation resolve automatically. Workers need graph access: either keep the worker in :app (like DownloadWorker) or add a `TranslationGraph` interface that `AppGraph` (l.95) extends. Untested.
- Sumi does **not** reuse `ConnectionsService` (tracker-login base); the Connections screen only links to the Sumi settings screen.
### Reader
- Viewers: pager (`PagerPageHolder` extends `ReaderPageImageView`), webtoon (`WebtoonPageHolder` with `WebtoonStripImageView`), and **`WebGpuViewer`** behind `highQualityRenderer` (default off) → gate/disable translation there at first.
- One-shot swap: replace `page.stream` bytes before `process()` in `PagerPageHolder.setImage` (~177) / `WebtoonPageHolder.setImage` (~184). Pager may merge two pages (`extraPage`, `mergePages`, `splitInHalf`) → translate per source page, then let existing merge logic run. Or re-`setImage` SSIV with `ImageViewState` to keep zoom.
- Animated pages (PhotoView + Coil) → unsupported, skip.
- Live overlay: add a non-touch `TranslationOverlayView` child to the `ReaderPageImageView` FrameLayout above `pageView`; lifecycle independent of `prepare*` early returns; clear in `recycle()`.
  - Pager mapping: SSIV `sourceToViewCoord`, `getScale`, `getCenter`, `setOnStateChangedListener` (verified in jar). Account for `cropBorders` and rotation.
  - Webtoon mapping: pure scale `view = src * width / imageWidth`; recycler zoom scales children automatically. Needs image dims (expose getter or take from protocol).
### Downloads → translation storage
- Downloads: `<base>/downloads/<source>/<manga>/<chapter>` (folder or CBZ, CBZ default, optionally encrypted).
- **Translations live in `<base>/translations/<chapterId>/<pageIndex>.*`** keyed by ids (survive renames, CBZ-agnostic). Add `StorageManager.getTranslationsDirectory()`.
- Delete hooks: `DownloadManager.deleteChapters` (296), `deleteManga` (334), `cleanupChapters` (367); pending deleter funnels through deleteChapters. Skip when "delete original" removes only source pages.
- Queue mirror: StateFlow queue + prefs-persisted store + foreground `CoroutineWorker` (pattern: `DownloadWorker`, `DownloadStore` "active_downloads").
### ExHentai (server-fetch input)
- Image fetch = `GET page.imageUrl` with `User-Agent` (default UA) + `Cookie: cookiesHeader()` (ipb_member_id, ipb_pass_hash, igneous, sk, s, hath_perks, sp, sl=dm_2, nw=1); no Referer, **no descrambling**. Image URL is resolved by the phone via `getImageUrl` (parses `#img`; 509.gif = quota).
- Phone sends resolved imageUrl + headers map. Risks to test: igneous IP-binding, per-IP/account 509 quota from the server IP.
- Precedent in SY: `exh/util/DataSaver.kt` already hands image URLs to external servers (wsrv.nl, Bandwidth Hero) with per-source exclusion – same shape as server-fetch.
- EH pacing: `HttpPageLoader` uses 2 parallel loads, 10 pages ahead for EH – the translator must respect it.
### Chapter button (D11 – revised: no swipe; state-driven icon + menu actions, see DECISIONS.md)
- Leave `ChapterDownloadIndicator.kt` untouched. :translation provides a wrapper composable taking the app's download indicator as a slot; it reads the global mode, renders download or translate indicator, adds `detectHorizontalDragGestures` + `semantics { customActions }`. Only two call sites change: `MangaChapterListItem.kt:184`, `UpdatesUiItem.kt:339`.

## Codebase facts
- `ConnectionsService` stores username/password/token prefs; `ConnectionsPreferences` holds Discord
  prefs by key. DI: Metro (`@Inject @SingleIn(AppScope::class)`) plus Injekt.
- `PageLoader` (46 lines): `getPages`, `loadPage`, `retryPage`, `recycle`. `Page.State` has no
  translation state → overlay state lives in `:translation`.
- `HttpSource.getImage(page)` / `imageRequest(page)` / `headers` provide server-fetch inputs.
- ExHentai: `app/src/main/java/eu/kanade/tachiyomi/source/online/all/EHentai.kt`.
- No ExtensionManager.kt in this fork. Strings: moko, `i18n*/src/commonMain/moko-resources/base/strings.xml`.

## Test device notes (T4, 2027-01-01)
- M52 storage root is the SD card: /mnt/media_rw/5C4C-94AF/TachiyomiSY; `<Source>.translation` dirs sit under downloads/.
- When the PC hotspot is off, the phone reaches the PC over Tailscale (PC 100.64.1.101, phone 100.64.1.102).
- Wi-Fi-only rule for the translation worker: Wi-Fi or Ethernet transport, metered and VPN allowed (API 28+;
  API 26-27 keep UNMETERED).
- The M52 is PIN-locked (ask the owner; never store the PIN). screenrecord fails (err -38). busybox pgrep has no -f.
- Pager overlay takes the crop origin from SSIV viewToFileRect via the PagerPageHolder pagerShownAsIs hook; webtoon strips are never cropped. After a 45 s SSE read timeout the client long-polls GET /v1/jobs/{id}?wait=30.
- M52 auto-rotates (uiautomator coords may be landscape); `su -c` with a `|` breaks over adb; a copied sumi.exe needs runtime/, assets/ and [paths].models.

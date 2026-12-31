<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jeryjs/sumi_lightweight-manga-translation/feat/sumi-engine/assets/icon-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/jeryjs/sumi_lightweight-manga-translation/feat/sumi-engine/assets/icon-light.png">
  <img alt="Project Logo" src="https://raw.githubusercontent.com/jeryjs/sumi_lightweight-manga-translation/feat/sumi-engine/assets/icon-light.png" width="160">
</picture>

## Phone translation (TachiyomiSY)

Sumi translates manga pages on your own PC; the TachiyomiSY translation connector shows the result
in the reader. Self-hosted: nothing goes to an online service unless you configure one.

1. On the PC: build or download `sumi`, run `sumi download-models` once, then `sumi serve`.
   It prints the server address, the token and a pairing QR code (if the QR is not legible, it
   prints the path of a PNG of the same code).
2. Put the phone on the same Wi-Fi as the PC. Allow `sumi` through the PC firewall (port 5031) if
   Windows asks.
3. In TachiyomiSY: Settings -> Connections -> Translation. Turn translation on, tap the scan icon in
   Server address and scan the QR. The address and token are filled in and the connection is tested.
   You can also type both by hand.

Technical options (compression, streaming, context depth, server details) are under
"Advanced settings" on the same screen.

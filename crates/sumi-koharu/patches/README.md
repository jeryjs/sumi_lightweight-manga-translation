# patches

`koharu.patch` holds the mechanical changes applied to the pristine Koharu
files in `../upstream/` before they are compiled from `../src/`:

- module paths: `use koharu_leptonica::` -> `use crate::koharu_leptonica::`,
  leptonica's `use crate::` -> `use super::`, `use koharu_scene::Rect;` ->
  `use crate::Rect;` (our minimal `Rect` glue)
- visibility: `pub(super)` -> `pub` on the inpaint API that Sumi calls from
  outside Koharu's module tree

The patch applies with `git apply -p1` to a tree rooted at the Koharu paths
(e.g. `koharu-ml/src/...`). `scripts/sync-koharu.py` verifies it applies
before touching the repo and fails loudly otherwise.

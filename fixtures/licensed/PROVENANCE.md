# Provenance of the licensed stock photos

These four photos are the public real-photo fixtures for the EditProof challenge set. Three were downloaded from
Unsplash with their original file names (`<photographer>-<photo-id>-unsplash.jpg`); the photo ID in the name is the
last part of the photo page URL. The fourth has a CDN-style name that does not identify a photo page; its source is
**not confirmed** (see below). Nothing here has been guessed: every field marked TODO is unknown.

Downloaded: 2026-12-13 (all four). Licence for the three Unsplash photos: the Unsplash License
(<https://unsplash.com/license>), as shown on each photo page when checked on 2026-12-13 ("Free to use under the
Unsplash License"). The licence permits use without attribution; credit is given here anyway.

| File | Photographer | Photo page | Licence | Confirmed |
| --- | --- | --- | --- | --- |
| `irene-kredenets-tcVH_BwHtrc-unsplash.jpg` | Irene Kredenets (@ikredenets) | <https://unsplash.com/photos/tcVH_BwHtrc> | Unsplash License | Page fetched 2026-12-13: photographer, licence, title "Brown leather handbag on white surface", published 2020-08-27 |
| `kimia-kazemi-dfBa1wgTqKc-unsplash.jpg` | kimia kazemi (@kimick) | <https://unsplash.com/photos/dfBa1wgTqKc> | Unsplash License | Page fetched 2026-12-13: photographer, licence, title "A black leather duffel bag rests against a white wall", published 2025-09-22 |
| `wiser-by-the-mile-SwWCo1k92M4-unsplash.jpg` | Wiser by the Mile (@wiserbythemile) | <https://unsplash.com/photos/SwWCo1k92M4> | Unsplash License | Page fetched 2026-12-13: photographer, licence, title "red leather backpack on white wall", published 2021-06-01 |
| `photo-1657603738389-951c374b740c.avif` | TODO: confirm | TODO: confirm | TODO: confirm (presumably Unsplash: the name is an `images.unsplash.com/photo-...` CDN id, but that id does not give a photo page and no page was found) | **No.** The file carries no author or licence metadata (only an ICC colour profile) |

If the fourth photo's source and licence cannot be confirmed before the repository is made public, remove it, its mask
and its derived fixtures (`eval/fixtures/licensed/licensed_photo-1657603738389-951c374b740c__*` and
`.../sources/licensed_photo-1657603738389-951c374b740c`).

## What is in each photo

| File | Original size | Content | Visible logo or text |
| --- | --- | --- | --- |
| `irene-kredenets-...jpg` | 3017×3780 | Brown woven-leather bag with a gold chain strap, plain light-grey background | None |
| `kimia-kazemi-...jpg` | 3456×4608 | Black soft round leather bag leaning on a white wall, hard cast shadow on the right | None (small metal rings and a zip) |
| `photo-1657603738389-...avif` | 1170×780 | Tan leather crossbody bag with its strap lying in front, grey studio background (AVIF, ICC-tagged) | None |
| `wiser-by-the-mile-...jpg` | 4912×7360 | Burgundy leather backpack on a lilac background | A faint embossed shield-shaped emblem on the front panel (a debossed mark, no letters); it lies inside the product mask |

## What is derived from them

- **Working copies.** The project rejects images over 4096 px, so the fixture generator (`eval/make_fixtures.py`)
  downscales each photo to a 1200 px long side (Pillow LANCZOS; the AVIF is already smaller and is used as is). The
  fixtures, masks and results all refer to these working copies, not the originals; resizing is outside the verifier's
  guarantee (no scaling in the MVP).
- **Masks** (`<file stem>_mask.png`, 255 = product): approximate masks made with the generic threshold tool
  `eval/make_real_masks.py` (no ML model), with `--max-side 1200` and per-photo settings:
  - irene: `--mode distance --threshold 75 --fill-holes --keep-largest`
  - kimia: `--mode dark --threshold 60 --close 50 --fill-holes --open 60 --keep-largest`
  - avif: `--mode chroma --threshold 45 --dark-below 70 --fill-holes --keep-largest`
  - wiser: `--mode distance --threshold 55 --open 6 --fill-holes --keep-largest`

  They are declared inputs to the verifier, not a segmentation benchmark. Each was checked by eye on an outline
  overlay. Known imperfections: kimia's mask includes a strip of the cast shadow on the right and its outline is
  smoothed, so a part of the top fold may be clipped; wiser's mask includes a thin sliver of floor shadow under the
  bag; irene's chain-link gaps are filled (the links lie in front of the bag body); the avif's buckle and clips are
  only partly inside the mask.
- **Fixtures** (`eval/fixtures/licensed/`): damaged and valid edit candidates generated from the working copies by
  `eval/make_fixtures.py`. Labels are in `eval/labels/expected.json` under the `licensed` key. Recipes that need a
  thin attached strap (erased, faded, omitted-from-mask) were generated only for the two photos where the zone
  analysis finds a thin strap or chain (irene, avif); kimia and wiser get the general recipes only.

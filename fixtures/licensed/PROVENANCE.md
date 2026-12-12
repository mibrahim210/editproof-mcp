# Provenance of the licensed stock photos

These four photos are the public real-photo fixtures for the EditProof challenge set. All four were downloaded from
Unsplash on 2026-12-13 with their original file names (`<photographer>-<photo-id>-unsplash.jpg`); the photo ID in the
name is the last part of the photo page URL. Each photo page was fetched on 2026-12-13 and shows "Free to use under
the Unsplash License" (<https://unsplash.com/license>). That licence permits use without attribution; credit is given
here anyway. Nothing here has been guessed.

| File | Photographer | Photo page | Licence | Confirmed on the page (2026-12-13) |
| --- | --- | --- | --- | --- |
| `irene-kredenets-tcVH_BwHtrc-unsplash.jpg` | Irene Kredenets (@ikredenets) | <https://unsplash.com/photos/tcVH_BwHtrc> | Unsplash License | photographer, licence, title "Brown leather handbag on white surface", published 2020-08-27 |
| `kimia-kazemi-dfBa1wgTqKc-unsplash.jpg` | kimia kazemi (@kimick) | <https://unsplash.com/photos/dfBa1wgTqKc> | Unsplash License | photographer, licence, title "A black leather duffel bag rests against a white wall", published 2025-09-22 |
| `wiser-by-the-mile-SwWCo1k92M4-unsplash.jpg` | Wiser by the Mile (@wiserbythemile) | <https://unsplash.com/photos/SwWCo1k92M4> | Unsplash License | photographer, licence, title "red leather backpack on white wall", published 2021-06-01 |
| `fashion-needles-8mm_11iGqI8-unsplash.jpg` | Fashion Needles (@fashionneedles) | <https://unsplash.com/photos/8mm_11iGqI8> | Unsplash License | photographer, licence, title "A red and blue handbag sits on a flat surface", published 2025-07-03 |

## What is in each photo

| File | Original size | Content | Visible logo or text |
| --- | --- | --- | --- |
| `irene-kredenets-...jpg` | 3017×3780 | Brown woven-leather bag with a gold chain strap, plain light-grey background | None |
| `kimia-kazemi-...jpg` | 3456×4608 | Black soft round leather bag leaning on a white wall, hard cast shadow on the right | None (small metal rings and a zip) |
| `wiser-by-the-mile-...jpg` | 4912×7360 | Burgundy leather backpack on a lilac background | A faint embossed shield-shaped emblem on the front panel (a debossed mark, no letters); it lies inside the product mask |
| `fashion-needles-...jpg` | 4000×4000 | Red and navy leather top-handle handbag with a gold clasp, lilac-grey studio background | **Yes: a third-party brand name ("MICHAEL KORS") is legible on the gold clasp**, inside the product mask. The photo page's own tags include "branded". Decide before publishing whether to keep this photo |

## Use the working copies, not the originals

The verifier rejects images with a side over 4096 px (it never resizes them), and two of the four originals exceed
that on the long side (kimia 4608 px, wiser 7360 px); irene (3780 px) and fashion (4000 px) are just under it.
**For the demo and any agent run, use the 1200 px working copies in [`working/`](working/), for all four photos,
not the original downloads:**

| Working copy (PNG, sRGB, long side 1200 px) | Size |
| --- | --- |
| `working/irene-kredenets-tcVH_BwHtrc-unsplash.png` | 958×1200 |
| `working/kimia-kazemi-dfBa1wgTqKc-unsplash.png` | 900×1200 |
| `working/wiser-by-the-mile-SwWCo1k92M4-unsplash.png` | 801×1200 |
| `working/fashion-needles-8mm_11iGqI8-unsplash.png` | 1200×1200 |

They are written by `eval/make_fixtures.py` (EXIF orientation applied, ICC converted to sRGB if tagged, Pillow LANCZOS
downscale to a 1200 px long side), have exactly the same pixels as `eval/fixtures/licensed/sources/*/source.png` (checked), and
are tracked in git. The masks, fixtures and results all refer to these working copies. Downscaling is a separate step
outside the verifier's guarantee (no scaling in the MVP); the originals are kept for provenance only.

## What else is derived from the photos

- **Masks** (`<original file stem>_mask.png`, 255 = product, at working-copy size): approximate masks made with the
  generic threshold tool `eval/make_real_masks.py` (no ML model), run with `--max-side 1200` and per-photo settings:
  - irene: `--mode distance --threshold 75 --fill-holes --keep-largest`
  - kimia: `--mode dark --threshold 60 --close 50 --fill-holes --open 60 --keep-largest`
  - wiser: `--mode distance --threshold 55 --open 6 --fill-holes --keep-largest`
  - fashion: `--mode chroma --threshold 70 --dark-below 70 --fill-holes --keep-largest`

  They are declared inputs to the verifier, not a segmentation benchmark. Each was checked by eye on an outline
  overlay. Known imperfections: kimia's mask includes a strip of the cast shadow on the right and its outline is
  smoothed, so a part of the top fold may be clipped; wiser's mask includes a thin sliver of floor shadow under the
  bag; irene's chain-link gaps are filled (the links lie in front of the bag body); the fashion mask follows the
  bag closely, with the gold feet at the bottom corners included.
- **Fixtures** (`eval/fixtures/licensed/`): damaged and valid edit candidates generated from the working copies by
  `eval/make_fixtures.py`. Labels are in `eval/labels/expected.json` under the `licensed` key. At a 1200 px working
  size the realised radii are r_core 2 and r_band 3, so only structures about 4 px wide or narrower count as thin.
  The thin-strap recipes (erased, faded, omitted-from-mask) therefore apply only to irene's gold chain. The handles
  and straps on the other photos (about 15 px wide or more) lie inside the exact-equality core and are not thin
  regions; those photos get the general recipes. The thin-strap cases are covered by irene and the synthetic set.

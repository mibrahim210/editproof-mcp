# Provenance of the licensed stock photos

These four photos are the public real-photo fixtures for the EditProof challenge set. All source, photographer,
page-URL and licence fields below are **TODO: confirm**: the files are named `bag1`–`bag4`, so none of them can be
traced to a site, photographer or photo page from the file name, and the files carry no EXIF/XMP author or licence
metadata (only an ICC colour profile). Nothing below has been guessed.

| File | Site | Photographer | Photo page URL | Licence | Date downloaded | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `bag1.jpg` | TODO: confirm (Unsplash or Pexels) | TODO: confirm | TODO: confirm | TODO: confirm (Unsplash Licence or Pexels Licence) | 2026-12-11 (file timestamp 21:29; TODO: confirm) | No visible logo or brand text. Black structured handbag with two attached top handles and a side strap ring. Flat yellow-green studio background. 1171×781. |
| `bag2.jpg` | TODO: confirm | TODO: confirm | TODO: confirm | TODO: confirm | 2026-12-11 (21:29; TODO: confirm) | No visible logo or brand text (silver clasp only). Yellow crocodile-pattern bag with one attached top handle. Light grey-blue background with a soft floor shadow. 1074×805. |
| `bag3.jpg` | TODO: confirm | TODO: confirm | TODO: confirm | TODO: confirm | 2026-12-11 (21:29; TODO: confirm) | No visible logo or brand text. Dark grey tote with two attached handles and a detached shoulder strap lying on the pedestal. Peach gradient background with dried grasses and paper props (not in the mask). 711×1005. |
| `bag4.jpg` | TODO: confirm | TODO: confirm | TODO: confirm | TODO: confirm | 2026-12-11 (21:33; TODO: confirm) | No visible logo or brand text; embroidered grapes and hummingbird are decoration, not a mark. Brown woven tote with one wide attached handle. Cream background. 760×959. |

## Format note

All four files are AVIF images (`ftypavif` header) saved with a `.jpg` extension. Pillow decodes them and the project's
canonicalisation handles them, but the extension is misleading. The fixtures use PNG copies of the decoded,
sRGB-converted pixels, not these files.

## What is derived from them

- `bagN_mask.png`: approximate product masks made by colour-distance / darkness thresholding
  (`eval/make_licensed_masks.py`; no ML model). They are declared inputs to the verifier, not a segmentation benchmark.
  Known imperfections: small gaps along bag2's flap-lining edge, a few dried-flower specks next to bag3, a sliver of floor
  shadow under bag4.
- `eval/fixtures/licensed/`: damaged and valid edit candidates generated from the photos by `eval/make_fixtures.py`.
  Labels are in `eval/labels/expected.json` under the `licensed` key.
- At these resolutions (short side 711–805 px) the realised radii are r_core 2 and r_band 3, so the handles (about
  20 px wide) lie inside the exact-equality core and are not thin regions; only small junction slivers are. The
  strap-erasure and strap-fade fixtures on these photos therefore act on small regions. The thin-strap cases are covered
  by the synthetic set.

## Before this repository is made public

Fill in every TODO above from the original download pages, attach the licence text or link per file, and add any
attribution the licence requests. If a photo's licence cannot be confirmed, remove it and its derived fixtures.

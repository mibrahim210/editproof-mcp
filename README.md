# EditProof

**EditProof** is an MCP server that lets any image-editing agent prove its edit left a product photo's declared core pixels untouched.

An agent proposes an edit (background replacement, integer translation, crop, or padding; no scaling). EditProof partitions the product into a protected **Core**, an **Edge Band**, and the **Background**, verifies the exported PNG deterministically, and returns **Pass / Review / Reject** with per-check evidence. Ambiguous boundaries and faded thin structures go to a person for review, and only a passed, hash-bound artifact can be approved and exported.

> All code in this repository was written from scratch during Agent Stack 48 (11–13 Dec 2026).

---

## How it works

1. **Canonical decode:** Decodes opaque still images with Pillow (EXIF orientation applied once, converted to 8-bit sRGB RGB). Transparency, animation, 16-bit inputs, and images over 4096 px are rejected rather than silently flattened or resized.
2. **Three-zone contract:** From a declared product mask $M$, Euclidean distance transforms compute Core $C = \text{erode}(M, r_{\text{core}})$, Dilated mask $D = \text{dilate}(M, r_{\text{band}})$, Edge Band $D \setminus C$, Background $\neg D$, and thin regions $T = M \setminus \text{opening}(M, r_{\text{core}})$.
3. **Independent verification:** Re-decodes the actual exported PNG and checks:
   - **Core $C$:** exact pixel equality (integer translation only, no resampling).
   - **Edge Band $D \setminus C$:** independent `uint32` integer compositing recomputation **plus** thin-structure and opacity checks (catches erased or faded straps that recomputation alone misses).
   - **Background $\neg D$:** exact match to the requested target colour.
   - **Geometry & format:** $D$ stays fully inside the output canvas; PNG only.
4. **Hash-bound approval & tamper check:** Approval is refused unless the verdict is `Pass` and the file on disk still matches its verified canonical SHA-256. `verify_artifact` re-decodes any presented PNG and returns `Match` or `STALE_ARTIFACT`.

---

## Claim limits

1. **Exact equality covers the declared core only.** The edge band is recomputed and checked, not proven.
2. **The guarantee is only as good as the mask:** if segmentation misses a strap, that strap was never protected. Thin-structure disclosure and the `Review` path exist for this reason.
3. **No scaling in the MVP.** Translation, crop, and pad are integer-only, with no resampling. Marketplace rules that require the product to fill the frame usually need scaling: verify at source resolution, then treat resizing as a separate, declared step outside the guarantee.
4. **A hash proves the file hasn't changed since approval.** It is not a claim of authenticity or legal certification.

---

## Quick start

### Requirements
- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)

```bash
uv sync --frozen
```

### Run over stdio (local MCP clients)

```bash
uv run --frozen editproof --transport stdio
```

Example MCP client configuration (e.g. Claude Desktop, Cursor, Gemini CLI):

```json
{
  "mcpServers": {
    "editproof": {
      "command": "uv",
      "args": ["run", "--frozen", "--directory", "/path/to/editproof-mcp", "editproof", "--transport", "stdio"]
    }
  }
}
```

### Run over streamable HTTP + web view

```bash
PUBLIC_HOST=127.0.0.1 PORT=8000 uv run --frozen editproof --transport http --host 127.0.0.1 --port 8000
```

- Streamable HTTP MCP endpoint: `http://127.0.0.1:8000/mcp` (stateless HTTP; local `path` image inputs are disabled on HTTP — use HTTPS `url` or `base64`).
- Reviewer web view (before/after slider, zone overlay, aligned diff, approve button): `http://127.0.0.1:8000/?workspace=default`.
- Read-only artifacts: `GET /artifacts/{id}.png`.

### Run the demo agents

```bash
# Deliberate failure-injection demo (crop through strap, faded strap vs recomputation baseline, post-approval tamper)
uv run --frozen python agent/demo_attacks.py --transport stdio

# Reference scripted client
uv run --frozen python agent/demo_agent.py --image path/to/product.png --transport stdio

# Real Gemini LLM agent (install google-genai into the active venv, then run with --no-sync and GEMINI_API_KEY)
uv pip install google-genai
GEMINI_API_KEY=... uv run --no-sync python agent/gemini_agent.py --image path/to/product.png --transport stdio
```

---

## MCP tool surface

Tools exchange opaque IDs (`img_…`, `msk_…`, `zon_…`, `cand_…`, `ver_…`, `appr_…`) and `/artifacts/{id}.png` URLs rather than large base64 payloads in tool outputs.

| Tool | Purpose |
| --- | --- |
| `register_image` | Decode and canonicalise an opaque still image (`path` on stdio, or HTTPS `url` / `base64`). |
| `segment_product` | Run CPU `u2netp` (Apache-2.0, SHA-256 verified) or register an agent-supplied mask. |
| `declare_zones` | Compute Core $C$, Band $D \setminus C$, Background, realised radii, thin regions, and mask-risk findings. |
| `compose_candidate` | Reference integer compositor (agents may supply their own edits instead). |
| `verify_candidate` | Independently verify an internal or external candidate PNG (`Pass` / `Review` / `Reject`). |
| `approve` | Bind a reviewer approval to the verified output SHA-256 (refused unless `Pass`). |
| `export_report` | Export a JSON or Markdown audit report with all hashes, widths, findings, and attempt history. |
| `verify_artifact` | Re-decode a presented PNG and check it against an approval record (`Match` or `STALE_ARTIFACT`). |

---

## Challenge-set results

Evaluated at frozen `CONFIG_VERSION=1.0.0` (commit `cd869c3`; full breakdown in [`eval/results/results.md`](eval/results/results.md) and [`eval/results/results.json`](eval/results/results.json)). Synthetic and scripted damage fixtures measure detection ability on declared masks, not real-world failure frequency.

### Synthetic split (37 fixtures; 37/37 exact label match)

| Tier / System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **Core — EditProof (full)** | 9/9 | 0/9 | 0/9 | 9/9 | 0/9 | 0/9 |
| Core — Recomputation-only | 8/9 | 0/9 | 1/9 | 9/9 | 0/9 | 0/9 |
| Core — Naive pixel diff | 9/9 | 0/9 | 0/9 | 0/9 | 0/9 | 9/9 |
| **Edge — EditProof (full)** | 8/16 | 6/16 | 2/16 *(2 designed gaps)* | 3/3 | 0/3 | 0/3 |
| Edge — Recomputation-only | 4/16 | 0/16 | 12/16 *(2 designed gaps)* | 3/3 | 0/3 | 0/3 |
| Edge — Naive pixel diff | 16/16 | 0/16 | 0/16 | 0/3 | 0/3 | 3/3 |

### Licensed photos split (37 fixtures across 3 Unsplash photos; 37/37 exact label match)

| Tier / System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **Core — EditProof (full)** | 16/16 | 0/16 | 0/16 | 9/9 | 0/9 | 0/9 |
| Core — Recomputation-only | 16/16 | 0/16 | 0/16 | 9/9 | 0/9 | 0/9 |
| Core — Naive pixel diff | 16/16 | 0/16 | 0/16 | 0/9 | 0/9 | 9/9 |
| **Edge — EditProof (full)** | 4/9 | 4/9 | 1/9 *(1 designed gap)* | 3/3 | 0/3 | 0/3 |
| Edge — Recomputation-only | 3/9 | 0/9 | 6/9 *(1 designed gap)* | 3/3 | 0/3 | 0/3 |
| Edge — Naive pixel diff | 9/9 | 0/9 | 0/9 | 0/3 | 0/3 | 3/3 |

*The designed-gap misses (`m_omits_strap`, and `e_strap_faded_below_threshold` on synthetic) are intentional claim-limit tests: an unmasked strap cannot be protected, and a fade below the configured Review threshold passes by design.*

---

## Security & retention notes

- Workspace scoping (`workspace_id` / `?workspace=`) and 128-bit capability artifact URLs provide **demo-grade separation, not authentication**.
- Uploaded artifacts are retained for at most 24 hours (or deleted after the session).
- URL fetching on `register_image` / `verify_candidate` / `verify_artifact` enforces HTTPS only, resolves DNS once, allows only globally routable IPs (`is_global`), disables redirects, and caps downloads at 16 MiB.
- No secrets are stored in code, logs, or reports; copy `.env.example` to `.env` for local overrides.
- Optional pre-commit secret-scanning hook: `cp scripts/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit`

### Optional sandbox backend (Sandcovery)

- Verification runs in-process by default (`VERIFY_BACKEND=local`).
- Setting `VERIFY_BACKEND=sandcovery` (with `SANDCOVERY_API_KEY` in the server environment) runs the pinned verifier inside an ephemeral Sandcovery sandbox (`SANDCOVERY_EGRESS=deny_all` by default, single overall 30 s deadline). `SANDCOVERY_EGRESS` fails closed: only `deny_all` (default) or explicit opt-out `allow_all` are accepted; any other value fails closed at the first verification, and the egress mode used is recorded in every verification report. `allow_all` weakens sandbox isolation and is strictly opt-in only.
- On transport, timeout, or sandbox-lifecycle failures, the server returns `SANDBOX_UNAVAILABLE` with no verdict issued unless `VERIFY_FALLBACK=local` is set (in which case fallback to local execution is disclosed in the report). Verifier errors raised inside the sandbox are returned as structured errors and never fall back to host decoding.
- **Host hash check:** When the sandbox returns a non-null `verified_output_sha256`, the host decodes the candidate PNG once solely to verify that the remote hash matches the host's canonical hash of the candidate.
- *Status:* Live Sandcovery parity is dropped for this submission (the test account's active EC2 provider does not support `deny_all` egress or Dockerfile templates); protocol, deadline, error-handling, and runner-script parity are tested locally.

---

## Licensed photo credits

Public real-photo fixtures under `fixtures/licensed/` are tracked in [`fixtures/licensed/PROVENANCE.md`](fixtures/licensed/PROVENANCE.md). All three photos are free to use under the [Unsplash License](https://unsplash.com/license); 1200 px sRGB working copies are stored in `fixtures/licensed/working/`:

| Photo | Photographer | Source page | Licence |
| --- | --- | --- | --- |
| `irene-kredenets-tcVH_BwHtrc-unsplash.jpg` (working copy `958×1200`) | Irene Kredenets (`@ikredenets`) | [unsplash.com/photos/tcVH_BwHtrc](https://unsplash.com/photos/tcVH_BwHtrc) | Unsplash License |
| `kimia-kazemi-dfBa1wgTqKc-unsplash.jpg` (working copy `900×1200`) | kimia kazemi (`@kimick`) | [unsplash.com/photos/dfBa1wgTqKc](https://unsplash.com/photos/dfBa1wgTqKc) | Unsplash License |
| `wiser-by-the-mile-SwWCo1k92M4-unsplash.jpg` (working copy `801×1200`) | Wiser by the Mile (`@wiserbythemile`) | [unsplash.com/photos/SwWCo1k92M4](https://unsplash.com/photos/SwWCo1k92M4) | Unsplash License |

---

## License

MIT — see [`LICENSE`](LICENSE).

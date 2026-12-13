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

> **Placeholder:** Frozen challenge-set results (counts with denominators for synthetic and licensed splits, core vs edge tiers, and comparison against naive pixel-difference and recomputation-only baselines) will be recorded here after the M5 threshold freeze and evaluation run (`eval/run_challenge.py`).

---

## Security & retention notes

- Workspace scoping (`workspace_id` / `?workspace=`) and 128-bit capability artifact URLs provide **demo-grade separation, not authentication**.
- Uploaded artifacts are retained for at most 24 hours (or deleted after the session).
- URL fetching on `register_image` / `verify_candidate` / `verify_artifact` enforces HTTPS only, resolves DNS once, allows only globally routable IPs (`is_global`), disables redirects, and caps downloads at 16 MiB.
- No secrets are stored in code, logs, or reports; copy `.env.example` to `.env` for local overrides.
- Optional pre-commit secret-scanning hook: `cp scripts/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit`

### Optional sandbox backend (Sandcovery)

- Verification runs in-process by default (`VERIFY_BACKEND=local`).
- Setting `VERIFY_BACKEND=sandcovery` (with `SANDCOVERY_API_KEY` in the server environment) runs the pinned verifier inside an ephemeral Sandcovery sandbox (`SANDCOVERY_EGRESS=deny_all` by default, single overall 30 s deadline). Any other `SANDCOVERY_EGRESS` value weakens sandbox isolation and is strictly opt-in only.
- On transport, timeout, or sandbox-lifecycle failures, the server returns `SANDBOX_UNAVAILABLE` with no verdict issued unless `VERIFY_FALLBACK=local` is set (in which case fallback to local execution is disclosed in the report). Verifier errors raised inside the sandbox are returned as structured errors and never fall back to host decoding.
- **Host hash check:** When the sandbox returns a non-null `verified_output_sha256`, the host decodes the candidate PNG once solely to verify that the remote hash matches the host's canonical hash of the candidate.
- *Status:* Live Sandcovery parity is dropped for this submission (the test account's active EC2 provider does not support `deny_all` egress or Dockerfile templates); protocol, deadline, error-handling, and runner-script parity are tested locally.

---

## Licensed photo credits

Public real-photo fixtures under `fixtures/licensed/` are tracked in [`fixtures/licensed/PROVENANCE.md`](fixtures/licensed/PROVENANCE.md):

| File | Description | Attribution / Licence status |
| --- | --- | --- |
| `bag1.jpg` | Black structured handbag on yellow-green studio background (1171×781) | TODO: confirm site, photographer, URL, and licence before public release |
| `bag2.jpg` | Yellow crocodile-pattern handbag on light grey-blue background (1074×805) | TODO: confirm site, photographer, URL, and licence before public release |
| `bag3.jpg` | Dark grey tote with handles and shoulder strap on peach background (711×1005) | TODO: confirm site, photographer, URL, and licence before public release |
| `bag4.jpg` | Brown woven tote on cream background (760×959) | TODO: confirm site, photographer, URL, and licence before public release |

*See `fixtures/licensed/PROVENANCE.md` for full notes. Unconfirmed photos will be confirmed or removed before the repository is made public.*

---

## License

MIT — see [`LICENSE`](LICENSE).

# EditProof Challenge-Set Results (Public Splits)

- **Config Version:** `1.0.0`
- **Verifier Version:** `0.1.0+1.0.0`
- **Commit:** `cd869c3`
- **Generated (UTC):** `2026-12-13T00:53:00.512690+00:00`
- **Splits Included:** `synthetic, licensed`

> Synthetic and scripted damage tests measure detection capability on declared masks, not real-world failure frequency. Exact equality covers the declared core only; `m_omits_strap` is an intentional claim-limit test (designed gap).

## Split: `synthetic` (37 fixtures; exact label match: 37/37)

### All tiers
| System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **EditProof (full)** | 17/25 | 6/25 | 2/25 (2 designed gap) | 12/12 | 0/12 | 0/12 |
| Baseline: Recomputation-only | 12/25 | 0/25 | 13/25 (2 designed gap) | 12/12 | 0/12 | 0/12 |
| Baseline: Naive pixel diff | 25/25 | 0/25 | 0/25 | 0/12 | 0/12 | 12/12 |

### Core tier
| System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **EditProof (full)** | 9/9 | 0/9 | 0/9 | 9/9 | 0/9 | 0/9 |
| Baseline: Recomputation-only | 8/9 | 0/9 | 1/9 | 9/9 | 0/9 | 0/9 |
| Baseline: Naive pixel diff | 9/9 | 0/9 | 0/9 | 0/9 | 0/9 | 9/9 |

### Edge tier
| System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **EditProof (full)** | 8/16 | 6/16 | 2/16 (2 designed gap) | 3/3 | 0/3 | 0/3 |
| Baseline: Recomputation-only | 4/16 | 0/16 | 12/16 (2 designed gap) | 3/3 | 0/3 | 0/3 |
| Baseline: Naive pixel diff | 16/16 | 0/16 | 0/16 | 0/3 | 0/3 | 3/3 |

## Split: `licensed` (37 fixtures; exact label match: 37/37)

### All tiers
| System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **EditProof (full)** | 20/25 | 4/25 | 1/25 (1 designed gap) | 12/12 | 0/12 | 0/12 |
| Baseline: Recomputation-only | 19/25 | 0/25 | 6/25 (1 designed gap) | 12/12 | 0/12 | 0/12 |
| Baseline: Naive pixel diff | 25/25 | 0/25 | 0/25 | 0/12 | 0/12 | 12/12 |

### Core tier
| System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **EditProof (full)** | 16/16 | 0/16 | 0/16 | 9/9 | 0/9 | 0/9 |
| Baseline: Recomputation-only | 16/16 | 0/16 | 0/16 | 9/9 | 0/9 | 0/9 |
| Baseline: Naive pixel diff | 16/16 | 0/16 | 0/16 | 0/9 | 0/9 | 9/9 |

### Edge tier
| System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |
| --- | --- | --- | --- | --- | --- | --- |
| **EditProof (full)** | 4/9 | 4/9 | 1/9 (1 designed gap) | 3/3 | 0/3 | 0/3 |
| Baseline: Recomputation-only | 3/9 | 0/9 | 6/9 (1 designed gap) | 3/3 | 0/3 | 0/3 |
| Baseline: Naive pixel diff | 9/9 | 0/9 | 0/9 | 0/3 | 0/3 | 3/3 |


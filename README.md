# AI Automation Engineering - Days 51 to 55

Automation that solves a named industrial problem with auditable decisions, never generic workflow filler.

## Day 51: Invoice Three-Way Match Exception Engine

[`day-51-invoice-three-way-match/`](day-51-invoice-three-way-match/) -
procurement teams lose money two ways: paying for goods never received,
and staff hours spent checking every clean invoice by hand. Three-way
matching automates the clean path and routes only real exceptions to a
human.

Research basis: three-way matching in accounts payable - purchase
order, goods receipt and supplier invoice must agree on item,
quantity and price (within policy tolerance) before payment, which
stops paying for goods never received or overcharged. Sources:
https://www.sage.com/en-gb/blog/3-way-matching-in-accounts-payable/
and https://continon.com/guides/three-way-match

Design: purchase order against accumulated partial goods receipts against
supplier invoice, matched line by line by SKU; quantity and unit-price
tolerances with a hard price cap that blocks instead of reviewing; tax
recomputed half-up in integer minor units from the authoritative PO rate;
duplicate-invoice detection on supplier, normalised invoice number and
amount; unknown SKU, supplier, currency or foreign receipts blocked; and
every decision returned as AUTO_APPROVE / REVIEW / BLOCK with
machine-readable reason codes, a human explanation, and a deterministic
audit fingerprint. Float money is rejected at construction.

Tests: 14/14 unittest cases pass, covering tolerance boundaries on both
sides, partial receipts, duplicate formatting variants and audit
determinism.

```bash
cd day-51-invoice-three-way-match
python3 -m unittest -v
```

![Day 51 actual test output](docs/screenshots/day-51-output.svg)

## Day 53: Citation Grounding Verifier

[`day-53-citation-grounding-verifier/`](day-53-citation-grounding-verifier/) -
checking that a cited chunk ID exists catches fabricated references but
misses the more damaging failure: a real citation attached to a claim
the chunk does not support, with a number quietly changed or a negation
flipped. This is the deterministic first layer of a two-layer defence,
cheap enough to run on every RAG answer in CI.

Research basis: recent claim-verification benchmarks show the hard
problem is claim-source mismatch, not reference existence - citations
can be real and still misrepresent the source, and retrieval quantity
alone does not fix it. Technical RAG practice therefore pairs
deterministic ID/quote verification with semantic faithfulness checks
and an explicit abstention path when evidence is missing. Sources:
https://arxiv.org/abs/2612.14537 and
https://bentarch.com/guides/citation-grounding-abstention-rag/

Design: per claim, against the union of its cited chunks - citation
existence, at least one citation present, every number in the claim
present in the evidence after normalising thousands separators and
trailing zeros, capitalised entity tokens present, negation parity in
both directions (sentence-scoped, so an unrelated negation elsewhere in
the chunk does not flag the claim), and a content-word overlap floor.
Verdicts carry machine-readable reasons; the report gives a grounding
rate and recommends abstention when any claim marked critical is
unsupported, because a confident wrong answer with a real-looking
citation is worse than an honest "the documents do not say".

Tests: 16/16 unittest cases pass, including a changed number caught
despite a real citation and a negation flip caught sentence-scoped.

```bash
cd day-53-citation-grounding-verifier
python3 -m unittest -v
python3 grounding.py
```

![Day 53 actual test output](docs/screenshots/day-53-output.svg)

## Contributors

- **Mashhood Ali** ([@MASHHOOD2019](https://github.com/MASHHOOD2019)) - author and maintainer.

## License

MIT. See [LICENSE](LICENSE).

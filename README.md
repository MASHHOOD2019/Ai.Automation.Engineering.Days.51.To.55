# AI Automation Engineering - Days 51 to 55

Automation that solves a named industrial problem with auditable decisions, never generic workflow filler.

## Day 51: Invoice Three-Way Match Exception Engine

[`day-51-invoice-three-way-match/`](day-51-invoice-three-way-match/) -
procurement teams lose money two ways: paying for goods never received,
and staff hours spent checking every clean invoice by hand. Three-way
matching automates the clean path and routes only real exceptions to a
human.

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

## Contributors

- **Mashhood Ali** ([@MASHHOOD2019](https://github.com/MASHHOOD2019)) - author and maintainer.

## License

MIT. See [LICENSE](LICENSE).

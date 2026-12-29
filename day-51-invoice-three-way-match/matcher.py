#!/usr/bin/env python3
"""Three-way match exception engine for factory procurement.

Automation rule of accounts payable: an invoice is paid only when what was
ordered (purchase order), what arrived (goods receipts) and what is being
billed (supplier invoice) agree. This engine makes that decision
deterministically and explains it with machine-readable reason codes, so
clean invoices flow through untouched (AUTO_APPROVE) and humans only see
exceptions (REVIEW) or hard stops (BLOCK).

Policy (all thresholds configurable, defaults in MatchConfig):
  BLOCK  duplicate invoice, supplier/currency/PO mismatch, unknown SKU,
         invoiced quantity beyond received or ordered quantity (outside
         tolerance), unit price beyond the hard variance cap.
  REVIEW unit-price variance beyond tolerance but within the hard cap,
         tax-rate mismatch, recomputed tax or stated total disagreeing
         with the invoice, same invoice number seen with a different
         amount (possible amended invoice).
  AUTO_APPROVE everything within tolerance. Partial receipts accumulate
         across goods-receipt notes; invoicing only the received part is
         a clean partial payment. A price below the PO price is favourable
         and never an exception.

Money is integer minor units everywhere; quantities are integer units;
rates are basis points (100 bps = 1%). Floats are rejected at the border.
Every decision carries an audit record with a deterministic SHA-256
fingerprint of the exact inputs and configuration, so the same documents
always produce the same decision and the same audit identity.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum

BPS_DENOMINATOR = 10_000


# ---------------------------------------------------------------- validation
def _require_int(value: object, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an int (minor units / whole units), "
            f"got {value!r}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}")
    return value


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text, got {value!r}")
    return value.strip()


def _require_currency(value: object) -> str:
    code = _require_text(value, "currency")
    if len(code) != 3 or code != code.upper() or not code.isalpha():
        raise ValueError(f"currency must be a 3-letter uppercase code, got {value!r}")
    return code


def _check_unique_skus(skus: list[str], document: str) -> None:
    if len(set(skus)) != len(skus):
        raise ValueError(f"{document} contains duplicate SKU lines; "
                         "aggregate them before matching")


def normalize_invoice_no(invoice_no: str) -> str:
    """'inv-2026/0042' and 'INV 2026 0042' are the same invoice number."""
    return re.sub(r"[^A-Z0-9]", "", _require_text(invoice_no, "invoice_no").upper())


def tax_minor(net_minor: int, tax_rate_bps: int) -> int:
    """Tax on a net amount, rounded half-up to the nearest minor unit."""
    _require_int(net_minor, "net_minor", minimum=0)
    _require_int(tax_rate_bps, "tax_rate_bps", minimum=0)
    return (net_minor * tax_rate_bps + BPS_DENOMINATOR // 2) // BPS_DENOMINATOR


# ------------------------------------------------------------------ documents
@dataclass(frozen=True)
class PoLine:
    sku: str
    ordered_qty: int
    unit_price_minor: int
    tax_rate_bps: int = 0

    def __post_init__(self) -> None:
        _require_text(self.sku, "sku")
        _require_int(self.ordered_qty, "ordered_qty", minimum=1)
        _require_int(self.unit_price_minor, "unit_price_minor", minimum=0)
        _require_int(self.tax_rate_bps, "tax_rate_bps", minimum=0)


@dataclass(frozen=True)
class PurchaseOrder:
    po_id: str
    supplier_id: str
    currency: str
    lines: tuple[PoLine, ...]

    def __post_init__(self) -> None:
        _require_text(self.po_id, "po_id")
        _require_text(self.supplier_id, "supplier_id")
        _require_currency(self.currency)
        if not self.lines:
            raise ValueError("purchase order must have at least one line")
        _check_unique_skus([line.sku for line in self.lines], "purchase order")

    def line_for(self, sku: str) -> PoLine | None:
        return next((line for line in self.lines if line.sku == sku), None)


@dataclass(frozen=True)
class ReceiptLine:
    sku: str
    received_qty: int

    def __post_init__(self) -> None:
        _require_text(self.sku, "sku")
        _require_int(self.received_qty, "received_qty", minimum=1)


@dataclass(frozen=True)
class GoodsReceipt:
    receipt_id: str
    po_id: str
    lines: tuple[ReceiptLine, ...]

    def __post_init__(self) -> None:
        _require_text(self.receipt_id, "receipt_id")
        _require_text(self.po_id, "po_id")
        if not self.lines:
            raise ValueError("goods receipt must have at least one line")
        _check_unique_skus([line.sku for line in self.lines], "goods receipt")


@dataclass(frozen=True)
class InvoiceLine:
    sku: str
    qty: int
    unit_price_minor: int
    # None means the invoice does not state a rate; the PO rate then governs.
    tax_rate_bps: int | None = None

    def __post_init__(self) -> None:
        _require_text(self.sku, "sku")
        _require_int(self.qty, "qty", minimum=1)
        _require_int(self.unit_price_minor, "unit_price_minor", minimum=0)
        if self.tax_rate_bps is not None:
            _require_int(self.tax_rate_bps, "tax_rate_bps", minimum=0)

    @property
    def net_minor(self) -> int:
        return self.qty * self.unit_price_minor


@dataclass(frozen=True)
class Invoice:
    invoice_id: str
    supplier_id: str
    invoice_no: str
    po_id: str
    currency: str
    lines: tuple[InvoiceLine, ...]
    stated_tax_minor: int | None = None
    stated_total_minor: int | None = None

    def __post_init__(self) -> None:
        _require_text(self.invoice_id, "invoice_id")
        _require_text(self.supplier_id, "supplier_id")
        normalize_invoice_no(self.invoice_no)
        _require_text(self.po_id, "po_id")
        _require_currency(self.currency)
        if not self.lines:
            raise ValueError("invoice must have at least one line")
        _check_unique_skus([line.sku for line in self.lines], "invoice")
        if self.stated_tax_minor is not None:
            _require_int(self.stated_tax_minor, "stated_tax_minor", minimum=0)
        if self.stated_total_minor is not None:
            _require_int(self.stated_total_minor, "stated_total_minor", minimum=0)

    @property
    def net_minor(self) -> int:
        return sum(line.net_minor for line in self.lines)


@dataclass(frozen=True)
class SeenInvoice:
    """An invoice already processed, for duplicate detection."""
    supplier_id: str
    invoice_no: str
    amount_minor: int  # gross amount that was presented

    def __post_init__(self) -> None:
        _require_text(self.supplier_id, "supplier_id")
        normalize_invoice_no(self.invoice_no)
        _require_int(self.amount_minor, "amount_minor", minimum=0)


# --------------------------------------------------------------------- config
@dataclass(frozen=True)
class MatchConfig:
    # Invoiced qty may exceed received/ordered by this fraction (bulk goods).
    qty_tolerance_bps: int = 0
    # Unit price may exceed the PO price by this fraction before REVIEW.
    price_tolerance_bps: int = 100          # 1%
    # Unit price beyond this fraction over the PO price is a hard BLOCK.
    price_hard_cap_bps: int = 1_000         # 10%
    # Recomputed tax / stated total may differ by this many minor units
    # (per-invoice rounding) before REVIEW.
    tax_tolerance_minor: int = 1
    total_tolerance_minor: int = 1

    def __post_init__(self) -> None:
        for name in ("qty_tolerance_bps", "price_tolerance_bps",
                     "price_hard_cap_bps", "tax_tolerance_minor",
                     "total_tolerance_minor"):
            _require_int(getattr(self, name), name, minimum=0)
        if self.price_hard_cap_bps < self.price_tolerance_bps:
            raise ValueError("price_hard_cap_bps must be >= price_tolerance_bps")


# -------------------------------------------------------------------- results
class Decision(Enum):
    AUTO_APPROVE = "AUTO_APPROVE"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class Severity(Enum):
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class Reason:
    code: str
    severity: Severity
    message: str
    sku: str | None = None
    expected: int | None = None
    actual: int | None = None


@dataclass(frozen=True)
class LineResult:
    sku: str
    ordered_qty: int
    received_qty: int
    invoiced_qty: int
    po_unit_price_minor: int
    invoice_unit_price_minor: int
    net_minor: int
    recomputed_tax_minor: int
    status: str  # MATCHED | WITHIN_TOLERANCE | EXCEPTION


@dataclass(frozen=True)
class MatchDecision:
    decision: Decision
    reasons: tuple[Reason, ...]
    line_results: tuple[LineResult, ...]
    computed_net_minor: int
    computed_tax_minor: int
    computed_total_minor: int
    fingerprint: str
    invoice_id: str
    po_id: str
    evaluated_at: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(reason.code for reason in self.reasons)

    @property
    def explanation(self) -> str:
        if not self.reasons:
            return (f"{self.decision.value}: invoice {self.invoice_id} matches "
                    f"PO {self.po_id} and goods receipts within tolerance; "
                    f"payable total {self.computed_total_minor} minor units.")
        parts = [f"{self.decision.value}:"]
        parts.extend(f"[{r.code}] {r.message}" for r in self.reasons)
        return " ".join(parts)

    def to_audit_record(self) -> dict:
        """JSON-serialisable audit record; safe to persist as-is."""
        return {
            "fingerprint": self.fingerprint,
            "decision": self.decision.value,
            "invoice_id": self.invoice_id,
            "po_id": self.po_id,
            "evaluated_at": self.evaluated_at,
            "computed_net_minor": self.computed_net_minor,
            "computed_tax_minor": self.computed_tax_minor,
            "computed_total_minor": self.computed_total_minor,
            "reasons": [
                {"code": r.code, "severity": r.severity.value, "sku": r.sku,
                 "expected": r.expected, "actual": r.actual,
                 "message": r.message}
                for r in self.reasons
            ],
            "lines": [asdict(line) for line in self.line_results],
            "notes": list(self.notes),
            "explanation": self.explanation,
        }


# --------------------------------------------------------------------- engine
def _tolerance_allowance(base: int, tolerance_bps: int) -> int:
    """Whole units/minor units allowed above base; never negative."""
    return base * tolerance_bps // BPS_DENOMINATOR


def _fingerprint(po: PurchaseOrder, receipts: tuple[GoodsReceipt, ...],
                 invoice: Invoice, seen: tuple[SeenInvoice, ...],
                 config: MatchConfig) -> str:
    payload = {
        "po": asdict(po),
        "receipts": [asdict(r) for r in receipts],
        "invoice": asdict(invoice),
        "seen": [asdict(s) for s in seen],
        "config": asdict(config),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def three_way_match(
    po: PurchaseOrder,
    receipts: tuple[GoodsReceipt, ...] | list[GoodsReceipt],
    invoice: Invoice,
    *,
    seen_invoices: tuple[SeenInvoice, ...] | list[SeenInvoice] = (),
    config: MatchConfig = MatchConfig(),
    evaluated_at: str | None = None,
) -> MatchDecision:
    """Decide AUTO_APPROVE / REVIEW / BLOCK for one supplier invoice."""
    receipts = tuple(receipts)
    seen = tuple(seen_invoices)
    reasons: list[Reason] = []
    notes: list[str] = []

    # ---- document-level identity checks
    if invoice.po_id != po.po_id:
        reasons.append(Reason(
            "PO_MISMATCH", Severity.BLOCK,
            f"invoice references PO {invoice.po_id}, not {po.po_id}"))
    if invoice.supplier_id != po.supplier_id:
        reasons.append(Reason(
            "SUPPLIER_MISMATCH", Severity.BLOCK,
            f"invoice supplier {invoice.supplier_id} is not PO supplier "
            f"{po.supplier_id}"))
    if invoice.currency != po.currency:
        reasons.append(Reason(
            "CURRENCY_MISMATCH", Severity.BLOCK,
            f"invoice currency {invoice.currency} is not PO currency "
            f"{po.currency}"))
    for receipt in receipts:
        if receipt.po_id != po.po_id:
            reasons.append(Reason(
                "RECEIPT_PO_MISMATCH", Severity.BLOCK,
                f"goods receipt {receipt.receipt_id} belongs to PO "
                f"{receipt.po_id}, not {po.po_id}"))

    # ---- duplicate detection: supplier + invoice number + amount
    presented_amount = (invoice.stated_total_minor
                        if invoice.stated_total_minor is not None
                        else invoice.net_minor)
    normalized_no = normalize_invoice_no(invoice.invoice_no)
    for prior in seen:
        if prior.supplier_id != invoice.supplier_id:
            continue
        if normalize_invoice_no(prior.invoice_no) != normalized_no:
            continue
        if prior.amount_minor == presented_amount:
            reasons.append(Reason(
                "DUPLICATE_INVOICE", Severity.BLOCK,
                f"supplier {invoice.supplier_id} invoice {invoice.invoice_no} "
                f"for {presented_amount} minor units was already processed",
                expected=prior.amount_minor, actual=presented_amount))
        else:
            reasons.append(Reason(
                "POSSIBLE_DUPLICATE_INVOICE_NO", Severity.REVIEW,
                f"supplier {invoice.supplier_id} invoice number "
                f"{invoice.invoice_no} was seen before with a different "
                f"amount ({prior.amount_minor} vs {presented_amount}); "
                "possible amended invoice",
                expected=prior.amount_minor, actual=presented_amount))

    # ---- accumulate partial receipts per SKU (only this PO's receipts)
    received_by_sku: dict[str, int] = {}
    for receipt in receipts:
        if receipt.po_id != po.po_id:
            continue
        for line in receipt.lines:
            received_by_sku[line.sku] = received_by_sku.get(line.sku, 0) \
                + line.received_qty

    # ---- line-level match
    line_results: list[LineResult] = []
    computed_tax = 0
    for inv_line in invoice.lines:
        po_line = po.line_for(inv_line.sku)
        if po_line is None:
            reasons.append(Reason(
                "UNKNOWN_SKU", Severity.BLOCK,
                f"SKU {inv_line.sku} is not on PO {po.po_id}",
                sku=inv_line.sku, expected=0, actual=inv_line.qty))
            line_results.append(LineResult(
                sku=inv_line.sku, ordered_qty=0,
                received_qty=received_by_sku.get(inv_line.sku, 0),
                invoiced_qty=inv_line.qty, po_unit_price_minor=0,
                invoice_unit_price_minor=inv_line.unit_price_minor,
                net_minor=inv_line.net_minor, recomputed_tax_minor=0,
                status="EXCEPTION"))
            continue

        received = received_by_sku.get(inv_line.sku, 0)
        status = "MATCHED"

        for code, base, label in (
                ("QTY_EXCEEDS_RECEIPT", received, "received"),
                ("QTY_EXCEEDS_ORDER", po_line.ordered_qty, "ordered")):
            allowed = base + _tolerance_allowance(base, config.qty_tolerance_bps)
            if inv_line.qty > allowed:
                reasons.append(Reason(
                    code, Severity.BLOCK,
                    f"SKU {inv_line.sku}: invoiced {inv_line.qty} exceeds "
                    f"{label} {base} (allowed {allowed} with tolerance)",
                    sku=inv_line.sku, expected=allowed, actual=inv_line.qty))
                status = "EXCEPTION"
            elif inv_line.qty > base:
                status = "WITHIN_TOLERANCE"
                notes.append(
                    f"SKU {inv_line.sku}: invoiced {inv_line.qty} vs {label} "
                    f"{base}, within quantity tolerance")

        if received < po_line.ordered_qty and inv_line.qty <= received:
            notes.append(
                f"SKU {inv_line.sku}: partial receipt {received}/"
                f"{po_line.ordered_qty}; invoiced quantity is covered")

        # Price: only over-pricing is an exception; cheaper is favourable.
        over = inv_line.unit_price_minor - po_line.unit_price_minor
        if over > 0:
            tolerance = _tolerance_allowance(po_line.unit_price_minor,
                                             config.price_tolerance_bps)
            hard_cap = _tolerance_allowance(po_line.unit_price_minor,
                                            config.price_hard_cap_bps)
            if over > hard_cap:
                reasons.append(Reason(
                    "PRICE_VARIANCE_EXCESSIVE", Severity.BLOCK,
                    f"SKU {inv_line.sku}: unit price "
                    f"{inv_line.unit_price_minor} exceeds PO price "
                    f"{po_line.unit_price_minor} by {over} minor units, "
                    f"beyond the hard cap of {hard_cap}",
                    sku=inv_line.sku,
                    expected=po_line.unit_price_minor + hard_cap,
                    actual=inv_line.unit_price_minor))
                status = "EXCEPTION"
            elif over > tolerance:
                reasons.append(Reason(
                    "PRICE_VARIANCE", Severity.REVIEW,
                    f"SKU {inv_line.sku}: unit price "
                    f"{inv_line.unit_price_minor} exceeds PO price "
                    f"{po_line.unit_price_minor} by {over} minor units, "
                    f"beyond tolerance {tolerance}",
                    sku=inv_line.sku,
                    expected=po_line.unit_price_minor + tolerance,
                    actual=inv_line.unit_price_minor))
                status = "EXCEPTION"
            else:
                status = "WITHIN_TOLERANCE" if status == "MATCHED" else status
                notes.append(
                    f"SKU {inv_line.sku}: unit price {over} minor units over "
                    "PO price, within tolerance")

        # Tax: PO rate is authoritative; recompute, never trust the invoice.
        if (inv_line.tax_rate_bps is not None
                and inv_line.tax_rate_bps != po_line.tax_rate_bps):
            reasons.append(Reason(
                "TAX_RATE_MISMATCH", Severity.REVIEW,
                f"SKU {inv_line.sku}: invoice tax rate "
                f"{inv_line.tax_rate_bps} bps differs from PO rate "
                f"{po_line.tax_rate_bps} bps",
                sku=inv_line.sku, expected=po_line.tax_rate_bps,
                actual=inv_line.tax_rate_bps))
            status = "EXCEPTION"
        line_tax = tax_minor(inv_line.net_minor, po_line.tax_rate_bps)
        computed_tax += line_tax

        line_results.append(LineResult(
            sku=inv_line.sku, ordered_qty=po_line.ordered_qty,
            received_qty=received, invoiced_qty=inv_line.qty,
            po_unit_price_minor=po_line.unit_price_minor,
            invoice_unit_price_minor=inv_line.unit_price_minor,
            net_minor=inv_line.net_minor, recomputed_tax_minor=line_tax,
            status=status))

    computed_net = invoice.net_minor
    computed_total = computed_net + computed_tax

    # ---- invoice-level arithmetic checks against recomputed figures
    if invoice.stated_tax_minor is not None and abs(
            invoice.stated_tax_minor - computed_tax) > config.tax_tolerance_minor:
        reasons.append(Reason(
            "TAX_MISMATCH", Severity.REVIEW,
            f"stated tax {invoice.stated_tax_minor} differs from recomputed "
            f"tax {computed_tax} by more than {config.tax_tolerance_minor} "
            "minor units",
            expected=computed_tax, actual=invoice.stated_tax_minor))
    if invoice.stated_total_minor is not None and abs(
            invoice.stated_total_minor - computed_total) > config.total_tolerance_minor:
        reasons.append(Reason(
            "TOTAL_MISMATCH", Severity.REVIEW,
            f"stated total {invoice.stated_total_minor} differs from "
            f"recomputed total {computed_total} by more than "
            f"{config.total_tolerance_minor} minor units",
            expected=computed_total, actual=invoice.stated_total_minor))

    if any(r.severity is Severity.BLOCK for r in reasons):
        decision = Decision.BLOCK
    elif reasons:
        decision = Decision.REVIEW
    else:
        decision = Decision.AUTO_APPROVE

    return MatchDecision(
        decision=decision,
        reasons=tuple(reasons),
        line_results=tuple(line_results),
        computed_net_minor=computed_net,
        computed_tax_minor=computed_tax,
        computed_total_minor=computed_total,
        fingerprint=_fingerprint(po, receipts, invoice, seen, config),
        invoice_id=invoice.invoice_id,
        po_id=po.po_id,
        evaluated_at=evaluated_at,
        notes=tuple(notes),
    )

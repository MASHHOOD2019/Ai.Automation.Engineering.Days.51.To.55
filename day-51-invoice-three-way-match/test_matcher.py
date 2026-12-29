#!/usr/bin/env python3
"""Tests for the three-way match exception engine (stdlib unittest)."""

import json
import unittest

from matcher import (
    Decision,
    GoodsReceipt,
    Invoice,
    InvoiceLine,
    MatchConfig,
    PoLine,
    PurchaseOrder,
    ReceiptLine,
    SeenInvoice,
    normalize_invoice_no,
    tax_minor,
    three_way_match,
)

# Steel rod: 1,000 units at 250.00, 18% tax. Bolts: 5,000 at 1.20, 18% tax.
PO = PurchaseOrder(
    po_id="PO-8841", supplier_id="SUP-STEEL-01", currency="PKR",
    lines=(PoLine("STEEL-ROD-12MM", 1_000, 25_000, 1_800),
           PoLine("BOLT-M8", 5_000, 120, 1_800)),
)
FULL_RECEIPT = GoodsReceipt(
    "GRN-101", "PO-8841",
    (ReceiptLine("STEEL-ROD-12MM", 1_000), ReceiptLine("BOLT-M8", 5_000)))


def steel_invoice(qty=1_000, unit_price=25_000, *, invoice_no="INV-5520",
                  supplier_id="SUP-STEEL-01", currency="PKR", po_id="PO-8841",
                  tax_rate_bps=1_800, stated_tax=None, stated_total="auto"):
    net = qty * unit_price
    tax = tax_minor(net, 1_800)
    return Invoice(
        invoice_id="INV-DOC-1", supplier_id=supplier_id, invoice_no=invoice_no,
        po_id=po_id, currency=currency,
        lines=(InvoiceLine("STEEL-ROD-12MM", qty, unit_price, tax_rate_bps),),
        stated_tax_minor=tax if stated_tax is None else stated_tax,
        stated_total_minor=(net + tax) if stated_total == "auto" else stated_total,
    )


class ThreeWayMatchTests(unittest.TestCase):
    def test_exact_match_auto_approves_with_recomputed_tax(self):
        result = three_way_match(PO, [FULL_RECEIPT], steel_invoice())
        self.assertEqual(result.decision, Decision.AUTO_APPROVE)
        self.assertEqual(result.reasons, ())
        # 1,000 x 25,000 = 25,000,000 net; 18% tax = 4,500,000.
        self.assertEqual(result.computed_net_minor, 25_000_000)
        self.assertEqual(result.computed_tax_minor, 4_500_000)
        self.assertEqual(result.computed_total_minor, 29_500_000)
        self.assertEqual(result.line_results[0].status, "MATCHED")
        self.assertIn("AUTO_APPROVE", result.explanation)

    def test_partial_receipts_accumulate_and_partial_invoice_approves(self):
        receipts = [GoodsReceipt("GRN-1", "PO-8841",
                                 (ReceiptLine("STEEL-ROD-12MM", 400),)),
                    GoodsReceipt("GRN-2", "PO-8841",
                                 (ReceiptLine("STEEL-ROD-12MM", 350),))]
        result = three_way_match(PO, receipts, steel_invoice(qty=750))
        self.assertEqual(result.decision, Decision.AUTO_APPROVE)
        self.assertEqual(result.line_results[0].received_qty, 750)
        self.assertTrue(any("partial receipt" in n for n in result.notes))

    def test_invoicing_beyond_received_quantity_blocks(self):
        receipt = GoodsReceipt("GRN-1", "PO-8841",
                               (ReceiptLine("STEEL-ROD-12MM", 600),))
        result = three_way_match(PO, [receipt], steel_invoice(qty=1_000))
        self.assertEqual(result.decision, Decision.BLOCK)
        self.assertIn("QTY_EXCEEDS_RECEIPT", result.reason_codes)
        reason = next(r for r in result.reasons
                      if r.code == "QTY_EXCEEDS_RECEIPT")
        self.assertEqual((reason.expected, reason.actual), (600, 1_000))

    def test_quantity_tolerance_allows_small_bulk_overage(self):
        config = MatchConfig(qty_tolerance_bps=200)  # 2%
        result = three_way_match(PO, [FULL_RECEIPT], steel_invoice(qty=1_015),
                                 config=config)
        self.assertEqual(result.decision, Decision.AUTO_APPROVE)
        self.assertEqual(result.line_results[0].status, "WITHIN_TOLERANCE")
        # ...but 3% over is still a hard stop.
        over = three_way_match(PO, [FULL_RECEIPT], steel_invoice(qty=1_030),
                               config=config)
        self.assertEqual(over.decision, Decision.BLOCK)
        self.assertIn("QTY_EXCEEDS_ORDER", over.reason_codes)

    def test_price_within_tolerance_approves_beyond_it_reviews(self):
        # 1% tolerance on 25,000 = 250 minor units.
        within = three_way_match(PO, [FULL_RECEIPT],
                                 steel_invoice(unit_price=25_200))
        self.assertEqual(within.decision, Decision.AUTO_APPROVE)
        beyond = three_way_match(PO, [FULL_RECEIPT],
                                 steel_invoice(unit_price=26_000))
        self.assertEqual(beyond.decision, Decision.REVIEW)
        self.assertEqual(beyond.reason_codes, ("PRICE_VARIANCE",))

    def test_price_beyond_hard_cap_blocks_and_cheaper_price_approves(self):
        excessive = three_way_match(PO, [FULL_RECEIPT],
                                    steel_invoice(unit_price=28_000))
        self.assertEqual(excessive.decision, Decision.BLOCK)
        self.assertIn("PRICE_VARIANCE_EXCESSIVE", excessive.reason_codes)
        cheaper = three_way_match(PO, [FULL_RECEIPT],
                                  steel_invoice(unit_price=24_000))
        self.assertEqual(cheaper.decision, Decision.AUTO_APPROVE)

    def test_duplicate_invoice_blocks_despite_number_formatting(self):
        seen = [SeenInvoice("SUP-STEEL-01", "inv 5520", 29_500_000)]
        result = three_way_match(PO, [FULL_RECEIPT],
                                 steel_invoice(invoice_no="INV-5520"),
                                 seen_invoices=seen)
        self.assertEqual(result.decision, Decision.BLOCK)
        self.assertIn("DUPLICATE_INVOICE", result.reason_codes)
        self.assertEqual(normalize_invoice_no("inv-2026/0042"), "INV20260042")

    def test_same_invoice_number_different_amount_reviews(self):
        seen = [SeenInvoice("SUP-STEEL-01", "INV-5520", 10_000_000)]
        result = three_way_match(PO, [FULL_RECEIPT], steel_invoice(),
                                 seen_invoices=seen)
        self.assertEqual(result.decision, Decision.REVIEW)
        self.assertEqual(result.reason_codes,
                         ("POSSIBLE_DUPLICATE_INVOICE_NO",))

    def test_tax_mismatch_and_wrong_rate_review_with_recomputation(self):
        wrong_tax = three_way_match(
            PO, [FULL_RECEIPT],
            steel_invoice(stated_tax=4_000_000, stated_total=None))
        self.assertEqual(wrong_tax.decision, Decision.REVIEW)
        self.assertIn("TAX_MISMATCH", wrong_tax.reason_codes)
        self.assertEqual(wrong_tax.computed_tax_minor, 4_500_000)
        wrong_rate = three_way_match(PO, [FULL_RECEIPT],
                                     steel_invoice(tax_rate_bps=500))
        self.assertIn("TAX_RATE_MISMATCH", wrong_rate.reason_codes)
        # Rounding: 5% of 1,050 = 52.5 -> 53 (half-up, integer minor units).
        self.assertEqual(tax_minor(1_050, 500), 53)

    def test_stated_total_mismatch_reviews(self):
        result = three_way_match(PO, [FULL_RECEIPT],
                                 steel_invoice(stated_total=29_600_000))
        self.assertEqual(result.decision, Decision.REVIEW)
        self.assertIn("TOTAL_MISMATCH", result.reason_codes)

    def test_unknown_sku_supplier_and_currency_mismatch_block(self):
        unknown = Invoice("D2", "SUP-STEEL-01", "INV-9", "PO-8841", "PKR",
                          (InvoiceLine("COPPER-WIRE", 10, 5_000),))
        result = three_way_match(PO, [FULL_RECEIPT], unknown)
        self.assertEqual(result.decision, Decision.BLOCK)
        self.assertIn("UNKNOWN_SKU", result.reason_codes)

        supplier = three_way_match(PO, [FULL_RECEIPT],
                                   steel_invoice(supplier_id="SUP-OTHER"))
        self.assertIn("SUPPLIER_MISMATCH", supplier.reason_codes)
        self.assertEqual(supplier.decision, Decision.BLOCK)

        currency = three_way_match(PO, [FULL_RECEIPT],
                                   steel_invoice(currency="USD"))
        self.assertIn("CURRENCY_MISMATCH", currency.reason_codes)

    def test_receipt_for_another_po_blocks_and_does_not_count(self):
        foreign = GoodsReceipt("GRN-X", "PO-9999",
                               (ReceiptLine("STEEL-ROD-12MM", 1_000),))
        result = three_way_match(PO, [foreign], steel_invoice())
        self.assertEqual(result.decision, Decision.BLOCK)
        self.assertIn("RECEIPT_PO_MISMATCH", result.reason_codes)
        self.assertEqual(result.line_results[0].received_qty, 0)

    def test_float_money_and_bool_quantities_are_rejected(self):
        with self.assertRaises(TypeError):
            InvoiceLine("STEEL-ROD-12MM", 10, 25_000.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            InvoiceLine("STEEL-ROD-12MM", True, 25_000)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PoLine("STEEL-ROD-12MM", 0, 25_000)

    def test_audit_record_is_deterministic_and_json_serialisable(self):
        first = three_way_match(PO, [FULL_RECEIPT], steel_invoice(),
                                evaluated_at="2026-12-29T09:42:00+05:00")
        second = three_way_match(PO, [FULL_RECEIPT], steel_invoice(),
                                 evaluated_at="2026-12-29T09:42:00+05:00")
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(len(first.fingerprint), 64)
        changed = three_way_match(PO, [FULL_RECEIPT],
                                  steel_invoice(unit_price=25_100))
        self.assertNotEqual(first.fingerprint, changed.fingerprint)
        record = json.loads(json.dumps(first.to_audit_record()))
        self.assertEqual(record["decision"], "AUTO_APPROVE")
        self.assertEqual(record["computed_total_minor"], 29_500_000)
        self.assertEqual(record["lines"][0]["sku"], "STEEL-ROD-12MM")


if __name__ == "__main__":
    unittest.main(verbosity=2)

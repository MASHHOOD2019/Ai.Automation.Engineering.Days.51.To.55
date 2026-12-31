import unittest

from grounding import Chunk, Claim, verify_answer, verify_claim

CHUNKS = [
    Chunk("chunk:04",
          "The gateway cache TTL is 300 seconds and gzip is enabled "
          "on the Nginx reverse proxy. The request timeout is 1,500 ms.",
          "gateway.md"),
    Chunk("chunk:07", "Brotli compression is not enabled on the gateway.",
          "gateway.md"),
    Chunk("chunk:09",
          "The motor M-114 trips at 92.50 degrees. Restart is manual.",
          "plant.md"),
]
BY_ID = {c.chunk_id: c for c in CHUNKS}


class TestGrounding(unittest.TestCase):
    def verdict(self, claim):
        return verify_claim(claim, BY_ID)

    def test_supported_claim(self):
        v = self.verdict(Claim("c1", "The gateway cache TTL is 300 seconds.",
                               ("chunk:04",)))
        self.assertTrue(v.supported, v.reasons)

    def test_missing_citation(self):
        v = self.verdict(Claim("c1", "The TTL is 300 seconds."))
        self.assertFalse(v.supported)
        self.assertIn("missing_citation", v.reasons)

    def test_fabricated_citation(self):
        v = self.verdict(Claim("c1", "Redis backs the session store.",
                               ("chunk:99",)))
        self.assertFalse(v.supported)
        self.assertTrue(any(r.startswith("fabricated_citation")
                            for r in v.reasons))

    def test_changed_number_caught_despite_real_citation(self):
        v = self.verdict(Claim("c1", "The gateway cache TTL is 600 seconds.",
                               ("chunk:04",)))
        self.assertFalse(v.supported)
        self.assertIn("number_not_in_evidence:600", v.reasons)

    def test_number_formats_normalised(self):
        v = self.verdict(Claim("c1", "The request timeout is 1500 ms.",
                               ("chunk:04",)))
        self.assertTrue(v.supported, v.reasons)
        v = self.verdict(Claim("c2", "The motor trips at 92.5 degrees.",
                               ("chunk:09",)))
        self.assertTrue(v.supported, v.reasons)

    def test_negation_flip_caught(self):
        v = self.verdict(Claim("c1", "Brotli compression is enabled "
                               "on the gateway.", ("chunk:07",)))
        self.assertFalse(v.supported)
        self.assertIn("negation_flip", v.reasons)

    def test_negated_claim_with_negated_evidence_ok(self):
        v = self.verdict(Claim("c1", "Brotli compression is not enabled "
                               "on the gateway.", ("chunk:07",)))
        self.assertTrue(v.supported, v.reasons)

    def test_negated_claim_without_evidence_negation(self):
        v = self.verdict(Claim("c1", "Gzip is not enabled on the Nginx "
                               "reverse proxy.", ("chunk:04",)))
        self.assertFalse(v.supported)
        self.assertIn("negation_without_evidence", v.reasons)

    def test_unrelated_negation_in_chunk_does_not_flag(self):
        chunks = {"x": Chunk("x", "The pump runs at 50 Hz. "
                              "The spare pump is not installed.")}
        v = verify_claim(Claim("c1", "The pump runs at 50 Hz.", ("x",)),
                         chunks)
        self.assertTrue(v.supported, v.reasons)

    def test_entity_not_in_evidence(self):
        v = self.verdict(Claim("c1", "The gateway uses Redis for caching "
                               "with a TTL of 300 seconds.", ("chunk:04",)))
        self.assertFalse(v.supported)
        self.assertIn("entity_not_in_evidence:Redis", v.reasons)

    def test_weak_overlap_flagged(self):
        v = self.verdict(Claim("c1", "Quarterly revenue grew across every "
                               "regional market segment.", ("chunk:04",)))
        self.assertFalse(v.supported)
        self.assertTrue(any(r.startswith("weak_overlap") for r in v.reasons))

    def test_multi_chunk_evidence_union(self):
        v = self.verdict(Claim(
            "c1", "The gateway cache TTL is 300 seconds and Brotli "
            "compression is not enabled.", ("chunk:04", "chunk:07")))
        self.assertTrue(v.supported, v.reasons)

    def test_report_rate_and_abstention(self):
        claims = [
            Claim("ok", "The gateway cache TTL is 300 seconds.",
                  ("chunk:04",), critical=True),
            Claim("bad", "The gateway cache TTL is 600 seconds.",
                  ("chunk:04",), critical=True),
            Claim("minor", "Brotli compression is enabled on the gateway.",
                  ("chunk:07",)),
        ]
        report = verify_answer(claims, CHUNKS)
        self.assertAlmostEqual(report.grounding_rate, 1 / 3)
        self.assertTrue(report.abstain_recommended)
        self.assertEqual(report.unsupported_critical, ["bad"])

    def test_no_abstention_when_only_minor_claim_fails(self):
        claims = [Claim("minor", "Brotli compression is enabled on the "
                        "gateway.", ("chunk:07",))]
        report = verify_answer(claims, CHUNKS)
        self.assertFalse(report.abstain_recommended)

    def test_empty_answer_rate_is_one(self):
        report = verify_answer([], CHUNKS)
        self.assertEqual(report.grounding_rate, 1.0)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            verify_answer([], CHUNKS + CHUNKS[:1])
        with self.assertRaises(ValueError):
            verify_answer([Claim("a", "x."), Claim("a", "y.")], CHUNKS)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for PhishEye TLD reputation and trailing-dot normalization."""

import unittest
from phisheye.tld_intel import evaluate_tld_reputation, extract_tld


class TestTLDIntel(unittest.TestCase):
    def test_extract_tld_strips_trailing_dot_and_ignores_ip_literals(self):
        self.assertEqual(extract_tld("https://evil.zip./login"), "zip")
        self.assertEqual(extract_tld("192.168.1.1"), "")
        self.assertEqual(extract_tld("http://[::1]:8080/admin"), "")

    def test_evaluate_tld_reputation_detects_trailing_dot_risks(self):
        zip_rep = evaluate_tld_reputation("https://drop.zip./payload")
        self.assertEqual(zip_rep.tld, "zip")
        self.assertEqual(zip_rep.risk_level, "CRITICAL")

        short_rep = evaluate_tld_reputation("https://bit.ly./abc")
        self.assertTrue(short_rep.is_shortener)
        self.assertEqual(short_rep.risk_level, "SUSPICIOUS")

    def test_evaluate_trusted_tld(self):
        gov_rep = evaluate_tld_reputation("https://www.irs.gov/forms")
        self.assertEqual(gov_rep.tld, "gov")
        self.assertEqual(gov_rep.risk_level, "TRUSTED")


if __name__ == "__main__":
    unittest.main()

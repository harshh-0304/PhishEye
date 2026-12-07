import unittest

from phisheye.entropy import analyze_domain_entropy
from phisheye.extractor import URLFeatureExtractor
from phisheye.homograph import analyze_homograph
from phisheye.security import defang_url, is_defanged, refang_url
from phisheye.tld_intel import evaluate_tld_reputation
from phisheye.typosquat import check_typosquatting


class PhishEyeForensicsTests(unittest.TestCase):
    def test_ioc_defang_and_refang_roundtrip(self):
        raw = "https://secure.example.com/login"
        defanged = defang_url(raw)
        self.assertTrue(is_defanged(defanged))
        self.assertEqual(refang_url(defanged), raw)

    def test_subdomain_shortener_detection(self):
        res = evaluate_tld_reputation("https://www.bit.ly/3xY")
        self.assertTrue(res.is_shortener)
        self.assertEqual(res.shortener_name, "Bitly Link Shortener")

    def test_malformed_ipv6_url_does_not_raise(self):
        bad = "http://[::1"
        self.assertEqual(evaluate_tld_reputation(bad).tld, "")
        self.assertEqual(analyze_domain_entropy(bad).domain, "")
        self.assertEqual(analyze_homograph(bad).domain, "")
        self.assertFalse(check_typosquatting(bad).is_impersonating)

    def test_typosquat_and_homograph_detection(self):
        typo = check_typosquatting("https://paypa1.com/signin")
        self.assertTrue(typo.is_impersonating)
        self.assertEqual(typo.impersonated_brand, "paypal")

        homo = analyze_homograph("https://xn--pple-43d.com")
        self.assertTrue(homo.is_punycode)
        self.assertTrue(homo.is_homograph)

    def test_extractor_flags_mixed_case_redirect_query(self):
        features = URLFeatureExtractor().extract("https://example.com/login?Redirect=https://evil.com")
        self.assertEqual(features["Redirect"], 0)


if __name__ == "__main__":
    unittest.main()

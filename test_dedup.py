import unittest
from server import (
    jaro_winkler_distance,
    get_cosine_similarity,
    normalize_text,
    normalize_phone,
    normalize_address,
    generate_record_hash,
    evaluate_entry,
    DEFAULT_SETTINGS
)

class TestDeduplicationEngine(unittest.TestCase):
    
    def test_string_normalization(self):
        self.assertEqual(normalize_text("  John   Doe!  "), "john doe")
        self.assertEqual(normalize_text("jane.doe@example.com"), "jane.doeexample.com")
        self.assertEqual(normalize_text(""), "")
        
    def test_phone_normalization(self):
        self.assertEqual(normalize_phone("+1 (555) 019-2834", strip_country=True), "5550192834")
        self.assertEqual(normalize_phone("555.019.2834", strip_country=True), "5550192834")
        self.assertEqual(normalize_phone("12345", strip_country=True), "12345")
        
    def test_address_normalization(self):
        self.assertEqual(normalize_address("123 Main Street, Road 4"), "123 main st, rd 4")
        self.assertEqual(normalize_address("456 Broadway Avenue"), "456 broadway ave")
        self.assertEqual(normalize_address("P.O. Box 789"), "po box 789")
        
    def test_jaro_winkler_similarity(self):
        # Martha vs Marhta
        score1 = jaro_winkler_distance("martha", "marhta")
        self.assertAlmostEqual(score1, 0.961, places=3)
        
        # Dixon vs Dicksonx
        score2 = jaro_winkler_distance("dixon", "dicksonx")
        self.assertAlmostEqual(score2, 0.813, places=3)
        
        # Completely different
        score3 = jaro_winkler_distance("abcde", "fghij")
        self.assertEqual(score3, 0.0)
        
        # Identical
        score4 = jaro_winkler_distance("testing", "testing")
        self.assertEqual(score4, 1.0)
        
    def test_cosine_similarity(self):
        # High overlap
        sim1 = get_cosine_similarity("123 main st apt 4", "123 main st apartment 4")
        self.assertGreater(sim1, 0.7)
        
        # Low overlap
        sim2 = get_cosine_similarity("123 main st", "999 broadway ave")
        self.assertLess(sim2, 0.3)
        
        # Identical
        sim3 = get_cosine_similarity("hello world text", "hello world text")
        self.assertAlmostEqual(sim3, 1.0, places=5)

        
    def test_exact_hash(self):
        h1 = generate_record_hash("john doe", "john@example.com", "5550192834", "123 main st")
        h2 = generate_record_hash("john doe", "john@example.com", "5550192834", "123 main st")
        h3 = generate_record_hash("john doe", "john@example.org", "5550192834", "123 main st")
        
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        
    def test_evaluate_entry_unique(self):
        db = []
        entry = {
            "name": "Alice Cooper",
            "email": "alice@example.com",
            "phone": "5551112222",
            "address": "123 Rock Road"
        }
        res = evaluate_entry(entry, DEFAULT_SETTINGS, db)
        self.assertEqual(res["status"], "UNIQUE")
        
    def test_evaluate_entry_exact_duplicate(self):
        # Prepopulate db with identical hash record
        db = [{
            "id": "1",
            "name": "Alice Cooper",
            "email": "alice@example.com",
            "phone": "5551112222",
            "address": "123 Rock Road",
            "normalized": {
                "name": "alice cooper",
                "email": "aliceexample.com",
                "phone": "5551112222",
                "address": "123 rock rd"
            },
            "hash": generate_record_hash("alice cooper", "aliceexample.com", "5551112222", "123 rock rd")
        }]
        
        entry = {
            "name": "Alice Cooper",
            "email": "alice@example.com",
            "phone": "555-111-2222",
            "address": "123 Rock Road"
        }
        res = evaluate_entry(entry, DEFAULT_SETTINGS, db)
        self.assertEqual(res["status"], "DUPLICATE")
        self.assertEqual(res["reason"], "Exact hash match in database.")
        
    def test_evaluate_entry_false_positive(self):
        # Two people with same name, completely different emails and phones
        db = [{
            "id": "1",
            "name": "John Smith",
            "email": "john.smith@gmail.com",
            "phone": "5556667777",
            "address": "100 Broadway",
            "normalized": {
                "name": "john smith",
                "email": "john.smithgmail.com",
                "phone": "5556667777",
                "address": "100 broadway"
            },
            "hash": generate_record_hash("john smith", "john.smithgmail.com", "5556667777", "100 broadway")
        }]
        
        entry = {
            "name": "John Smith",
            "email": "smith.john@yahoo.com",
            "phone": "4443332222",
            "address": "900 Sunset Boulevard"
        }
        res = evaluate_entry(entry, DEFAULT_SETTINGS, db)
        # Should classify as UNIQUE (since it detects it as a False Positive duplicate, representing a different person with same name)
        self.assertEqual(res["status"], "UNIQUE")
        self.assertIn("False Positive", res["trace"]["rules_applied"][0])

    def test_evaluate_entry_conflict(self):
        # Same email, completely different name (possible family sharing or typo)
        db = [{
            "id": "1",
            "name": "John Smith",
            "email": "smithfamily@gmail.com",
            "phone": "5556667777",
            "address": "100 Broadway",
            "normalized": {
                "name": "john smith",
                "email": "smithfamilygmail.com",
                "phone": "5556667777",
                "address": "100 broadway"
            },
            "hash": generate_record_hash("john smith", "smithfamilygmail.com", "5556667777", "100 broadway")
        }]
        
        entry = {
            "name": "Margaret Smith",
            "email": "smithfamily@gmail.com",
            "phone": "555-666-7777",
            "address": "100 Broadway"
        }
        res = evaluate_entry(entry, DEFAULT_SETTINGS, db)
        self.assertEqual(res["status"], "CONFLICT")
        self.assertIn("Shared contact details", res["reason"])

if __name__ == "__main__":
    unittest.main()

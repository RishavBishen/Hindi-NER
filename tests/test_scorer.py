import unittest
from src.common import bio_to_json, normalize_bio, sentence_key
from src.scorer import parse_prediction, evaluate_predictions

class TestScorer(unittest.TestCase):
    def test_bio(self):
        self.assertEqual(bio_to_json(["अरविंद","कुमार","गए"],["B-PER","I-PER","O"]),
                         {"entities":[{"text":"अरविंद कुमार","type":"PER"}]})
        self.assertEqual(normalize_bio(["I-ORG","I-ORG","O","I-LOC"]),
                         ["B-ORG","I-ORG","O","B-LOC"])
        self.assertEqual(sentence_key(["पटना","  शहर"]),sentence_key(["पटना","शहर"]))

    def test_json(self):
        self.assertEqual(parse_prediction('{"entities":[]}'),([],True))
        for raw in ('oops','[]','{"entities":[{"text":"","type":"PER"}]}',
                    '{"entities":[{"text":"पटना","type":"OTHER"}]}','{"entities":[],"notes":1}'):
            self.assertEqual(parse_prediction(raw),([],False))

    def test_duplicates_and_invalid(self):
        gold={"text":"पटना","type":"LOC"}
        data=[{"gold":{"entities":[gold,gold]}},{"gold":{"entities":[gold]}}]
        results=evaluate_predictions(data,['{"entities":[{"text":"पटना","type":"LOC"}]}','bad'])
        self.assertEqual(results["Overall"]["precision"],1)
        self.assertAlmostEqual(results["Overall"]["recall"],1/3)
        self.assertAlmostEqual(results["Overall"]["f1"],0.5)
        self.assertAlmostEqual(results["invalid_json_rate"],0.5)

if __name__=="__main__":
    unittest.main()

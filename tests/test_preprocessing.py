import unittest

from src.preprocessing import Preprocessor, stem


class PreprocessingTests(unittest.TestCase):
    def test_rules_and_technical_tokens(self):
        pipeline = Preprocessor()
        self.assertEqual(pipeline.tokenize("The PROGRAMMING studies, C++ C# COVID19 and images!"),
                         ["program", "study", "c++", "c#", "covid19", "imag"])
        self.assertEqual(stem("processing"), "process")
        self.assertEqual(stem("learning"), "learn")
        self.assertEqual(stem("classes"), "class")

    def test_empty_and_readable_forms(self):
        pipeline = Preprocessor()
        self.assertEqual(pipeline.tokenize("the and ... 123"), [])
        tokens, surfaces = pipeline.process("Learning learning")
        self.assertEqual(tokens, ["learn", "learn"])
        self.assertEqual(surfaces["learn"], "learning")
        self.assertEqual(pipeline.process("ＡＩ images"), pipeline.process("AI images"))

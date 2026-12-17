import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import math_utils as mu


class TestMathUtils(unittest.TestCase):
    def test_extract_boxed_nested(self):
        self.assertEqual(mu.extract_boxed(r'Therefore \boxed{\frac{\sqrt{3}}{2}}.'), r'\frac{\sqrt{3}}{2}')
        self.assertEqual(mu.extract_boxed(r'First \boxed{1}, then \boxed{-42}.'), '-42')
        self.assertEqual(mu.extract_boxed('No boxed answer here'), '')

    def test_strip_boxed_answers_and_skeleton(self):
        sol = r'Sure! Let x = 2. By AM-GM we get \boxed{\frac{\sqrt{3}}{2}}.'
        skel = mu.extract_strategy_skeleton(sol)
        self.assertIn('[ANS]', skel)
        self.assertNotIn('\\boxed', skel)
        self.assertNotIn('\\sqrt{3}', skel)
        self.assertIn('AM-GM', skel)

    def test_strip_multiple_boxed_and_think_tags(self):
        sol = r'<think>scratch</think>Step 1: \boxed{42} and check \boxed{x^{2}+1}.'
        skel = mu.extract_strategy_skeleton(sol)
        self.assertNotIn('<think>', skel)
        self.assertNotIn('42', skel)
        self.assertNotIn('x^{2}+1', skel)
        self.assertEqual(skel.count('[ANS]'), 2)

    def test_extract_answer_decimals_and_negatives(self):
        self.assertEqual(mu.extract_answer('So the final answer: 0.75.'), '0.75')
        self.assertEqual(mu.extract_answer('Therefore, the answer is -3.14!'), '-3.14')
        self.assertEqual(mu.extract_answer('Final Answer: $\\frac{1}{2}$'), r'\frac{1}{2}')

    def test_is_math_correct_exact_and_symbolic(self):
        self.assertEqual(mu.is_math_correct(r'Answer is \boxed{42}', '42'), 1.0)
        self.assertEqual(mu.is_math_correct('Final Answer: 0.75.', '0.75'), 1.0)
        self.assertEqual(mu.is_math_correct(r'Answer is \boxed{41}', '42'), 0.0)
        if mu.parse is not None and mu.verify is not None:
            self.assertEqual(mu.is_math_correct(r'Thus \boxed{\frac{2}{4}}', r'\frac{1}{2}'), 1.0)
            self.assertEqual(mu.is_math_correct(r'Thus \boxed{\sqrt{8}}', r'2\sqrt{2}'), 1.0)
            self.assertEqual(mu.is_math_correct(r'Thus \boxed{\frac{1}{\sqrt{2}}}', r'\frac{\sqrt{2}}{2}'), 1.0)


if __name__ == '__main__':
    unittest.main()

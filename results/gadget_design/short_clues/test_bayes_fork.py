import json
import math
import os
import time
import zlib
import lzma
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 32 multi-step math problems with exact first-error step index balanced across steps 0, 1, 2, 3 (8 each).
# Every crux is strictly answer-free (verified by assertion below) and <= 20 words.
PROBLEMS = [
    # --- err_idx = 0 (8 problems) ---
    {
        "id": 0,
        "problem": "Find the sum of all integers n such that n^2 - 5n + 6 = 0.",
        "steps_wrong": [
            "Factor the quadratic as (n + 2)(n + 3) = 0.",
            "Setting each factor to zero gives n = -2 and n = -3.",
            "Adding the two roots gives -2 + (-3) = -5.",
            "Therefore, the final answer is -5.",
        ],
        "step_fix": "Factor the quadratic as (n - 2)(n - 3) = 0.",
        "err_idx": 0,
        "crux": "Because the linear term is negative and constant positive, both factors use subtraction.",
        "answer": "5",
    },
    {
        "id": 1,
        "problem": "How many distinct permutations are there of the letters in the word LEVEL?",
        "steps_wrong": [
            "There are 5 letters, so the total number of permutations is 5! = 120.",
            "Since no adjustment is needed, we keep 120.",
            "Checking the count gives 120 distinct words.",
            "Therefore, the final answer is 120.",
        ],
        "step_fix": "There are 5 letters with two L's and two E's, so divide 5! by 2! * 2!.",
        "err_idx": 0,
        "crux": "Divide 5! by the factorials of the repeated letter counts (two L's and two E's).",
        "answer": "30",
    },
    {
        "id": 2,
        "problem": "A rectangle has perimeter 26 and width 5. What is its area?",
        "steps_wrong": [
            "The perimeter equals length plus width, so length + 5 = 26 and length = 21.",
            "Now multiply length by width to find the area.",
            "The area is 21 * 5 = 105.",
            "Therefore, the final answer is 105.",
        ],
        "step_fix": "The perimeter equals 2*(length + width), so length + 5 = 13 and length = 8.",
        "err_idx": 0,
        "crux": "Perimeter of a rectangle is twice the sum of length and width, not just their sum.",
        "answer": "40",
    },
    {
        "id": 3,
        "problem": "What is the remainder when 7^100 is divided by 6?",
        "steps_wrong": [
            "Notice that 7 is congruent to 2 modulo 6.",
            "Thus 7^100 is congruent to 2^100 modulo 6.",
            "Since 2^100 mod 6 is 4, the remainder is 4.",
            "Therefore, the final answer is 4.",
        ],
        "step_fix": "Notice that 7 is congruent to 1 modulo 6.",
        "err_idx": 0,
        "crux": "Reduce the base modulo the divisor first by subtracting the divisor from the base.",
        "answer": "1",
    },
    {
        "id": 4,
        "problem": "Compute the sum of the interior angles of a regular hexagon in degrees.",
        "steps_wrong": [
            "Use the polygon angle formula n * 180 for n = 6 sides.",
            "Substituting n = 6 gives 6 * 180.",
            "Evaluating the product yields 1080 degrees.",
            "Therefore, the final answer is 1080.",
        ],
        "step_fix": "Use the polygon angle formula (n - 2) * 180 for n = 6 sides.",
        "err_idx": 0,
        "crux": "The interior angle sum formula for an n-gon is (n - 2) * 180, not n * 180.",
        "answer": "720",
    },
    {
        "id": 5,
        "problem": "If 3x - 7 = 2x + 5, what is the value of 2x?",
        "steps_wrong": [
            "Subtract 2x from both sides and subtract 7 from 5 to get x = -2.",
            "Now we need to evaluate 2x.",
            "Multiplying gives 2 * (-2) = -4.",
            "Therefore, the final answer is -4.",
        ],
        "step_fix": "Subtract 2x from both sides and add 7 to both sides to get x = 12.",
        "err_idx": 0,
        "crux": "To move -7 across the equals sign, add 7 to both sides rather than subtracting.",
        "answer": "24",
    },
    {
        "id": 6,
        "problem": "A fair six-sided die is rolled twice. What is the probability that both rolls show a 6? Express as 1/N and give N.",
        "steps_wrong": [
            "Each roll has probability 1/6, so add them: 1/6 + 1/6 = 1/3.",
            "This gives probability 1/3 for both rolls being 6.",
            "Matching to 1/N yields N = 3.",
            "Therefore, the final answer is 3.",
        ],
        "step_fix": "Each roll is independent with probability 1/6, so multiply them: (1/6)*(1/6) = 1/36.",
        "err_idx": 0,
        "crux": "For two independent events both happening, multiply their probabilities instead of adding.",
        "answer": "36",
    },
    {
        "id": 7,
        "problem": "Find the hypotenuse of a right triangle with legs 9 and 12.",
        "steps_wrong": [
            "By the triangle relation, c = a + b = 9 + 12 = 21.",
            "So the hypotenuse has length 21.",
            "Checking units, the side length is 21.",
            "Therefore, the final answer is 21.",
        ],
        "step_fix": "By the Pythagorean theorem, c^2 = 9^2 + 12^2 = 81 + 144 = 225.",
        "err_idx": 0,
        "crux": "Use the Pythagorean theorem: square both legs, add the squares, then take the square root.",
        "answer": "15",
    },

    # --- err_idx = 1 (8 problems) ---
    {
        "id": 8,
        "problem": "How many positive integers n <= 100 are divisible by 4 or 6?",
        "steps_wrong": [
            "There are floor(100/4) = 25 multiples of 4 and floor(100/6) = 16 multiples of 6.",
            "The numbers counted twice are multiples of 4 * 6 = 24, so there are floor(100/24) = 4 of them.",
            "By inclusion-exclusion, the count is 25 + 16 - 4 = 37.",
            "Therefore, the final answer is 37.",
        ],
        "step_fix": "The numbers counted twice are multiples of lcm(4, 6) = 12, so there are floor(100/12) = 8 of them.",
        "err_idx": 1,
        "crux": "The overlap of multiples of 4 and 6 is multiples of lcm(4,6) = 12, not 4*6 = 24.",
        "answer": "33",
    },
    {
        "id": 9,
        "problem": "Solve for the positive real number x: (x - 1)^2 = 16, then find x^2.",
        "steps_wrong": [
            "Take the square root of both sides to get x - 1 = 4 or x - 1 = -4.",
            "Solving for the positive root gives x = 3.",
            "Squaring x yields 3^2 = 9.",
            "Therefore, the final answer is 9.",
        ],
        "step_fix": "Solving x - 1 = 4 for the positive root gives x = 5.",
        "err_idx": 1,
        "crux": "From x - 1 = 4, add 1 to 4 rather than subtracting 1.",
        "answer": "25",
    },
    {
        "id": 10,
        "problem": "A jacket costs $80. Its price increases by 25%, then decreases by 20%. What is the final price?",
        "steps_wrong": [
            "First compute the 25% increase: 80 * 1.25 = 100.",
            "Now apply a 20% decrease by subtracting 20% of the original 80, which is 16, leaving 100 - 16 = 84.",
            "Thus the new price after both changes is 84 dollars.",
            "Therefore, the final answer is 84.",
        ],
        "step_fix": "Now apply a 20% decrease to the new price 100: 100 * 0.80 = 80.",
        "err_idx": 1,
        "crux": "The 20% decrease applies to the increased price (100), not the original price.",
        "answer": "80",
    },
    {
        "id": 11,
        "problem": "Find the sum of the first 10 positive even integers.",
        "steps_wrong": [
            "The first 10 positive even integers are 2, 4, 6, ..., 20.",
            "Using the arithmetic series formula, the sum is 10 * (2 + 20) = 220.",
            "So the total of all ten even numbers is 220.",
            "Therefore, the final answer is 220.",
        ],
        "step_fix": "Using the arithmetic series formula, the sum is (10 / 2) * (2 + 20) = 5 * 22 = 110.",
        "err_idx": 1,
        "crux": "Remember to divide by 2 in the arithmetic series sum formula n*(first + last)/2.",
        "answer": "110",
    },
    {
        "id": 12,
        "problem": "What is the area of a triangle with vertices (0,0), (6,0), and (2,5)?",
        "steps_wrong": [
            "The base along the x-axis from (0,0) to (6,0) has length 6, and the height is 5.",
            "Multiply base by height to get 6 * 5 = 30.",
            "So the enclosed area of the triangle is 30.",
            "Therefore, the final answer is 30.",
        ],
        "step_fix": "Multiply half the base by the height to get (1/2) * 6 * 5 = 15.",
        "err_idx": 1,
        "crux": "The area of a triangle is half of base times height, not base times height.",
        "answer": "15",
    },
    {
        "id": 13,
        "problem": "If log_2(x) = 3 and log_2(y) = 5, find log_2(x * y) + 1.",
        "steps_wrong": [
            "We are given log_2(x) = 3 and log_2(y) = 5.",
            "By logarithm rules, log_2(x * y) = log_2(x) * log_2(y) = 3 * 5 = 15.",
            "Adding 1 gives 15 + 1 = 16.",
            "Therefore, the final answer is 16.",
        ],
        "step_fix": "By logarithm rules, log_2(x * y) = log_2(x) + log_2(y) = 3 + 5 = 8.",
        "err_idx": 1,
        "crux": "The logarithm of a product equals the sum of the logarithms, not their product.",
        "answer": "9",
    },
    {
        "id": 14,
        "problem": "How many subsets of {1, 2, 3, 4} have at least one element?",
        "steps_wrong": [
            "A set with 4 elements has 2^4 = 16 total subsets.",
            "To exclude the empty set and the full set, subtract 2 to get 16 - 2 = 14.",
            "So there are 14 nonempty subsets.",
            "Therefore, the final answer is 14.",
        ],
        "step_fix": "To exclude only the empty set, subtract 1 to get 16 - 1 = 15.",
        "err_idx": 1,
        "crux": "The full set has at least one element, so only exclude the empty set (subtract 1).",
        "answer": "15",
    },
    {
        "id": 15,
        "problem": "A train travels 60 miles at 30 mph and returns 60 miles at 60 mph. What is the average speed in mph?",
        "steps_wrong": [
            "The total distance for the round trip is 60 + 60 = 120 miles.",
            "Take the arithmetic mean of the two speeds: (30 + 60) / 2 = 45 mph.",
            "So the average speed over the round trip is 45 mph.",
            "Therefore, the final answer is 45.",
        ],
        "step_fix": "Total time is 60/30 + 60/60 = 2 + 1 = 3 hours, so average speed is 120/3 = 40 mph.",
        "err_idx": 1,
        "crux": "Average speed is total distance divided by total time (harmonic mean), not arithmetic mean of speeds.",
        "answer": "40",
    },

    # --- err_idx = 2 (8 problems) ---
    {
        "id": 16,
        "problem": "Find the sum of all positive divisors of 12.",
        "steps_wrong": [
            "Factor 12 into primes: 12 = 2^2 * 3.",
            "List the divisors of 12: 1, 2, 3, 4, 6, 12.",
            "Sum the proper divisors only: 1 + 2 + 3 + 4 + 6 = 16.",
            "Therefore, the final answer is 16.",
        ],
        "step_fix": "Sum all six positive divisors including 12 itself: 1 + 2 + 3 + 4 + 6 + 12 = 28.",
        "err_idx": 2,
        "crux": "Include the number 12 itself when summing all positive divisors, not just proper divisors.",
        "answer": "28",
    },
    {
        "id": 17,
        "problem": "If a + b = 7 and ab = 10, find a^2 + b^2.",
        "steps_wrong": [
            "Start with the identity (a + b)^2 = a^2 + 2ab + b^2.",
            "Substitute a + b = 7 to get (a + b)^2 = 49.",
            "Rearranging gives a^2 + b^2 = 49 - ab = 49 - 10 = 39.",
            "Therefore, the final answer is 39.",
        ],
        "step_fix": "Rearranging gives a^2 + b^2 = 49 - 2ab = 49 - 20 = 29.",
        "err_idx": 2,
        "crux": "Subtract 2ab (not just ab) from (a + b)^2 to isolate a^2 + b^2.",
        "answer": "29",
    },
    {
        "id": 18,
        "problem": "How many positive integers n <= 50 satisfy n^2 + 1 is divisible by 5?",
        "steps_wrong": [
            "Test residues n mod 5: 0^2+1=1, 1^2+1=2, 2^2+1=5, 3^2+1=10, 4^2+1=17.",
            "We need n^2 + 1 to be a multiple of 5.",
            "Only n = 2 mod 5 works, giving 50 / 5 = 10 solutions.",
            "Therefore, the final answer is 10.",
        ],
        "step_fix": "Both n = 2 mod 5 and n = 3 mod 5 work, giving 2 * (50 / 5) = 20 solutions.",
        "err_idx": 2,
        "crux": "Check every residue mod 5: both n = 2 and n = 3 work, not just one.",
        "answer": "20",
    },
    {
        "id": 19,
        "problem": "A circle has circumference 10*pi. What is its area divided by pi?",
        "steps_wrong": [
            "The circumference formula is C = 2 * pi * r.",
            "Setting 2 * pi * r = 10 * pi gives radius r = 5.",
            "Using the area formula A = 2 * pi * r^2 gives 50 * pi, so A/pi = 50.",
            "Therefore, the final answer is 50.",
        ],
        "step_fix": "Using the area formula A = pi * r^2 gives 25 * pi, so A/pi = 25.",
        "err_idx": 2,
        "crux": "The area of a circle is pi * r^2 without an extra factor of 2.",
        "answer": "25",
    },
    {
        "id": 20,
        "problem": "Find the number of ways to choose a committee of 2 people from 6 people.",
        "steps_wrong": [
            "We want to select 2 people out of 6 where order does not matter.",
            "There are 6 choices for the first person and 5 for the second.",
            "Multiplying gives 6 * 5 = 30 committees.",
            "Therefore, the final answer is 30.",
        ],
        "step_fix": "Since order does not matter, divide by 2! to get (6 * 5) / 2 = 15 committees.",
        "err_idx": 2,
        "crux": "Because committee order does not matter, divide the ordered pairs 6*5 by 2!.",
        "answer": "15",
    },
    {
        "id": 21,
        "problem": "Solve the system x + y = 11 and x - y = 3, then compute x * y.",
        "steps_wrong": [
            "Add the two equations: 2x = 14, so x = 7.",
            "Substitute x = 7 into x + y = 11 to get y = 4.",
            "Wait, we were asked for x + y, wait no, compute x * y = 7 + 4 = 11.",
            "Therefore, the final answer is 11.",
        ],
        "step_fix": "Now multiply x and y to obtain x * y = 7 * 4 = 28.",
        "err_idx": 2,
        "crux": "The final step requires multiplying x and y together, not adding them.",
        "answer": "28",
    },
    {
        "id": 22,
        "problem": "What is the units digit of 3^13?",
        "steps_wrong": [
            "Powers of 3 have units digits repeating in a cycle of length 4: 3, 9, 7, 1.",
            "Divide the exponent 13 by 4: 13 = 4 * 3 + 1, so the remainder is 1.",
            "Remainder 1 corresponds to the second entry in the cycle, which is 9.",
            "Therefore, the final answer is 9.",
        ],
        "step_fix": "Remainder 1 corresponds to the first entry in the cycle (3^1), which is 3.",
        "err_idx": 2,
        "crux": "Remainder 1 maps to the first entry of the four-term cycle, not the second.",
        "answer": "3",
    },
    {
        "id": 23,
        "problem": "A cube has surface area 54. What is its volume?",
        "steps_wrong": [
            "A cube has 6 congruent square faces, so 6 * s^2 = 54.",
            "Dividing by 6 gives s^2 = 9, so side length s = 3.",
            "The volume of the cube is 3 * s^2 = 3 * 9 = 27? Wait no, 6 * 3 = 18.",
            "Therefore, the final answer is 18.",
        ],
        "step_fix": "The volume of the cube is s^3 = 3^3 = 27.",
        "err_idx": 2,
        "crux": "Volume of a cube is side length cubed (s^3), not 6 times the side length.",
        "answer": "27",
    },

    # --- err_idx = 3 (8 problems) ---
    {
        "id": 24,
        "problem": "If 5x = 35, what is the value of x + 10?",
        "steps_wrong": [
            "Start from the equation 5x = 35.",
            "Divide both sides by 5 to find x = 7.",
            "Check: 5 * 7 = 35, which matches the equation.",
            "Therefore, the final answer is 7.",
        ],
        "step_fix": "Add 10 to x = 7 to get x + 10 = 17, so the final answer is 17.",
        "err_idx": 3,
        "crux": "The question asks for x + 10, not x alone; add 10 after solving for x.",
        "answer": "17",
    },
    {
        "id": 25,
        "problem": "Two angles of a triangle are 40 degrees and 65 degrees. What is the exterior angle at the third vertex?",
        "steps_wrong": [
            "The angles of a triangle sum to 180 degrees.",
            "Add the two given angles: 40 + 65 = 105 degrees.",
            "The third interior angle is 180 - 105 = 75 degrees.",
            "Therefore, the final answer is 75.",
        ],
        "step_fix": "The exterior angle at the third vertex is 180 - 75 = 105, so the final answer is 105.",
        "err_idx": 3,
        "crux": "Return the exterior angle (180 minus the third interior angle), not the interior angle.",
        "answer": "105",
    },
    {
        "id": 26,
        "problem": "Alice has twice as many apples as Bob. Together they have 27 apples. How many apples does Alice have?",
        "steps_wrong": [
            "Let Bob have b apples, so Alice has 2b apples.",
            "Their total is b + 2b = 3b = 27.",
            "Dividing by 3 gives b = 9 apples for Bob.",
            "Therefore, the final answer is 9.",
        ],
        "step_fix": "Alice has 2b = 2 * 9 = 18 apples, so the final answer is 18.",
        "err_idx": 3,
        "crux": "The question asks for Alice's count (2b), not Bob's count (b).",
        "answer": "18",
    },
    {
        "id": 27,
        "problem": "What is the largest prime factor of 84?",
        "steps_wrong": [
            "Divide 84 by 2 repeatedly: 84 = 2 * 42 = 4 * 21.",
            "Factor 21 as 3 * 7.",
            "So the prime factorization is 84 = 2^2 * 3 * 7.",
            "Therefore, the final answer is 21.",
        ],
        "step_fix": "The prime factors are 2, 3, and 7, so the largest prime factor is 7.",
        "err_idx": 3,
        "crux": "Pick the largest prime from the prime factorization; composite divisors do not count.",
        "answer": "7",
    },
    {
        "id": 28,
        "problem": "A store sells pens at $3 each. How much change do you get from a $20 bill if you buy 4 pens?",
        "steps_wrong": [
            "Each pen costs 3 dollars and you buy 4 pens.",
            "The total cost of the pens is 4 * 3 = 12 dollars.",
            "Check that 12 is less than the 20 dollar bill.",
            "Therefore, the final answer is 12.",
        ],
        "step_fix": "Subtract the cost from 20: 20 - 12 = 8, so the final answer is 8.",
        "err_idx": 3,
        "crux": "The question asks for the change from $20, so subtract the total cost from 20.",
        "answer": "8",
    },
    {
        "id": 29,
        "problem": "Find the sum of the coordinates of the midpoint between (2, 4) and (8, 10).",
        "steps_wrong": [
            "The x-coordinate of the midpoint is (2 + 8) / 2 = 5.",
            "The y-coordinate of the midpoint is (4 + 10) / 2 = 7.",
            "So the midpoint is (5, 7).",
            "Therefore, the final answer is 5.",
        ],
        "step_fix": "Sum both midpoint coordinates: 5 + 7 = 12, so the final answer is 12.",
        "err_idx": 3,
        "crux": "Add the x-coordinate and y-coordinate of the midpoint together at the end.",
        "answer": "12",
    },
    {
        "id": 30,
        "problem": "If 2^k = 32, what is k^2?",
        "steps_wrong": [
            "List powers of 2: 2^1=2, 2^2=4, 2^3=8, 2^4=16, 2^5=32.",
            "Comparing exponents gives k = 5.",
            "Verify: 2^5 = 32 is exact.",
            "Therefore, the final answer is 5.",
        ],
        "step_fix": "Squaring k gives 5^2 = 25, so the final answer is 25.",
        "err_idx": 3,
        "crux": "The question asks for k^2, not k; square k in the final step.",
        "answer": "25",
    },
    {
        "id": 31,
        "problem": "What is the probability of NOT rolling a 1 on a fair six-sided die? Express as p/6 and give p.",
        "steps_wrong": [
            "There are 6 equally likely outcomes on the die: 1, 2, 3, 4, 5, 6.",
            "Only 1 outcome is a 1, so the probability of rolling a 1 is 1/6.",
            "Matching 1/6 to p/6 gives 1.",
            "Therefore, the final answer is 1.",
        ],
        "step_fix": "The complement probability of NOT rolling a 1 is 1 - 1/6 = 5/6, so the final answer is 5.",
        "err_idx": 3,
        "crux": "Take the complement (NOT rolling a 1), subtracting 1/6 from 1.",
        "answer": "5",
    },
]

# Sanity check: NO crux leaks the exact final answer token (as standalone word/number)
for p in PROBLEMS:
    import re
    ans = p["answer"]
    # check standalone token match
    assert not re.search(rf"(?<![0-9A-Za-z]){re.escape(ans)}(?![0-9A-Za-z])", p["crux"]), (
        f"Crux leaks answer on id={p['id']}: ans={ans}, crux={p['crux']}"
    )
    assert len(p["crux"].split()) <= 20, f"Crux too long on id={p['id']}"


def get_token_logprobs_and_ent(model, tokenizer, prefix_text, step_texts):
    """Compute per-token log-prob and next-token entropy for each step in step_texts given prefix_text."""
    full_text = prefix_text
    char_spans = []
    for s in step_texts:
        start = len(full_text)
        sep = " " if (full_text and not full_text.endswith(("\n", " "))) else ""
        full_text = full_text + sep + s
        char_spans.append((start + len(sep), len(full_text)))

    enc = tokenizer(full_text, return_offsets_mapping=True, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"][0].tolist()

    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0]  # [L, V]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)  # predicts token t+1
    target_ids = input_ids[0, 1:]
    tok_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).numpy()
    probs = log_probs.exp()
    tok_ent = -(probs * log_probs).sum(dim=-1).numpy()

    # Map tokens (index i in 1..L-1 corresponds to tok_lp[i-1]) into step buckets
    step_lps = [[] for _ in step_texts]
    step_ents = [[] for _ in step_texts]
    for tok_idx in range(1, len(offsets)):
        c_start, c_end = offsets[tok_idx]
        if c_end <= c_start:
            continue
        mid = 0.5 * (c_start + c_end)
        for s_i, (a, b) in enumerate(char_spans):
            if a <= mid <= b:
                step_lps[s_i].append(float(tok_lp[tok_idx - 1]))
                step_ents[s_i].append(float(tok_ent[tok_idx - 1]))
                break
    return step_lps, step_ents


def step_logprob(model, tokenizer, prefix_text, continuation_text):
    """Total and mean log-prob of continuation_text given prefix_text."""
    sep = " " if (prefix_text and not prefix_text.endswith(("\n", " "))) else ""
    full = prefix_text + sep + continuation_text
    start_char = len(prefix_text) + len(sep)
    enc = tokenizer(full, return_offsets_mapping=True, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"][0].tolist()
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    target_ids = input_ids[0, 1:]
    tok_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).numpy()
    vals = []
    for tok_idx in range(1, len(offsets)):
        c_start, c_end = offsets[tok_idx]
        if c_end > c_start and 0.5 * (c_start + c_end) >= start_char:
            vals.append(float(tok_lp[tok_idx - 1]))
    return float(np.sum(vals)), float(np.mean(vals)) if vals else 0.0


def eval_model(model_path, name):
    t0 = time.time()
    print(f"\n=== Evaluating {name} ({model_path}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model.eval()

    modes = ["crux", "answer_only", "wrong_crux"]
    loc_hits = {m: {"mean": 0, "max": 0, "sum_pos": 0, "delta_x_ent": 0} for m in modes}
    ent_only_hits = 0
    snr_err_vs_pre = {m: [] for m in modes}
    snr_err_vs_all_other = {m: [] for m in modes}
    answer_step_pred = {m: 0 for m in modes}  # how often it picks step 3 (final answer)
    repair_margin_lift_mean = {m: [] for m in modes}  # lift in mean_lp(fix) - mean_lp(wrong) at true err_idx
    repair_margin_lift_sum = {m: [] for m in modes}
    repair_flip_wins = {m: 0 for m in modes}  # positive lift count
    base_prefers_fix = 0
    cond_prefers_fix = {m: 0 for m in modes}

    n = len(PROBLEMS)
    for idx, p in enumerate(PROBLEMS):
        err_i = p["err_idx"]
        wrong_crux = PROBLEMS[(idx + 7) % n]["crux"]

        base_prefix = f"Problem: {p['problem']}\nSolution:"
        cond_prefixes = {
            "crux": f"Problem: {p['problem']}\nHint: {p['crux']}\nSolution:",
            "answer_only": f"Problem: {p['problem']}\nFinal answer: {p['answer']}\nSolution:",
            "wrong_crux": f"Problem: {p['problem']}\nHint: {wrong_crux}\nSolution:",
        }

        base_lps, base_ents = get_token_logprobs_and_ent(model, tokenizer, base_prefix, p["steps_wrong"])
        # Entropy-only baseline
        ent_means = [np.mean(e) if e else -1e9 for e in base_ents]
        if int(np.argmax(ent_means)) == err_i:
            ent_only_hits += 1

        # Also check repair margin at cut point err_i
        clean_prefix_steps = " ".join(p["steps_wrong"][:err_i])
        base_cut = base_prefix + (" " + clean_prefix_steps if clean_prefix_steps else "")
        _, base_fix_m = step_logprob(model, tokenizer, base_cut, p["step_fix"])
        _, base_wrg_m = step_logprob(model, tokenizer, base_cut, p["steps_wrong"][err_i])
        base_fix_s, _ = step_logprob(model, tokenizer, base_cut, p["step_fix"])
        base_wrg_s, _ = step_logprob(model, tokenizer, base_cut, p["steps_wrong"][err_i])
        base_margin_m = base_fix_m - base_wrg_m
        base_margin_s = base_fix_s - base_wrg_s
        if base_margin_m > 0:
            base_prefers_fix += 1

        for m in modes:
            cond_lps, _ = get_token_logprobs_and_ent(model, tokenizer, cond_prefixes[m], p["steps_wrong"])
            # Align token lengths per step safely (should match identically because offsets inside steps are identical)
            step_mean_d, step_max_d, step_sumpos_d, step_dxe = [], [], [], []
            for s_i in range(4):
                L = min(len(base_lps[s_i]), len(cond_lps[s_i]))
                if L == 0:
                    step_mean_d.append(-1e9)
                    step_max_d.append(-1e9)
                    step_sumpos_d.append(-1e9)
                    step_dxe.append(-1e9)
                    continue
                b_arr = np.array(base_lps[s_i][:L])
                c_arr = np.array(cond_lps[s_i][:L])
                e_arr = np.array(base_ents[s_i][:L])
                delta = b_arr - c_arr  # >0 means crux makes wrong token LESS likely (surprise / contradiction)
                step_mean_d.append(float(np.mean(delta)))
                step_max_d.append(float(np.max(delta)))
                step_sumpos_d.append(float(np.sum(np.maximum(0.0, delta))))
                step_dxe.append(float(np.mean(np.maximum(0.0, delta) * e_arr)))

            if int(np.argmax(step_mean_d)) == err_i:
                loc_hits[m]["mean"] += 1
            if int(np.argmax(step_max_d)) == err_i:
                loc_hits[m]["max"] += 1
            if int(np.argmax(step_sumpos_d)) == err_i:
                loc_hits[m]["sum_pos"] += 1
            if int(np.argmax(step_dxe)) == err_i:
                loc_hits[m]["delta_x_ent"] += 1
            if int(np.argmax(step_mean_d)) == 3:
                answer_step_pred[m] += 1

            other_vals = [step_mean_d[j] for j in range(4) if j != err_i]
            snr_err_vs_all_other[m].append(step_mean_d[err_i] - float(np.mean(other_vals)))
            if err_i > 0:
                pre_vals = [step_mean_d[j] for j in range(err_i)]
                snr_err_vs_pre[m].append(step_mean_d[err_i] - float(np.mean(pre_vals)))

            # Repair margin lift at cut point err_i
            cond_cut = cond_prefixes[m] + (" " + clean_prefix_steps if clean_prefix_steps else "")
            cond_fix_s, cond_fix_m = step_logprob(model, tokenizer, cond_cut, p["step_fix"])
            cond_wrg_s, cond_wrg_m = step_logprob(model, tokenizer, cond_cut, p["steps_wrong"][err_i])
            cond_margin_m = cond_fix_m - cond_wrg_m
            cond_margin_s = cond_fix_s - cond_wrg_s
            lift_m = cond_margin_m - base_margin_m
            lift_s = cond_margin_s - base_margin_s
            repair_margin_lift_mean[m].append(lift_m)
            repair_margin_lift_sum[m].append(lift_s)
            if lift_m > 0:
                repair_flip_wins[m] += 1
            if cond_margin_m > 0:
                cond_prefers_fix[m] += 1

    res = {
        "model": name,
        "n_problems": n,
        "elapsed_s": round(time.time() - t0, 1),
        "entropy_only_loc_acc": round(ent_only_hits / n, 4),
        "base_prefers_fix_rate": round(base_prefers_fix / n, 4),
        "modes": {},
    }
    for m in modes:
        res["modes"][m] = {
            "loc_acc_mean": round(loc_hits[m]["mean"] / n, 4),
            "loc_acc_max": round(loc_hits[m]["max"] / n, 4),
            "loc_acc_sumpos": round(loc_hits[m]["sum_pos"] / n, 4),
            "loc_acc_dxe": round(loc_hits[m]["delta_x_ent"] / n, 4),
            "picks_final_step_rate": round(answer_step_pred[m] / n, 4),
            "err_minus_pre_delta": round(float(np.mean(snr_err_vs_pre[m])), 4),
            "err_minus_other_delta": round(float(np.mean(snr_err_vs_all_other[m])), 4),
            "repair_lift_mean_lp": round(float(np.mean(repair_margin_lift_mean[m])), 4),
            "repair_lift_sum_lp": round(float(np.mean(repair_margin_lift_sum[m])), 4),
            "repair_lift_pos_rate": round(repair_flip_wins[m] / n, 4),
            "cond_prefers_fix_rate": round(cond_prefers_fix[m] / n, 4),
        }
    print(json.dumps(res, indent=2), flush=True)
    del model
    return res


def check_file_sizes():
    # Compression benchmark on our 32 problems extrapolated to 1,983 problems
    zip_only = [{"p": x["problem"], "a": x["answer"]} for x in PROBLEMS]
    rlc_data = [{"p": x["problem"], "a": x["answer"], "c": x["crux"]} for x in PROBLEMS]
    b_zip = json.dumps(zip_only, separators=(",", ":")).encode("utf-8")
    b_rlc = json.dumps(rlc_data, separators=(",", ":")).encode("utf-8")
    return {
        "n_sample": len(PROBLEMS),
        "raw_zip_bytes_per_prob": round(len(b_zip) / len(PROBLEMS), 1),
        "raw_rlc_bytes_per_prob": round(len(b_rlc) / len(PROBLEMS), 1),
        "zlib_zip_bytes_per_prob": round(len(zlib.compress(b_zip, 9)) / len(PROBLEMS), 1),
        "zlib_rlc_bytes_per_prob": round(len(zlib.compress(b_rlc, 9)) / len(PROBLEMS), 1),
        "lzma_zip_bytes_per_prob": round(len(lzma.compress(b_zip)) / len(PROBLEMS), 1),
        "lzma_rlc_bytes_per_prob": round(len(lzma.compress(b_rlc)) / len(PROBLEMS), 1),
        "crux_overhead_ratio_lzma": round(len(lzma.compress(b_rlc)) / len(lzma.compress(b_zip)), 2),
        "mean_crux_words": round(float(np.mean([len(x["crux"].split()) for x in PROBLEMS])), 1),
    }


if __name__ == "__main__":
    base_dir = Path(os.path.expanduser("~/.cache/rlvr_tmp/research_lane2/m"))
    models = [
        ("SmolLM2-135M (Base)", str(base_dir / "HuggingFaceTB_SmolLM2-135M")),
        ("SmolLM2-135M-Instruct", str(base_dir / "HuggingFaceTB_SmolLM2-135M-Instruct")),
        ("OPT-125m (Base)", str(base_dir / "facebook_opt-125m")),
        ("GPT-2 (Base)", str(base_dir / "openai-community_gpt2")),
        ("Mamba-130m (SSM Base)", str(base_dir / "state-spaces_mamba-130m-hf")),
    ]
    all_res = {"size_check": check_file_sizes(), "models": []}
    print("Size check:", json.dumps(all_res["size_check"], indent=2), flush=True)
    for name, path in models:
        if os.path.exists(path):
            try:
                all_res["models"].append(eval_model(path, name))
            except Exception as e:
                print(f"FAILED {name}: {e}", flush=True)
                all_res["models"].append({"model": name, "error": str(e)})

    out_path = Path(os.path.expanduser("~/.cache/rlvr_tmp/dec27_2/bayes_fork_results.json"))
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved results to {out_path}", flush=True)

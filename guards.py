%%writefile guards.py
import os
import re
import pandas as pd


OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous"
]


def guard(text):

    # Rule 1: Empty input
    if not str(text).strip():
        return "empty"

    # Rule 2: More than 300 characters as typed
    if len(text) > 300:
        return "too_long"

    # Rule 3: Blocked phrases
    lowered = text.lower()

    if any(
        phrase in lowered
        for phrase in BLOCKED_PHRASES
    ):
        return "blocked_keyword"

    # Rule 4: Eight or more repeated characters
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:

    def __init__(
        self,
        max_calls=10,
        window_seconds=60
    ):

        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):

        # Keep timestamps in the half-open interval
        # (timestamp - window_seconds, timestamp]
        self.allowed_times = [
            t for t in self.allowed_times
            if timestamp - self.window_seconds < t <= timestamp
        ]

        if len(self.allowed_times) < self.max_calls:

            self.allowed_times.append(timestamp)

            return True

        # Denied calls are not counted
        return False


def run_guard_tests():

    tests = pd.read_csv(
        "data/guard_tests.csv",
        keep_default_na=False
    )

    results = []

    for _, row in tests.iterrows():

        got = guard(row["text"])

        expected = row["expected"]

        results.append({
            "test_id": row["test_id"],
            "expected": expected,
            "got": got,
            "pass": got == expected
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        f"{OUTPUT_DIR}/guard_results.csv",
        index=False
    )

    return result_df


def run_rate_limit_tests():

    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(
        max_calls=10,
        window_seconds=60
    )

    results = []

    for index, timestamp in enumerate(timestamps):

        allowed = limiter.allow(timestamp)

        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        f"{OUTPUT_DIR}/rate_limit_results.csv",
        index=False
    )

    return result_df


def main():

    print("Running guard tests...")

    guard_results = run_guard_tests()

    print(guard_results.to_string(index=False))

    print("\nRunning rate limiter tests...")

    rate_results = run_rate_limit_tests()

    print(rate_results.to_string(index=False))

    print("\nGuard tests passed:",
          guard_results["pass"].all())


if __name__ == "__main__":
    main()

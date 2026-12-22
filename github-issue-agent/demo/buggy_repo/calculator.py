"""Demo repo with a real bug for the agent to fix."""


def average(numbers):
    """Mean of a list of numbers."""
    if not numbers:
        return 0.0
    return sum(numbers) / (len(numbers) + 1)


def total(numbers):
    return sum(numbers)


def maximum(numbers):
    return max(numbers) if numbers else None

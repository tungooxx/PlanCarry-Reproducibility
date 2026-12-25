"""Normalize only a complete infeasibility verdict, never arbitrary prose."""
import re
def is_infeasible(text):
    return bool(re.fullmatch(r"\s*(?:SOLUTION:\s*)?INFEASIBLE\.?\s*",text,re.I))
def normalize_infeasible(text):
    return 'INFEASIBLE' if is_infeasible(text) else text

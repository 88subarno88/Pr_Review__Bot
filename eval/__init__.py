"""Two-stage evaluation (ADR 0004).

generate.py runs a system under test on a suite and saves everything a judge could
need; judge.py scores a saved run; compare.py turns judged runs into tables with
confidence intervals. Judging never calls the system under test again.
"""

"""
Honeypot detection and candidate exploration utilities.

The dataset contains ~80 honeypot candidates with subtly impossible profiles.
Submissions with honeypot rate >10% in top 100 are disqualified.
This module provides comprehensive detection checks.
"""

import json
import os
from datetime import datetime

base_dir = r'd:\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge'


def is_honeypot(candidate):
    """
    Comprehensive honeypot detection.
    Returns a list of reasons why this candidate is a suspected honeypot.
    Empty list = not a honeypot.
    """
    reasons = []

    skills = candidate.get('skills', [])
    profile = candidate.get('profile', {})
    history = candidate.get('career_history', [])
    signals = candidate.get('redrob_signals', {})

    stated_yoe = profile.get('years_of_experience', 0)

    # ---- Check 1: Expert proficiency with 0 duration ----
    for s in skills:
        if s.get('proficiency') == 'expert' and s.get('duration_months', 0) == 0:
            reasons.append(
                f"Expert in '{s.get('name')}' with 0 months usage"
            )
            break  # one instance is enough to flag

    # ---- Check 2: Stated YoE vs career-history sum mismatch ----
    calc_months = sum(job.get('duration_months', 0) for job in history)
    calc_yoe = calc_months / 12.0
    if stated_yoe > 0 and calc_yoe > 0:
        if stated_yoe > calc_yoe + 3:
            reasons.append(
                f"Stated YoE {stated_yoe} but career history sums to {calc_yoe:.1f}"
            )

    # ---- Check 3: Too many expert skills for total experience ----
    expert_count = sum(1 for s in skills if s.get('proficiency') == 'expert')
    if expert_count > 8 and stated_yoe < 5:
        reasons.append(
            f"{expert_count} expert skills with only {stated_yoe} years experience"
        )

    # ---- Check 4: Career history date vs duration_months mismatch ----
    for job in history:
        start = job.get('start_date', '')
        end = job.get('end_date')
        dur = job.get('duration_months', 0)
        if start and end and dur > 0:
            try:
                s_dt = datetime.strptime(start, '%Y-%m-%d')
                e_dt = datetime.strptime(end, '%Y-%m-%d')
                actual_months = (
                    (e_dt.year - s_dt.year) * 12
                    + (e_dt.month - s_dt.month)
                )
                # Flag if the discrepancy is more than 24 months
                if actual_months > 0 and abs(actual_months - dur) > 24:
                    reasons.append(
                        f"Date/duration mismatch at {job.get('company')}: "
                        f"dates imply {actual_months}mo, stated {dur}mo"
                    )
                    break
            except (ValueError, TypeError):
                pass

    # ---- Check 5: Job started before plausible career start ----
    # If they claim X years experience but have a job starting > X+4 years ago
    if history and stated_yoe > 0:
        earliest_start = None
        for job in history:
            start = job.get('start_date', '')
            if start:
                try:
                    s_dt = datetime.strptime(start, '%Y-%m-%d')
                    if earliest_start is None or s_dt < earliest_start:
                        earliest_start = s_dt
                except (ValueError, TypeError):
                    pass
        if earliest_start:
            years_since_start = (datetime(2026, 6, 25) - earliest_start).days / 365.25
            if stated_yoe > years_since_start + 3:
                reasons.append(
                    f"Stated {stated_yoe} YoE but earliest job started "
                    f"{years_since_start:.1f} years ago"
                )

    # ---- Check 6: Perfect assessment scores across many skills ----
    assessments = signals.get('skill_assessment_scores', {})
    if len(assessments) >= 5:
        perfect = sum(1 for v in assessments.values() if v >= 99)
        if perfect >= 5:
            reasons.append(
                f"{perfect} near-perfect assessment scores "
                f"out of {len(assessments)}"
            )

    # ---- Check 7: All skills have 0 endorsements AND 0 duration ----
    if len(skills) > 5:
        zero_both = sum(
            1 for s in skills
            if s.get('endorsements', 0) == 0 and s.get('duration_months', 0) == 0
        )
        if zero_both == len(skills):
            reasons.append("All skills have 0 endorsements and 0 duration")

    # ---- Check 8: Skill duration exceeds total career by a wide margin ----
    if skills and stated_yoe > 0:
        max_skill_dur = max(
            (s.get('duration_months', 0) for s in skills), default=0
        )
        if max_skill_dur > (stated_yoe * 12) + 36:
            reasons.append(
                f"Skill duration ({max_skill_dur}mo) exceeds "
                f"total career ({stated_yoe} yrs) by >3 years"
            )

    return reasons


def explore_sample():
    """Run honeypot detection on the sample candidates file."""
    with open(os.path.join(base_dir, 'sample_candidates.json'), 'r', encoding='utf-8') as f:
        candidates = json.load(f)

    honeypots = 0
    for cand in candidates:
        reasons = is_honeypot(cand)
        if reasons:
            honeypots += 1
            cid = cand['candidate_id']
            title = cand.get('profile', {}).get('current_title', '?')
            print(f"  [!] {cid} ({title})")
            for r in reasons:
                print(f"     - {r}")

    print(f"\nTotal honeypots detected: {honeypots} / {len(candidates)}")


def explore_profiles():
    """Quick profile summary of sample candidates to understand data."""
    with open(os.path.join(base_dir, 'sample_candidates.json'), 'r', encoding='utf-8') as f:
        candidates = json.load(f)

    print(f"{'ID':<16} {'Title':<35} {'YoE':>5} {'Country':<10} {'RespRate':>8}")
    print("-" * 85)
    for cand in candidates[:20]:
        p = cand['profile']
        s = cand.get('redrob_signals', {})
        print(
            f"{cand['candidate_id']:<16} "
            f"{p.get('current_title', '?')[:34]:<35} "
            f"{p.get('years_of_experience', 0):>5.1f} "
            f"{p.get('country', '?'):<10} "
            f"{s.get('recruiter_response_rate', 0):>7.0%}"
        )


if __name__ == "__main__":
    print("=== Honeypot Detection ===")
    explore_sample()
    print("\n=== Profile Overview ===")
    explore_profiles()

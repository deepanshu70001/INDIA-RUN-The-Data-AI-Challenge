"""
Redrob Hackathon — Candidate Ranking Pipeline (v2)

Multi-stage pipeline:
  Stage A: FAISS semantic retrieval (top 3000)
  Stage B: Hard filters (honeypots, irrelevant titles, consulting-only, wrong domain)
  Stage C: Multi-signal composite re-scoring (7 weighted features)
  Stage D: Top-100 selection + non-templated reasoning generation

Constraints: ≤5 min wall-clock, ≤16 GB RAM, CPU only, no network.
"""

import os
import json
import faiss
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from datetime import datetime

base_dir = r'd:\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge'


# ============================================================================
#  HONEYPOT DETECTION
# ============================================================================

def is_honeypot(cand):
    """
    Comprehensive honeypot detection.
    Returns list of reasons (empty list = not a honeypot).
    ~80 honeypots exist with subtly impossible profiles.
    """
    reasons = []
    skills = cand.get('skills', [])
    profile = cand.get('profile', {})
    history = cand.get('career_history', [])
    signals = cand.get('redrob_signals', {})
    stated_yoe = profile.get('years_of_experience', 0)

    # 1. Expert proficiency with 0 duration
    for s in skills:
        if s.get('proficiency') == 'expert' and s.get('duration_months', 0) == 0:
            reasons.append(f"Expert in '{s.get('name')}' with 0 months usage")
            break

    # 2. Stated YoE vs career-history sum mismatch (tightened to 3 years)
    calc_months = sum(job.get('duration_months', 0) for job in history)
    calc_yoe = calc_months / 12.0
    if stated_yoe > 0 and calc_yoe > 0 and stated_yoe > calc_yoe + 3:
        reasons.append(
            f"Stated YoE {stated_yoe} vs career sum {calc_yoe:.1f}"
        )

    # 3. Too many expert skills for experience level
    expert_count = sum(1 for s in skills if s.get('proficiency') == 'expert')
    if expert_count > 8 and stated_yoe < 5:
        reasons.append(f"{expert_count} expert skills with {stated_yoe} YoE")

    # 4. Career history date vs duration_months mismatch
    for job in history:
        start = job.get('start_date', '')
        end = job.get('end_date')
        dur = job.get('duration_months', 0)
        if start and end and dur > 0:
            try:
                s_dt = datetime.strptime(start, '%Y-%m-%d')
                e_dt = datetime.strptime(end, '%Y-%m-%d')
                actual_months = (e_dt.year - s_dt.year) * 12 + (e_dt.month - s_dt.month)
                if actual_months > 0 and abs(actual_months - dur) > 24:
                    reasons.append(
                        f"Date/duration mismatch at {job.get('company')}: "
                        f"{actual_months}mo vs {dur}mo"
                    )
                    break
            except (ValueError, TypeError):
                pass

    # 5. Stated YoE exceeds time since earliest job
    if history and stated_yoe > 0:
        earliest = None
        for job in history:
            s = job.get('start_date', '')
            if s:
                try:
                    dt = datetime.strptime(s, '%Y-%m-%d')
                    if earliest is None or dt < earliest:
                        earliest = dt
                except (ValueError, TypeError):
                    pass
        if earliest:
            years_since = (datetime(2026, 6, 25) - earliest).days / 365.25
            if stated_yoe > years_since + 3:
                reasons.append(
                    f"Stated {stated_yoe} YoE but career spans {years_since:.1f}yr"
                )

    # 6. Perfect assessment scores across many skills
    assessments = signals.get('skill_assessment_scores', {})
    if len(assessments) >= 5:
        perfect = sum(1 for v in assessments.values() if v >= 99)
        if perfect >= 5:
            reasons.append(f"{perfect}/{len(assessments)} near-perfect assessments")

    # 7. All skills have 0 endorsements AND 0 duration
    if len(skills) > 5:
        zero_both = sum(
            1 for s in skills
            if s.get('endorsements', 0) == 0 and s.get('duration_months', 0) == 0
        )
        if zero_both == len(skills):
            reasons.append("All skills have 0 endorsements and 0 duration")

    # 8. Skill duration exceeds total career by wide margin
    if skills and stated_yoe > 0:
        max_dur = max((s.get('duration_months', 0) for s in skills), default=0)
        if max_dur > (stated_yoe * 12) + 36:
            reasons.append(f"Skill duration ({max_dur}mo) exceeds career ({stated_yoe}yr)")

    return reasons


# ============================================================================
#  CONSTANTS
# ============================================================================

CONSULTING_FIRMS = frozenset([
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mindtree", "mphasis", "ltimindtree",
    "l&t infotech", "hexaware", "persistent systems", "cyient",
    "zensar", "birlasoft", "sonata software", "niit technologies",
    "tata consultancy", "hcl technologies"
])

TITLE_HIGH_RELEVANCE = [
    'ai engineer', 'ml engineer', 'machine learning engineer', 'nlp engineer',
    'search engineer', 'recommendation engineer', 'ranking engineer',
    'applied scientist', 'research scientist', 'research engineer',
    'data scientist', 'senior ai engineer', 'senior ml engineer',
    'lead ai engineer', 'lead ml engineer', 'staff engineer',
    'principal engineer', 'deep learning engineer', 'applied ml engineer',
    'retrieval engineer', 'information retrieval'
]

TITLE_MEDIUM_RELEVANCE = [
    'software engineer', 'backend engineer', 'data engineer',
    'full stack engineer', 'platform engineer', 'infrastructure engineer',
    'devops engineer', 'site reliability', 'tech lead', 'engineering manager'
]

TITLE_IRRELEVANT = [
    'marketing manager', 'hr manager', 'human resources', 'content writer',
    'graphic designer', 'operations manager', 'product manager',
    'business analyst', 'sales manager', 'customer success', 'recruiter',
    'accountant', 'financial analyst', 'project manager', 'scrum master',
    'ui designer', 'ux designer', 'brand manager', 'social media',
    'copywriter', 'event manager', 'procurement', 'supply chain',
    'quality analyst', 'test engineer', 'qa engineer', 'manual tester'
]

DOMAIN_CORE_KEYWORDS = [
    'retrieval', 'ranking', 'search engine', 'recommendation system',
    'information retrieval', 'semantic search', 'vector search',
    'embeddings-based', 'embedding-based', 'sentence-transformers',
    'sentence transformers', 'candidate matching', 'relevance',
    'query understanding', 'learning to rank', 'learning-to-rank',
    'cross-encoder', 're-ranking', 'reranking',
    'ndcg', 'mrr', 'mean average precision', 'evaluation framework',
    'a/b test', 'ab test', 'offline evaluation', 'online evaluation',
    'hybrid retrieval', 'dense retrieval', 'sparse retrieval', 'bm25'
]

DOMAIN_TOOL_KEYWORDS = [
    'pinecone', 'weaviate', 'qdrant', 'milvus', 'opensearch',
    'elasticsearch', 'faiss', 'annoy', 'scann', 'chromadb', 'pgvector',
    'vespa', 'solr', 'lucene'
]

DOMAIN_ML_KEYWORDS = [
    'fine-tuning', 'fine tuning', 'finetuning', 'lora', 'qlora', 'peft',
    'llm', 'large language model', 'bert', 'transformer', 'attention mechanism',
    'huggingface', 'hugging face', 'pytorch', 'tensorflow',
    'rag', 'retrieval augmented', 'retrieval-augmented',
    'sentence-bert', 'sbert', 'bge', 'e5 model', 'openai embeddings',
    'contrastive learning', 'triplet loss', 'bi-encoder'
]

DOMAIN_PRODUCTION_KEYWORDS = [
    'production', 'deployed', 'deployment', 'scale', 'scalable',
    'latency', 'throughput', 'real-time', 'realtime', 'serving',
    'inference', 'microservice', 'api endpoint', 'docker', 'kubernetes',
    'monitoring', 'mlops', 'ci/cd', 'pipeline', 'etl', 'data pipeline',
    'aws', 'gcp', 'azure', 'cloud'
]


# ============================================================================
#  FEATURE COMPUTATION
# ============================================================================

def compute_title_relevance(title):
    """Score current title relevance to the JD (0.0 - 1.0)."""
    t = title.lower().strip()
    for kw in TITLE_HIGH_RELEVANCE:
        if kw in t:
            return 1.0
    for kw in TITLE_MEDIUM_RELEVANCE:
        if kw in t:
            return 0.5
    for kw in TITLE_IRRELEVANT:
        if kw in t:
            return 0.0
    return 0.3  # unknown title — neutral


def _build_full_text(cand):
    """Concatenate all text fields for keyword search."""
    parts = []
    p = cand.get('profile', {})
    parts.append(p.get('headline', ''))
    parts.append(p.get('summary', ''))
    for job in cand.get('career_history', []):
        parts.append(job.get('title', ''))
        parts.append(job.get('description', ''))
    return ' '.join(parts).lower()


def compute_domain_score(cand):
    """
    Count domain-relevant keywords across the candidate's full text.
    Weighted: core retrieval/ranking keywords > tools > general ML > production.
    Returns a score in [0, 1].
    """
    text = _build_full_text(cand)

    core = sum(1 for kw in DOMAIN_CORE_KEYWORDS if kw in text)
    tools = sum(1 for kw in DOMAIN_TOOL_KEYWORDS if kw in text)
    ml = sum(1 for kw in DOMAIN_ML_KEYWORDS if kw in text)
    prod = sum(1 for kw in DOMAIN_PRODUCTION_KEYWORDS if kw in text)

    # Weighted sum, normalized to roughly [0, 1]
    raw = core * 3.0 + tools * 2.5 + ml * 1.5 + prod * 1.0
    return min(raw / 40.0, 1.0)


def compute_yoe_fit(yoe):
    """Score how well years-of-experience fits the JD's 5-9 range."""
    if 5 <= yoe <= 9:
        return 1.0
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        return 0.7
    elif 3 <= yoe < 4 or 12 < yoe <= 15:
        return 0.4
    elif 2 <= yoe < 3:
        return 0.2
    else:
        return 0.1


def is_only_consulting(cand):
    """True if the candidate's ENTIRE career is at consulting firms."""
    history = cand.get('career_history', [])
    if not history:
        return False
    for job in history:
        company = job.get('company', '').lower()
        if not any(cf in company for cf in CONSULTING_FIRMS):
            return False
    return True


def has_product_company_exp(cand):
    """True if the candidate has at least one non-consulting product company."""
    for job in cand.get('career_history', []):
        company = job.get('company', '').lower()
        industry = job.get('industry', '').lower()
        is_consulting = any(cf in company for cf in CONSULTING_FIRMS)
        is_services_industry = industry in [
            'it services', 'consulting', 'staffing', 'outsourcing'
        ]
        if not is_consulting and not is_services_industry:
            return True
    return False


def compute_behavioral_score(signals):
    """
    Composite behavioral score from Redrob's 23 signals.
    Returns (score, detail_dict) where score is in [0, 1].
    """
    details = {}

    # Recruiter response rate (0-1)
    rrr = signals.get('recruiter_response_rate', 0.5)
    details['response_rate'] = rrr

    # Last active recency
    last_active = signals.get('last_active_date', '2020-01-01')
    try:
        last_dt = datetime.strptime(last_active, '%Y-%m-%d')
        days_ago = (datetime(2026, 6, 25) - last_dt).days
        recency = max(0.0, 1.0 - days_ago / 365.0)
    except (ValueError, TypeError):
        recency = 0.3
    details['recency'] = recency

    # Open to work
    otw = 1.0 if signals.get('open_to_work_flag', False) else 0.3
    details['open_to_work'] = otw

    # Profile completeness (0-100 → 0-1)
    completeness = signals.get('profile_completeness_score', 50) / 100.0
    details['completeness'] = completeness

    # Notice period (lower is better; JD prefers sub-30)
    np_days = signals.get('notice_period_days', 90)
    if np_days <= 30:
        np_score = 1.0
    elif np_days <= 60:
        np_score = 0.7
    elif np_days <= 90:
        np_score = 0.4
    else:
        np_score = 0.2
    details['notice_period'] = np_score
    details['notice_period_days'] = np_days

    # Interview completion rate
    icr = signals.get('interview_completion_rate', 0.5)
    details['interview_completion'] = icr

    # GitHub activity (-1 to 100 → 0-1)
    github = signals.get('github_activity_score', -1)
    github_score = max(0, github) / 100.0 if github >= 0 else 0.2
    details['github'] = github_score

    # Saved by recruiters (market validation)
    saved = signals.get('saved_by_recruiters_30d', 0)
    saved_score = min(saved / 20.0, 1.0)
    details['saved_by_recruiters'] = saved_score

    # Applications submitted (active intent)
    apps = signals.get('applications_submitted_30d', 0)
    apps_score = min(apps / 10.0, 1.0)
    details['applications'] = apps_score

    # Weighted composite
    score = (
        0.25 * rrr
        + 0.20 * recency
        + 0.12 * otw
        + 0.08 * completeness
        + 0.12 * np_score
        + 0.05 * icr
        + 0.05 * github_score
        + 0.08 * saved_score
        + 0.05 * apps_score
    )

    return score, details


def compute_location_score(cand):
    """Score location fit for Pune/Noida preferred, India required."""
    profile = cand.get('profile', {})
    country = profile.get('country', '').lower()
    location = profile.get('location', '').lower()
    signals = cand.get('redrob_signals', {})
    willing = signals.get('willing_to_relocate', False)

    if country != 'india':
        return 0.1 if willing else 0.0

    preferred = ['pune', 'noida', 'delhi', 'ncr', 'gurgaon', 'gurugram', 'new delhi']
    acceptable = ['hyderabad', 'mumbai', 'bangalore', 'bengaluru', 'chennai']

    for loc in preferred:
        if loc in location:
            return 1.0
    for loc in acceptable:
        if loc in location:
            return 0.8

    # Other Indian cities — decent if willing to relocate
    return 0.6 if willing else 0.4


def is_irrelevant_domain(cand):
    """
    True if the candidate's background is purely in CV/Speech/Robotics
    with no NLP/IR/retrieval crossover.
    """
    text = _build_full_text(cand)
    irrelevant = [
        'computer vision', 'image classification', 'object detection',
        'speech recognition', 'speech synthesis', 'text-to-speech',
        'robotics', 'autonomous driving', 'self-driving', 'lidar',
        'image segmentation', 'pose estimation'
    ]
    nlp = [
        'nlp', 'natural language', 'text', 'retrieval', 'search',
        'ranking', 'recommendation', 'embedding', 'information retrieval',
        'sentiment', 'named entity', 'question answering', 'chatbot',
        'language model', 'llm', 'rag'
    ]
    has_irrelevant = any(kw in text for kw in irrelevant)
    has_nlp = any(kw in text for kw in nlp)

    return has_irrelevant and not has_nlp


def compute_career_stability(cand):
    """
    Score career stability. JD warns against title-chasers who switch every 1.5 years.
    Returns score in [0, 1] — higher is more stable.
    """
    history = cand.get('career_history', [])
    if len(history) <= 1:
        return 0.7  # neutral

    durations = [job.get('duration_months', 0) for job in history]
    avg_tenure = sum(durations) / len(durations) if durations else 0

    if avg_tenure >= 36:      # 3+ years average
        return 1.0
    elif avg_tenure >= 24:    # 2+ years
        return 0.8
    elif avg_tenure >= 18:    # 1.5+ years
        return 0.5
    else:
        return 0.2            # serial job-hopper


def compute_skill_depth_score(cand):
    """
    Score skill depth for JD-relevant skills — looking at proficiency level,
    duration, endorsements, and assessment scores.
    """
    skills = cand.get('skills', [])
    signals = cand.get('redrob_signals', {})
    assessments = signals.get('skill_assessment_scores', {})

    relevant_skill_keywords = [
        'python', 'embedding', 'nlp', 'search', 'ranking', 'retrieval',
        'bert', 'transformer', 'pytorch', 'tensorflow', 'faiss',
        'elasticsearch', 'recommendation', 'vector', 'llm', 'fine-tun',
        'rag', 'lora', 'sentence', 'openai', 'huggingface', 'ml',
        'machine learning', 'deep learning', 'neural', 'data science',
        'pinecone', 'weaviate', 'qdrant', 'milvus', 'opensearch'
    ]

    relevant_skills = []
    for s in skills:
        name_lower = s.get('name', '').lower()
        if any(kw in name_lower for kw in relevant_skill_keywords):
            relevant_skills.append(s)

    if not relevant_skills:
        return 0.0

    prof_map = {'expert': 1.0, 'advanced': 0.7, 'intermediate': 0.4, 'beginner': 0.1}
    scores = []

    for s in relevant_skills:
        prof = prof_map.get(s.get('proficiency', 'beginner'), 0.1)
        dur = min(s.get('duration_months', 0) / 60.0, 1.0)  # cap at 5 years
        endorse = min(s.get('endorsements', 0) / 30.0, 1.0)  # cap at 30

        # Check assessment score if available
        assess = assessments.get(s.get('name', ''), -1)
        assess_score = assess / 100.0 if assess >= 0 else 0.5

        skill_score = 0.35 * prof + 0.25 * dur + 0.15 * endorse + 0.25 * assess_score
        scores.append(skill_score)

    # Average of relevant skills, capped
    return min(sum(scores) / max(len(scores), 1), 1.0)


# ============================================================================
#  REASONING GENERATION
# ============================================================================

def generate_reasoning(cand, rank, final_score, behavioral_details):
    """
    Generate specific, non-templated reasoning for each candidate.

    Rules from Stage 4 evaluation:
    - Reference specific facts from the profile
    - Connect to JD requirements explicitly
    - Acknowledge concerns honestly
    - No hallucination (only mention what's actually in the profile)
    - Vary tone by rank tier
    - Each reasoning should be substantively different
    """
    profile = cand.get('profile', {})
    signals = cand.get('redrob_signals', {})
    skills = cand.get('skills', [])
    history = cand.get('career_history', [])

    yoe = profile.get('years_of_experience', 0)
    title = profile.get('current_title', 'Engineer')
    company = profile.get('current_company', '')
    location = profile.get('location', '')
    country = profile.get('country', '')
    headline = profile.get('headline', '')
    summary = profile.get('summary', '')

    # --- Collect specific relevant skills ---
    relevant_skills = []
    for s in skills:
        name_lower = s.get('name', '').lower()
        if any(kw in name_lower for kw in [
            'python', 'embedding', 'nlp', 'search', 'ranking', 'retrieval',
            'bert', 'transformer', 'pytorch', 'tensorflow', 'faiss',
            'elasticsearch', 'recommendation', 'vector', 'llm', 'fine-tun',
            'rag', 'lora', 'sentence', 'pinecone', 'weaviate', 'qdrant',
            'milvus', 'opensearch', 'machine learning', 'deep learning'
        ]):
            prof = s.get('proficiency', 'unknown')
            dur = s.get('duration_months', 0)
            relevant_skills.append((s['name'], prof, dur))

    # --- Identify production/relevant experience from career history ---
    relevant_roles = []
    for job in history:
        desc = job.get('description', '').lower()
        job_title = job.get('title', '')
        job_company = job.get('company', '')
        has_relevant = any(kw in desc for kw in [
            'retrieval', 'ranking', 'search', 'recommendation', 'embedding',
            'vector', 'nlp', 'deployed', 'production', 'scale', 'ml model',
            'machine learning', 'evaluation', 'ndcg', 'a/b test'
        ])
        if has_relevant:
            relevant_roles.append(f"{job_title} at {job_company}")

    # --- Build reasoning ---
    parts = []

    # Part 1: Core qualification opener (vary by rank tier)
    if rank <= 10:
        if relevant_skills:
            skill_str = ', '.join(s[0] for s in relevant_skills[:3])
            parts.append(
                f"Strong fit: {yoe:.0f}-year {title} currently at {company}, "
                f"with directly relevant skills ({skill_str})."
            )
        elif relevant_roles:
            parts.append(
                f"Strong fit: {yoe:.0f}-year {title} at {company} with "
                f"demonstrated systems experience as {relevant_roles[0]}."
            )
        else:
            parts.append(
                f"Strong fit: {yoe:.0f}-year {title} at {company} with "
                f"career trajectory aligned to the JD requirements."
            )
    elif rank <= 30:
        parts.append(
            f"{yoe:.0f} years as {title} at {company}; "
            f"profile aligns with the JD's emphasis on applied ML engineering."
        )
    elif rank <= 60:
        parts.append(
            f"{yoe:.0f}-year {title} ({company}) with partial alignment to "
            f"the retrieval/ranking focus of this role."
        )
    else:
        parts.append(
            f"{yoe:.0f} years as {title} at {company}; included for relevant "
            f"adjacent experience though not a core match."
        )

    # Part 2: Specific strengths (pick 1-2 most important)
    strengths = []

    if relevant_roles:
        strengths.append(f"production-relevant work as {relevant_roles[0]}")
    if relevant_skills:
        top_skill = relevant_skills[0]
        if top_skill[1] in ('expert', 'advanced') and top_skill[2] > 12:
            strengths.append(
                f"{top_skill[1]}-level {top_skill[0]} ({top_skill[2]}mo)"
            )

    text = _build_full_text(cand)
    if any(kw in text for kw in ['pinecone', 'weaviate', 'qdrant', 'milvus', 'faiss', 'elasticsearch', 'opensearch']):
        strengths.append("vector database / search infrastructure experience")
    if any(kw in text for kw in ['ndcg', 'mrr', 'evaluation framework', 'a/b test']):
        strengths.append("ranking evaluation methodology experience")

    if strengths:
        parts.append(f"Key: {'; '.join(strengths[:2])}.")

    # Part 3: Behavioral signals (specific values, not generic)
    rrr = signals.get('recruiter_response_rate', 0)
    np_days = signals.get('notice_period_days', 0)
    otw = signals.get('open_to_work_flag', False)
    github = signals.get('github_activity_score', -1)

    behav_parts = []

    if rrr >= 0.7:
        behav_parts.append(f"{int(rrr * 100)}% recruiter response rate")
    if otw:
        behav_parts.append("open to work")
    if np_days <= 30:
        behav_parts.append(f"{np_days}-day notice")
    if github >= 50:
        behav_parts.append(f"GitHub activity {github:.0f}/100")

    if behav_parts:
        parts.append(f"Signals: {', '.join(behav_parts)}.")

    # Part 4: Concerns (honest acknowledgment)
    concerns = []

    if rrr < 0.3 and rrr > 0:
        concerns.append(f"low recruiter response rate ({int(rrr * 100)}%)")
    if np_days > 60:
        concerns.append(f"{np_days}-day notice period")
    if country.lower() != 'india':
        concerns.append(f"based in {country}")
    if yoe < 4:
        concerns.append(f"only {yoe:.0f} years experience (JD targets 5-9)")
    if yoe > 12:
        concerns.append(f"{yoe:.0f} years experience may be overqualified")

    # Check consulting company
    curr_company_lower = company.lower()
    if any(cf in curr_company_lower for cf in CONSULTING_FIRMS):
        if has_product_company_exp(cand):
            concerns.append(
                f"currently at {company} (consulting) but has prior product experience"
            )
        # Don't add concern if consulting-only — they'd be filtered already

    if concerns:
        if rank <= 20:
            parts.append(f"Minor concern: {concerns[0]}.")
        else:
            parts.append(f"Concerns: {'; '.join(concerns[:2])}.")

    return ' '.join(parts)


# ============================================================================
#  MAIN PIPELINE
# ============================================================================

def main():
    t_start = datetime.now()
    print("=" * 70)
    print("  REDROB HACKATHON — CANDIDATE RANKING PIPELINE v2")
    print("=" * 70)

    # ------------------------------------------------------------------
    #  Stage 0: Load models, index, and candidate data
    # ------------------------------------------------------------------
    print("\n[1/6] Loading SentenceTransformer (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("[2/6] Loading FAISS index + ID mapping...")
    index = faiss.read_index(os.path.join(base_dir, "candidates_index.faiss"))
    with open(os.path.join(base_dir, "candidates_metadata.pkl"), "rb") as f:
        data = pickle.load(f)
    ids = data['ids']
    print(f"  FAISS index size: {index.ntotal} vectors")

    print("[3/6] Loading candidates.jsonl into memory...")
    candidates_file = os.path.join(base_dir, 'candidates.jsonl')
    candidates = {}
    with open(candidates_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cand = json.loads(line)
            candidates[cand['candidate_id']] = cand
    print(f"  Loaded {len(candidates)} candidates")

    # ------------------------------------------------------------------
    #  Stage A: Semantic retrieval from FAISS
    # ------------------------------------------------------------------
    print("\n[4/6] Encoding JD query and searching FAISS...")

    # Write the JD as an ideal-candidate description (semantic, not keyword dump)
    jd_query = (
        "Senior AI Engineer with 6 to 8 years of applied ML experience at product "
        "companies. Has built and deployed production retrieval systems, ranking "
        "systems, and recommendation engines to real users at scale. Experienced "
        "with embeddings-based retrieval using sentence-transformers, OpenAI "
        "embeddings, BGE, or E5 models. Hands-on with vector databases such as "
        "Pinecone, Weaviate, Qdrant, Milvus, FAISS, OpenSearch, or Elasticsearch "
        "in production. Strong Python developer who has designed evaluation "
        "frameworks for search and ranking using NDCG, MRR, MAP, and A/B testing. "
        "Experience with LLM fine-tuning (LoRA, QLoRA, PEFT) and hybrid retrieval "
        "combining dense and sparse methods. Builds production systems rather than "
        "pure research. Product company background preferred, not consulting firms. "
        "Located in India, ideally Pune or Noida. Active and responsive."
    )

    jd_emb = model.encode([jd_query], convert_to_numpy=True)
    faiss.normalize_L2(jd_emb)

    RETRIEVAL_K = 3000
    distances, indices_arr = index.search(jd_emb, RETRIEVAL_K)
    print(f"  Retrieved top {RETRIEVAL_K} from FAISS")

    # ------------------------------------------------------------------
    #  Stage B+C: Hard filters + multi-signal re-scoring
    # ------------------------------------------------------------------
    print("\n[5/6] Filtering and composite re-scoring...")

    stats = {
        'honeypots_removed': 0,
        'title_filtered': 0,
        'consulting_filtered': 0,
        'domain_filtered': 0,
        'scored': 0
    }
    results = []

    for i in range(RETRIEVAL_K):
        idx = indices_arr[0][i]
        sim = float(distances[0][i])
        cid = ids[idx]
        cand = candidates.get(cid)
        if cand is None:
            continue

        profile = cand.get('profile', {})
        signals = cand.get('redrob_signals', {})

        # ---- Hard filter: honeypot ----
        if is_honeypot(cand):
            stats['honeypots_removed'] += 1
            continue

        # ---- Hard filter: completely irrelevant title with no domain signal ----
        title_rel = compute_title_relevance(profile.get('current_title', ''))
        if title_rel == 0.0:
            domain_sc = compute_domain_score(cand)
            if domain_sc < 0.05:
                stats['title_filtered'] += 1
                continue

        # ---- Hard filter: entire career at consulting firms ----
        if is_only_consulting(cand):
            stats['consulting_filtered'] += 1
            continue

        # ---- Hard filter: purely irrelevant domain (CV/Speech/Robotics only) ----
        if is_irrelevant_domain(cand):
            stats['domain_filtered'] += 1
            continue

        # ---- Compute feature scores ----
        domain_score = compute_domain_score(cand)
        yoe_score = compute_yoe_fit(profile.get('years_of_experience', 0))
        behavioral_score, behav_details = compute_behavioral_score(signals)
        location_score = compute_location_score(cand)
        production_score = 0.8 if has_product_company_exp(cand) else 0.2
        stability_score = compute_career_stability(cand)
        skill_depth = compute_skill_depth_score(cand)

        # ---- Weighted composite score ----
        final_score = (
            0.20 * sim              # embedding similarity
            + 0.22 * domain_score   # domain keyword relevance
            + 0.12 * skill_depth    # relevant skill proficiency/depth
            + 0.08 * title_rel      # current title relevance
            + 0.05 * yoe_score      # experience band fit
            + 0.15 * behavioral_score  # engagement/availability signals
            + 0.08 * production_score  # product company experience
            + 0.05 * location_score    # location fit
            + 0.05 * stability_score   # career stability
        )

        stats['scored'] += 1
        results.append({
            'candidate_id': cid,
            'score': final_score,
            'sim': sim,
            'domain': domain_score,
            'behavioral_details': behav_details,
            'cand': cand
        })

    print(f"  Filter stats: {stats}")
    print(f"  Candidates scored: {stats['scored']}")

    # ------------------------------------------------------------------
    #  Stage D: Top-100 selection + reasoning + CSV
    # ------------------------------------------------------------------
    print("\n[6/6] Selecting top 100 and generating reasoning...")

    results.sort(key=lambda x: x['score'], reverse=True)

    # Deduplicate (shouldn't happen, but safety)
    top_100 = []
    seen = set()
    for item in results:
        if item['candidate_id'] not in seen:
            seen.add(item['candidate_id'])
            top_100.append(item)
        if len(top_100) == 100:
            break

    if len(top_100) < 100:
        print(f"  [WARN] WARNING: Only {len(top_100)} candidates after filtering! "
              f"Need exactly 100.")

    rows = []
    for rank_pos, item in enumerate(top_100, 1):
        reasoning = generate_reasoning(
            item['cand'], rank_pos, item['score'], item['behavioral_details']
        )
        rows.append({
            'candidate_id': item['candidate_id'],
            'rank': rank_pos,
            'score': round(item['score'], 4),
            'reasoning': reasoning
        })

    df = pd.DataFrame(rows)
    out_path = os.path.join(base_dir, "submission.csv")
    df.to_csv(out_path, index=False)

    elapsed = (datetime.now() - t_start).total_seconds()
    print(f"\n{'=' * 70}")
    print(f"  [OK] Saved {len(df)} rows to submission.csv")
    print(f"  [TIME]  Total time: {elapsed:.1f} seconds")
    print(f"{'=' * 70}")

    # Summary: top 5
    print("\n  Top 5 candidates:")
    for r in rows[:5]:
        cand = candidates[r['candidate_id']]
        p = cand['profile']
        print(f"    #{r['rank']} {r['candidate_id']} | {p['current_title']} @ {p['current_company']} "
              f"| {p['years_of_experience']}yr | score={r['score']}")

    # Validation checks
    print("\n  Self-validation:")
    scores = [r['score'] for r in rows]
    is_monotonic = all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    print(f"    Rows: {len(rows)} {'[PASS]' if len(rows) == 100 else '[FAIL]'}")
    print(f"    Ranks 1-100: {'[PASS]' if [r['rank'] for r in rows] == list(range(1, 101)) else '[FAIL]'}")
    print(f"    Scores non-increasing: {'[PASS]' if is_monotonic else '[FAIL]'}")
    print(f"    No duplicate IDs: {'[PASS]' if len(set(r['candidate_id'] for r in rows)) == len(rows) else '[FAIL]'}")


if __name__ == "__main__":
    main()

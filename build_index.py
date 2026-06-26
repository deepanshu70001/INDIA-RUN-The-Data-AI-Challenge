import json
import os
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from datetime import datetime

base_dir = r'd:\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge'

def is_honeypot(candidate):
    # Expert with 0 duration
    for skill in candidate.get('skills', []):
        if skill.get('proficiency') == 'expert' and skill.get('duration_months', 0) == 0:
            return True
    
    # Years of experience mismatch
    profile = candidate.get('profile', {})
    stated_yoe = profile.get('years_of_experience', 0)
    
    history = candidate.get('career_history', [])
    calc_months = sum(job.get('duration_months', 0) for job in history)
    calc_yoe = calc_months / 12.0
    
    if stated_yoe > 0 and calc_yoe > 0:
        if stated_yoe > calc_yoe + 5: # arbitrarily > 5 years difference
            return True
    return False

def build_candidate_text(candidate):
    p = candidate.get('profile', {})
    text_parts = []
    
    if p.get('headline'): text_parts.append(p['headline'])
    if p.get('summary'): text_parts.append(p['summary'])
    
    skills = candidate.get('skills', [])
    skill_names = [s.get('name') for s in skills if s.get('name')]
    if skill_names:
        text_parts.append("Skills: " + ", ".join(skill_names))
        
    history = candidate.get('career_history', [])
    for job in history:
        text_parts.append(f"{job.get('title')} at {job.get('company')}. {job.get('description', '')}")
        
    return " ".join(text_parts)

def build_index():
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    candidates_file = os.path.join(base_dir, 'candidates.jsonl')
    
    ids = []
    texts = []
    metadata = {}
    
    print("Parsing candidates...")
    with open(candidates_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if not line.strip(): continue
            cand = json.loads(line)
            cid = cand['candidate_id']
            
            # Extract features
            is_hp = is_honeypot(cand)
            signals = cand.get('redrob_signals', {})
            
            # Simple behavioral score modifier (example)
            # Response rate, activity recency
            response_rate = signals.get('recruiter_response_rate', 0)
            
            # Check JD specific flags
            # production ML, vector DBs
            text = build_candidate_text(cand).lower()
            has_production = 'production' in text or 'scale' in text or 'deployed' in text
            has_vector_db = any(v in text for v in ['pinecone', 'weaviate', 'qdrant', 'milvus', 'opensearch', 'elasticsearch', 'faiss', 'vector database'])
            has_embedding = 'embedding' in text or 'sentence-transformers' in text or 'retrieval' in text or 'rag' in text
            
            metadata[cid] = {
                'is_honeypot': is_hp,
                'response_rate': response_rate,
                'has_production': has_production,
                'has_vector_db': has_vector_db,
                'has_embedding': has_embedding,
                'profile': cand.get('profile', {}),
                'signals': signals
            }
            
            ids.append(cid)
            texts.append(text)
            
            if i % 10000 == 0:
                print(f"Processed {i} candidates...")

    print(f"Total candidates processed: {len(ids)}")
    
    print("Encoding texts... (This will take a while)")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=256, convert_to_numpy=True)
    
    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension) # Inner product (cosine sim since vectors are normalized by default in many ST models, but all-MiniLM normalizes. Let's explicitly normalize to be safe)
    
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    faiss.write_index(index, os.path.join(base_dir, "candidates_index.faiss"))
    
    with open(os.path.join(base_dir, "candidates_metadata.pkl"), "wb") as f:
        pickle.dump({'ids': ids, 'metadata': metadata}, f)
        
    print("Done building index and metadata.")

if __name__ == "__main__":
    build_index()

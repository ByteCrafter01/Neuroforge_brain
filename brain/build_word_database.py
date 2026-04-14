"""
NeuroForge — 100 Universal Concept Database
Builds CLIP embeddings for 100 carefully chosen concepts
Saves to FAISS index for instant search
"""
import torch
import clip
import faiss
import numpy as np
import json

DEVICE = "cuda"

# ══════════════════════════════════════
# 100 UNIVERSAL CONCEPTS
# ══════════════════════════════════════
CONCEPTS = [
    # Nature (15)
    "fire", "water", "ocean", "mountain", "forest",
    "sky", "sun", "moon", "storm", "volcano",
    "river", "desert", "snow", "rainbow", "cloud",

    # Animals (15)
    "lion", "elephant", "eagle", "dolphin", "tiger",
    "butterfly", "shark", "horse", "wolf", "dragon",
    "snake", "bear", "owl", "fox", "penguin",

    # Emotions (10)
    "love", "fear", "joy", "anger", "peace",
    "sadness", "excitement", "surprise", "calm", "power",

    # Objects (10)
    "car", "house", "phone", "book", "sword",
    "crown", "rocket", "ship", "train", "bicycle",

    # Food (10)
    "apple", "pizza", "coffee", "chocolate", "bread",
    "cake", "fish", "rice", "banana", "strawberry",

    # Places (10)
    "beach", "city", "space", "jungle", "cave",
    "castle", "temple", "bridge", "island", "garden",

    # Abstract (10)
    "dream", "time", "infinity", "universe", "freedom",
    "death", "birth", "music", "dance", "war",

    # Colors/Elements (5)
    "gold", "darkness", "light", "shadow", "crystal",

    # Taiwan Specific (10)
    "dragon", "lantern", "bamboo", "cherry blossom", "temple",
    "mountain", "tea", "moon", "tiger", "phoenix",

    # Action/Dynamic (5)
    "explosion", "flying", "falling", "swimming", "running",
]

# Remove duplicates while preserving order
seen = set()
CONCEPTS_CLEAN = []
for c in CONCEPTS:
    if c not in seen:
        seen.add(c)
        CONCEPTS_CLEAN.append(c)

print(f"Total unique concepts: {len(CONCEPTS_CLEAN)}")

# ══════════════════════════════════════
# BUILD CLIP EMBEDDINGS
# ══════════════════════════════════════
print("\nLoading CLIP...")
model, _ = clip.load("ViT-L/14", device=DEVICE)
model.eval()
print("CLIP loaded")

print("\nEncoding concepts...")
all_embeddings = []

# Process in batches of 10
batch_size = 10
for i in range(0, len(CONCEPTS_CLEAN), batch_size):
    batch   = CONCEPTS_CLEAN[i:i+batch_size]
    # Add descriptive context to improve matching
    prompts = [f"a photo of {c}" for c in batch]
    tokens  = clip.tokenize(prompts).to(DEVICE)

    with torch.no_grad():
        emb = model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        all_embeddings.append(emb.cpu().numpy())

    print(f"  Encoded {min(i+batch_size, len(CONCEPTS_CLEAN))}/{len(CONCEPTS_CLEAN)}")

embeddings = np.vstack(all_embeddings).astype(np.float32)
print(f"\nEmbeddings shape: {embeddings.shape}")

# ══════════════════════════════════════
# BUILD FAISS INDEX
# ══════════════════════════════════════
print("\nBuilding FAISS index...")
dim   = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)   # inner product = cosine on normalized vecs
index.add(embeddings)
faiss.write_index(index, "concept_index.faiss")
print(f"FAISS index saved: {index.ntotal} concepts")

# Save concept list
with open("concepts.json", "w") as f:
    json.dump(CONCEPTS_CLEAN, f, indent=2)
print("Concepts saved: concepts.json")

# ══════════════════════════════════════
# VERIFY
# ══════════════════════════════════════
print("\nVerification — searching 'fire':")
test_prompt = clip.tokenize(["a photo of fire"]).to(DEVICE)
with torch.no_grad():
    test_emb = model.encode_text(test_prompt)
    test_emb = test_emb / test_emb.norm(dim=-1, keepdim=True)
    test_np  = test_emb.cpu().numpy().astype(np.float32)

scores, indices = index.search(test_np, 5)
for score, idx in zip(scores[0], indices[0]):
    print(f"  {CONCEPTS_CLEAN[idx]:20s} — {score:.4f}")

print("\n✓ Word database ready!")
print("Next: python3 neuroforge_zeroshot.py")

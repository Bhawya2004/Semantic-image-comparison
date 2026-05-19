import sys
import os

# Import get_dynamic_threshold from app
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app import get_dynamic_threshold

def run_tests():
    print("=== TESTING DYNAMIC THRESHOLD ALGORITHM ===")
    
    # --- Case 1: Pure Matching Dataset ---
    # The user has 150 dog pictures, all matching the search query 'dog'
    # Scores are in the high confidence range: 0.23 to 0.31
    pure_matches = [{"similarity": s} for s in [0.31, 0.30, 0.29, 0.28, 0.27, 0.26, 0.25, 0.24, 0.23]]
    threshold_1 = get_dynamic_threshold(pure_matches)
    print(f"Case 1 (Pure Matching): threshold={threshold_1:.4f} (expected: 0.1800)")
    assert abs(threshold_1 - 0.18) < 1e-4, "Should keep all images when all are highly confident matches"
    
    # --- Case 2: Pure Noise Dataset ---
    # The user searches for 'giraffe' but only has cat/dog pictures.
    # Scores are low: 0.10 to 0.16
    pure_noise = [{"similarity": s} for s in [0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10]]
    threshold_2 = get_dynamic_threshold(pure_noise)
    print(f"Case 2 (Pure Noise): threshold={threshold_2:.4f} (expected: >= 0.25)")
    assert threshold_2 >= 0.25, "Should filter everything out when all scores are below the absolute floor"
    
    # --- Case 3: Mixed Dataset (Two distinct clusters) ---
    # User searches for 'dog' and has a mix of dogs (0.24-0.31) and cats (0.12-0.17)
    mixed_data = [{"similarity": s} for s in [0.31, 0.30, 0.29, 0.28, 0.27, 0.26, 0.25, 0.24, 0.17, 0.16, 0.15, 0.14, 0.13, 0.12]]
    threshold_3 = get_dynamic_threshold(mixed_data)
    print(f"Case 3 (Mixed): threshold={threshold_3:.4f} (expected split: ~0.20-0.21)")
    
    # Verify separation
    kept = [m for m in mixed_data if m["similarity"] >= threshold_3]
    discarded = [m for m in mixed_data if m["similarity"] < threshold_3]
    
    print(f"  -> Kept: {[m['similarity'] for m in kept]}")
    print(f"  -> Discarded: {[m['similarity'] for m in discarded]}")
    
    assert all(m["similarity"] >= 0.24 for m in kept), "Should keep all dogs"
    assert all(m["similarity"] <= 0.17 for m in discarded), "Should discard all cats"
    
    # --- Case 4: Narrow Range (All very similar scores, but high) ---
    tight_high = [{"similarity": s} for s in [0.26, 0.258, 0.255, 0.252, 0.25]]
    threshold_4 = get_dynamic_threshold(tight_high)
    print(f"Case 4 (Tight High): threshold={threshold_4:.4f} (expected: 0.1800)")
    assert abs(threshold_4 - 0.18) < 1e-4, "Should keep all when range is tight and scores are high"

    print("=== ALL TESTS PASSED SUCCESSFULLY! ===")

if __name__ == "__main__":
    run_tests()

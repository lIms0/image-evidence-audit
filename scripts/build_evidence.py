from _dispatch import dispatch

if __name__ == "__main__":
    dispatch({
        "queries": "image_evidence_audit.retrieval.build_queries",
        "retrieve": "image_evidence_audit.retrieval.retrieve_evidence_gemini",
        "count-matched": "image_evidence_audit.retrieval.make_count_matched_cache",
    })

from _dispatch import dispatch

if __name__ == "__main__":
    dispatch({
        "acceptance": "image_evidence_audit.analyses.offline_reanalysis",
        "main": "image_evidence_audit.analyses.robustness_and_holm",
        "main-unified": "image_evidence_audit.analyses.unified_controlled_reeval",
        "leakage": "image_evidence_audit.analyses.leakage_controls",
        "ooc": "image_evidence_audit.analyses.ooc_vs_overlap",
        "ooc-unified": "image_evidence_audit.analyses.unified_ooc_vs_overlap",
        "swap": "image_evidence_audit.analyses.unified_image_swap",
        "swap-original": "image_evidence_audit.analyses.image_swap_pairs",
        "supplementary": "image_evidence_audit.analyses.supplementary_analyses",
    })

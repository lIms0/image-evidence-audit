from _dispatch import dispatch

if __name__ == "__main__":
    dispatch({
        "verite": "image_evidence_audit.data.verite_build_usable_set",
        "verite-split": "image_evidence_audit.data.verite_dev_test_split",
        "mmfb": "image_evidence_audit.data.mmfb_build_subset",
        "split-files": "image_evidence_audit.data.make_split_files",
        "visual-cues": "image_evidence_audit.features.extract_visual_cues",
        "clip": "image_evidence_audit.features.compute_clip_scores",
    })

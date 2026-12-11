"""Generate a character-level Target_Sentence mismatch report from predictions CSV."""

from __future__ import annotations

import csv
import difflib
import unicodedata
from pathlib import Path
from typing import List

import pandas as pd


def char_diff_summary(gold: str, pred: str) -> str:
    """Return compact character-level diff operations between gold and pred."""
    sm = difflib.SequenceMatcher(None, pred, gold)
    ops: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        ops.append(f"{tag}(pred[{i1}:{i2}]={pred[i1:i2]!r} -> gt[{j1}:{j2}]={gold[j1:j2]!r})")
    return " | ".join(ops)


def generate_mismatch_report(
    predictions_csv: str | Path = "evaluator/prosody_eval_predictions.csv",
    output_csv: str | Path = "evaluator/target_sentence_mismatch_report.csv",
) -> Path:
    df = pd.read_csv(predictions_csv, encoding="utf-8-sig")
    valid_df = df[df["error"].isna() | (df["error"] == "")].copy()

    rows = []
    for _, r in valid_df.iterrows():
        gt = "" if pd.isna(r["gt_Target_Sentence"]) else str(r["gt_Target_Sentence"])
        pred = "" if pd.isna(r["pred_Target_Sentence"]) else str(r["pred_Target_Sentence"])
        gt_nfc = unicodedata.normalize("NFC", gt.strip())
        pred_nfc = unicodedata.normalize("NFC", pred.strip())
        if gt_nfc != pred_nfc:
            rows.append(
                {
                    "row_index": int(r["row_index"]),
                    "Target_Prosody_word": r["Target_Prosody_word"],
                    "cleft_status": r["cleft_status"],
                    "gt_Target_Sentence": gt,
                    "pred_Target_Sentence": pred,
                    "char_diffs": char_diff_summary(gt_nfc, pred_nfc),
                }
            )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"Saved {len(rows)} Target_Sentence mismatches to {out_path}")
    return out_path


if __name__ == "__main__":
    generate_mismatch_report()

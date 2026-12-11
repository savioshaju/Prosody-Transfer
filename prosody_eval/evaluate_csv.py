"""CSV-based evaluation runner and CLI for Synthetic_data.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .cache import AlignmentDiskCache
from .metrics import (
    TokenConfusion,
    compare_malayalam_sentences,
    compute_phrase_match,
    parse_binary_labels,
)
from .pipeline import StandaloneProsodyPipeline

REQUIRED_COLUMNS = (
    "Source_Sentence",
    "Input_Sentence",
    "Target_Sentence",
    "Target_Prosody_word",
    "Source_Prosody_word",
    "Source_Prosody_labels",
)


def read_ground_truth_csv(csv_path: str | Path) -> pd.DataFrame:
    """Dynamically read Synthetic_data.csv with encoding detection and column validation."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {path}")

    df: Optional[pd.DataFrame] = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError(f"Unable to decode CSV file {path} with standard encodings.")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV {path} is missing required columns: {missing}")
    return df


def evaluate_csv(
    csv_path: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    pipeline: Optional[StandaloneProsodyPipeline] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    requests_per_minute: float = 12.0,
    cache_path: Optional[str | Path] = None,
    resume: bool = True,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run StandaloneProsodyPipeline over Synthetic_data.csv and compute all metrics."""
    df = read_ground_truth_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    out_csv_path = Path(output_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    completed_rows: Dict[int, Dict[str, Any]] = {}
    if resume and out_csv_path.exists():
        prev_df = pd.read_csv(out_csv_path, encoding="utf-8-sig")
        for _, r in prev_df.iterrows():
            completed_rows[int(r["row_index"])] = r.to_dict()

    if pipeline is None:
        cache = AlignmentDiskCache(cache_path) if cache_path else None
        pipeline = StandaloneProsodyPipeline(
            provider=provider,
            model=model,
            requests_per_minute=requests_per_minute,
            cache_path=str(cache.path) if cache and cache.path else None,
        )

    rows_out: List[Dict[str, Any]] = []
    confusion = TokenConfusion()
    invalid_label_count = 0
    label_length_mismatch_count = 0
    phrase_exact_hits = 0
    phrase_token_f1_sum = 0.0
    phrase_eval_count = 0
    target_raw_hits = 0
    target_nfc_hits = 0
    target_chillu_hits = 0
    encoding_only_diffs = 0
    chillu_encoding_only_diffs = 0
    succeeded = 0
    failed = 0

    for idx, row in df.iterrows():
        row_idx = int(idx)
        src_sent = "" if pd.isna(row["Source_Sentence"]) else str(row["Source_Sentence"])
        in_sent = "" if pd.isna(row["Input_Sentence"]) else str(row["Input_Sentence"])
        gt_target = "" if pd.isna(row["Target_Sentence"]) else str(row["Target_Sentence"])
        tgt_prosody = "" if pd.isna(row["Target_Prosody_word"]) else str(row["Target_Prosody_word"])
        gt_src_prosody = "" if pd.isna(row["Source_Prosody_word"]) else str(row["Source_Prosody_word"])
        gt_labels = parse_binary_labels(row["Source_Prosody_labels"])

        if row_idx in completed_rows and not completed_rows[row_idx].get("error"):
            rec = completed_rows[row_idx]
            pred_labels = parse_binary_labels(rec.get("pred_Source_Prosody_labels"))
            pred_src_prosody = str(rec.get("pred_Source_Prosody_word") or "")
            pred_target = str(rec.get("pred_Target_Sentence") or "")
            cleft_status = str(rec.get("cleft_status") or "")
            err = None
            cached_flag = True
            attempts = int(rec.get("attempts") or 0)
        else:
            res = pipeline.run(
                source_sentence=src_sent,
                input_sentence=in_sent,
                target_prosody_word=tgt_prosody,
            )
            pred_labels = res.source_prosody_labels
            pred_src_prosody = res.source_prosody_word
            pred_target = res.target_sentence
            cleft_status = res.cleft_status
            err = res.error
            cached_flag = res.cached
            attempts = res.attempts

        if err:
            failed += 1
        else:
            succeeded += 1

        # Label evaluation
        length_mismatch = False
        invalid_label = False
        if gt_labels is None or pred_labels is None:
            invalid_label = True
            invalid_label_count += 1
        elif len(pred_labels) != len(gt_labels):
            length_mismatch = True
            label_length_mismatch_count += 1
        else:
            confusion.update(pred_labels, gt_labels)

        # Phrase evaluation
        pm = compute_phrase_match(pred_src_prosody, gt_src_prosody)
        if not err:
            phrase_eval_count += 1
            if pm["phrase_exact_match"]:
                phrase_exact_hits += 1
            phrase_token_f1_sum += pm["phrase_token_f1"]

        # Malayalam Target_Sentence comparison with Unicode NFC + Chillu normalization
        tm = compare_malayalam_sentences(pred_target, gt_target)
        if not err:
            if tm["raw_exact_match"]:
                target_raw_hits += 1
            if tm["nfc_exact_match"]:
                target_nfc_hits += 1
            if tm["chillu_exact_match"]:
                target_chillu_hits += 1
            if tm["encoding_only_diff"]:
                encoding_only_diffs += 1
            if tm["chillu_encoding_only_diff"]:
                chillu_encoding_only_diffs += 1

        row_record = {
            "row_index": row_idx,
            "Source_Sentence": src_sent,
            "Input_Sentence": in_sent,
            "Target_Prosody_word": tgt_prosody,
            "gt_Source_Prosody_word": gt_src_prosody,
            "pred_Source_Prosody_word": pred_src_prosody,
            "gt_Source_Prosody_labels": json.dumps(gt_labels) if gt_labels is not None else "",
            "pred_Source_Prosody_labels": json.dumps(pred_labels) if pred_labels is not None else "",
            "gt_Target_Sentence": gt_target,
            "pred_Target_Sentence": pred_target,
            "cleft_status": cleft_status,
            "phrase_exact_match": pm["phrase_exact_match"],
            "phrase_token_f1": pm["phrase_token_f1"],
            "target_raw_exact_match": tm["raw_exact_match"],
            "target_nfc_exact_match": tm["nfc_exact_match"],
            "target_chillu_exact_match": tm["chillu_exact_match"],
            "encoding_only_diff": tm["encoding_only_diff"],
            "chillu_encoding_only_diff": tm["chillu_encoding_only_diff"],
            "invalid_label": invalid_label,
            "label_length_mismatch": length_mismatch,
            "cached": cached_flag,
            "attempts": attempts,
            "error": err or "",
        }
        rows_out.append(row_record)

        # Flush incrementally so --resume works after any interruption
        pd.DataFrame(rows_out).to_csv(
            out_csv_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL
        )

    tok_metrics = confusion.metrics()
    total_samples = len(df)
    stats = pipeline.focus_aligner.stats

    report = {
        "total_samples": total_samples,
        "succeeded_samples": succeeded,
        "failed_samples": failed,
        "alignment_precision": tok_metrics["precision"],
        "alignment_recall": tok_metrics["recall"],
        "alignment_f1": tok_metrics["f1"],
        "source_phrase_exact_match_accuracy": round(
            phrase_exact_hits / max(phrase_eval_count, 1), 4
        ),
        "source_phrase_token_f1": round(
            phrase_token_f1_sum / max(phrase_eval_count, 1), 4
        ),
        "target_sentence_raw_exact_match_accuracy": round(
            target_raw_hits / max(succeeded, 1), 4
        ),
        "target_sentence_nfc_exact_match_accuracy": round(
            target_nfc_hits / max(succeeded, 1), 4
        ),
        "target_sentence_chillu_exact_match_accuracy": round(
            target_chillu_hits / max(succeeded, 1), 4
        ),
        "unicode_encoding_only_diffs": encoding_only_diffs,
        "chillu_encoding_only_diffs": chillu_encoding_only_diffs,
        "invalid_label_count": invalid_label_count,
        "label_length_mismatch_count": label_length_mismatch_count,
        "api_stats": {
            "total_requests": stats.total_requests,
            "cache_hits": stats.cache_hits,
            "retries": stats.retries,
            "rate_limit_errors": stats.rate_limit_errors,
            "transient_errors": stats.transient_errors,
            "fatal_errors": stats.fatal_errors,
        },
        "predictions_csv": str(out_csv_path),
    }

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Evaluate English-Malayalam Prosody Alignment & Cleft Pipeline on Synthetic_data.csv"
    )
    parser.add_argument("--csv", default="Synthetic_data.csv", help="Path to ground-truth CSV")
    parser.add_argument(
        "--output-csv",
        default="evaluator/prosody_eval_predictions.csv",
        help="Path to save row-level predictions CSV",
    )
    parser.add_argument(
        "--report-json",
        default="evaluator/prosody_eval_report.json",
        help="Path to save summary evaluation report JSON",
    )
    parser.add_argument(
        "--cache-path",
        default="evaluator/prosody_align_cache.jsonl",
        help="Path to persistent alignment cache JSONL",
    )
    parser.add_argument("--provider", default=None, help="LLM provider (default: gemini)")
    parser.add_argument("--model", default=None, help="LLM model name (default: gemini-3.5-flash-lite)")
    parser.add_argument("--rpm", type=float, default=12.0, help="Requests per minute limit (default: 12)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max rows to evaluate")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume from existing output CSV")
    args = parser.parse_args(argv)

    report = evaluate_csv(
        csv_path=args.csv,
        output_csv=args.output_csv,
        report_json=args.report_json,
        provider=args.provider,
        model=args.model,
        requests_per_minute=args.rpm,
        cache_path=args.cache_path,
        resume=not args.no_resume,
        limit=args.limit,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

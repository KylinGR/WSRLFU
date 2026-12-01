Generate the parent study's original held-out-home DATA tree and its official_sealed.json.gz from the trained model. With Python 3.10 or later run the following from this directory in a fresh output directory.

    python3 later.py collect "$DATA" "$PATHS/official_sealed.json.gz" "$OUT/late.json.gz"
    python3 later.py score "$DATA" "$OUT/late.json.gz" "$OUT/results.json"
    cmp "$OUT/results.json" expected/results.json

The collection process constructs answers from the original camera proposals, scores and sealed steps. The grading process alone uses the author's boxes.

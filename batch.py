"""Score compatible transaction CSV files locally without retaining their inputs."""
import csv
import io

from predictor import FEATURES

MAX_CSV_BYTES = 160 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_CSV_BYTES + 1024 * 1024  # multipart overhead
MAX_ROWS = 300_000


def score_csv(binary, predictor):
    uploaded = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["input_row", "status", "decision", "score", "threshold", "actual_class", "error"])
    totals = dict(rows=0, scored=0, flagged=0, not_flagged=0, invalid=0, labeled=0,
                  true_positive=0, false_positive=0, true_negative=0, false_negative=0)
    try:
        reader = csv.reader(uploaded, strict=True)
        header = next(reader, None)
        if not header:
            raise ValueError("The CSV is empty. Download the sample CSV to see the format.")
        header = [name.strip() for name in header]
        if len(set(header)) != len(header) or any(not name for name in header):
            raise ValueError("The CSV header contains empty or duplicate column names.")
        if len(header) > 64:
            raise ValueError("The CSV may have at most 64 columns.")
        lookup = {name: index for index, name in enumerate(header)}
        missing = [name for name in FEATURES if name not in lookup]
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing) + ".")
        positions = [(name, lookup[name]) for name in FEATURES]
        class_pos = lookup.get("Class")
        for input_row, cells in enumerate(reader, start=2):
            if input_row > MAX_ROWS + 1:
                raise ValueError("A CSV may contain at most 300,000 records. Split larger files.")
            if not cells or not any(cell.strip() for cell in cells):
                continue
            totals["rows"] += 1
            label = ""
            try:
                if len(cells) != len(header):
                    raise ValueError("Column count does not match the header.")
                features = {}
                for name, idx in positions:
                    try:
                        features[name] = float(cells[idx])
                    except ValueError:
                        raise ValueError(f"{name} must be numeric and not blank.") from None
                if class_pos is not None and cells[class_pos].strip():
                    try:
                        numeric = float(cells[class_pos])
                    except ValueError:
                        raise ValueError("Class must be 0, 1, or blank.") from None
                    if numeric not in (0.0, 1.0):
                        raise ValueError("Class must be 0, 1, or blank.")
                    label = int(numeric)
                result = predictor.predict(features)
            except ValueError as exc:
                totals["invalid"] += 1
                writer.writerow([input_row, "INVALID", "", "", "", "", str(exc)])
                continue
            flagged = result["decision"] == "flag_for_review"
            totals["scored"] += 1
            totals["flagged" if flagged else "not_flagged"] += 1
            if label != "":
                totals["labeled"] += 1
                outcome = ("true_positive" if flagged else "false_negative") if label else (
                    "false_positive" if flagged else "true_negative")
                totals[outcome] += 1
            writer.writerow([input_row, "SCORED", result["decision"], format(result["score"], ".17g"),
                             format(result["threshold"], ".17g"), label, ""])
    except UnicodeDecodeError:
        raise ValueError("Save the file as UTF-8 CSV, then upload it again.") from None
    except csv.Error:
        raise ValueError("Could not read the CSV. Check the commas and quotes.") from None
    finally:
        # The request owns and closes the uploaded file, not this wrapper.
        uploaded.detach()
    if not totals["rows"]:
        raise ValueError("The CSV has headers but no data rows.")
    return io.BytesIO(buffer.getvalue().encode("utf-8-sig")), totals

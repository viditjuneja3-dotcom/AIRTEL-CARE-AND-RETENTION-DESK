import csv
from pathlib import Path
from collections import Counter


# --------------------------------------------------
# 1. SUBSCRIBER DATA SCHEMA
# Keep this schema exactly as specified in the assignment.
# --------------------------------------------------

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},

    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": [
            "P01", "P02", "P03", "P04",
            "P05", "P06", "P07", "P08"
        ]
    },

    "contract": {
        "type": "str",
        "required": True,
        "allowed": [
            "month-to-month",
            "one-year",
            "two-year"
        ]
    },

    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },

    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },

    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },

    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


# --------------------------------------------------
# 2. CHECK WHETHER A VALUE IS MISSING
# --------------------------------------------------

def is_missing(value):
    if value is None:
        return True

    return str(value).strip().lower() in (
        "", "na", "null", "none"
    )


# --------------------------------------------------
# 3. SAFE NUMERIC CONVERSION FUNCTIONS
# These prevent invalid values from crashing the program.
# --------------------------------------------------

def safe_int(value):
    try:
        text = str(value).strip()
        number = float(text)

        if not number.is_integer():
            return None

        return int(number)

    except (ValueError, TypeError, OverflowError):
        return None


def safe_float(value):
    try:
        return float(value)

    except (ValueError, TypeError, OverflowError):
        return None


# --------------------------------------------------
# 4. VALIDATE ONE SUBSCRIBER RECORD
# Returns a list of (field, rule) violations.
# --------------------------------------------------

def validate_record(record, schema):

    violations = []

    for field, rules in schema.items():

        value = record.get(field)

        # Check required / missing value first
        if rules.get("required") and is_missing(value):
            violations.append((field, "required"))
            continue

        # Skip optional missing values
        if is_missing(value):
            continue

        expected_type = rules.get("type")

        # Check data type
        if expected_type == "str":
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue

            converted_value = value

        elif expected_type == "int":
            converted_value = safe_int(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        elif expected_type == "float":
            converted_value = safe_float(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        else:
            continue

        # Check minimum value
        if "min" in rules:
            if converted_value < rules["min"]:
                violations.append((field, "min"))

        # Check maximum value
        if "max" in rules:
            if converted_value > rules["max"]:
                violations.append((field, "max"))

        # Check allowed values
        if "allowed" in rules:
            if converted_value not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations


# --------------------------------------------------
# 5. READ CSV FILE
# Read everything as strings and preserve placeholders.
# --------------------------------------------------

def read_csv_file(file_path):

    with open(file_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        return list(reader)


# --------------------------------------------------
# 6. VALIDATE ALL RECORDS
# Count each field-rule violation.
# --------------------------------------------------

def validate_dataset(records, stage):

    counts = Counter()
    rows_with_violation = 0

    for record in records:

        violations = validate_record(record, SCHEMA)

        if violations:
            rows_with_violation += 1

        for field, rule in violations:
            counts[(field, rule)] += 1

    report_rows = []

    for (field, rule), count in counts.items():

        report_rows.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violation
    })

    return report_rows


# --------------------------------------------------
# 7. MAIN FUNCTION
# Validate raw and cleaned subscriber data.
# --------------------------------------------------

def main():

    Path("outputs").mkdir(exist_ok=True)

    raw_path = Path("data/raw_subscribers.csv")
    clean_path = Path("data/clean/subscribers.csv")

    # Read raw subscriber records
    raw_records = read_csv_file(raw_path)
    all_reports = validate_dataset(raw_records, "raw")
    
    clean_count = 0
    # Read and validate cleaned records if they exist
    if clean_path.exists():
        clean_records = read_csv_file(clean_path)
        clean_count = len(clean_records)
        clean_report = validate_dataset(clean_records, "clean")
        all_reports.extend(clean_report)
    else:
        print(f"Warning: Cleaned dataset not found at {clean_path}. Skipping 'clean' stage validation.")

    # Save validation report
    output_path = "outputs/validation_report.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "stage",
            "field",
            "rule",
            "violations"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_reports)

    print("Schema validation completed!")
    print("Raw subscriber records:", len(raw_records))
    if clean_path.exists():
        print("Clean subscriber records:", clean_count)
    print("Report saved to:", output_path)


# --------------------------------------------------
# 8. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()

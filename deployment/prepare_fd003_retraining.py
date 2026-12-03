
"""Prepare labelled FD003 data for automated retraining."""

from pathlib import Path

from src.data import load_cmapss


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "experimental" / "FD003" / "train_FD003.txt"
OUT = ROOT / "runtime" / "incoming" / "fd003_retraining.csv"
PROCESSED = ROOT / "runtime" / "retraining" / "processed" / OUT.name


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"FD003 dataset not found: {SOURCE}")

    if OUT.exists() or PROCESSED.exists():
        raise FileExistsError(
            "FD003 retraining batch is already queued or processed."
        )

    frame = load_cmapss(SOURCE)

    if frame["unit"].nunique() != 100:
        raise ValueError(
            "Expected 100 engine trajectories in the FD003 training dataset."
        )

    frame["unit"] += 1000

    frame["failure_observed"] = 0
    final_rows = frame.groupby("unit")["cycle"].idxmax()
    frame.loc[final_rows, "failure_observed"] = 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)

    print(f"Created: {OUT}")
    print(
        f"Engines: {frame['unit'].nunique()} | "
        f"Rows: {len(frame)} | "
        f"Failures: {int(frame['failure_observed'].sum())}"
    )


if __name__ == "__main__":
    main()

"""Demonstrate the one-line API on the scikit-learn Diabetes dataset."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from ascqr import conformal_interval, evaluate_intervals


def main() -> None:
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    intervals = conformal_interval(X_train, y_train, X_test, coverage=0.90, random_state=42)
    metrics = evaluate_intervals(y_test, intervals, coverage=0.90)
    print(intervals.head().to_string(float_format=lambda value: f"{value:.3f}"))
    print({name: round(value, 6) if isinstance(value, float) else value for name, value in metrics.items()})


if __name__ == "__main__":
    main()

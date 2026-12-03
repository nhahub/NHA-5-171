
"""Initialize MLflow with saved evaluations and the selected classifier."""

from deployment.import_experiments import import_experiments
from deployment.registry import register_model


def main():
    """Initialize experiment tracking and the model registry."""
    import_experiments()
    register_model()

    print("MLflow bootstrap complete.")


if __name__ == "__main__":
    main()

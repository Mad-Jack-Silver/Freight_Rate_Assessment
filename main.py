import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import train  # noqa: E402
import predict  # noqa: E402


def main():
    print("=" * 60)
    print("STEP 1/2: training + validating")
    print("=" * 60)
    train.main()

    print()
    print("=" * 60)
    print("STEP 2/2: generating predictions")
    print("=" * 60)
    predict.main()


if __name__ == "__main__":
    main()

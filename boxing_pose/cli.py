"""Small lazy command dispatcher; help works without loading any model."""
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Boxe : poses du haut du corps et apprentissage des touches.",
        epilog="Exemple : boxing-pose extract --help",
    )
    parser.add_argument("command", choices=["extract", "train", "annotate"])
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv[:1])
    rest = argv[1:]
    if args.command == "extract":
        from .extract import main as run
    elif args.command == "train":
        from .train import main as run
    else:
        from .annotate import main as run
    run(rest)


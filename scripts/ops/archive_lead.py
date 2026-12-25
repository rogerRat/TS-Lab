"""Validate and refresh the completed lead-v0-gradient-alignment result archive."""
import argparse
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PROJECT),str(PROJECT/"scripts/exp/lead-v0-gradient-alignment")]
from status import refresh


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Validate metrics and refresh CSV/config archives")
    parser.add_argument("--wait",action="store_true",help="Completed experiment: validate immediately")
    parser.parse_args()
    refresh()


if __name__=="__main__":main()

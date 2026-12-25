"""Refresh the extfut pilot records through the locked pipeline entry point."""

import sys

from run_lead_method_search_pipeline import main

if __name__ == "__main__":
    sys.argv[1:] = ["--summary", *sys.argv[1:]]
    main()

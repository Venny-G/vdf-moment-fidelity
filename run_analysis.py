"""Run one calculation from the repository root."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Run a VDF resolution study.")
parser.add_argument("study", choices=["weak_beam", "beam_cases", "wind_spectrum", "helios_spectrum", "resolution"])
study = parser.parse_args().study

if study == "weak_beam":
    from weak_beam import write_csv
    write_csv()
elif study == "beam_cases":
    from beam_cases import generate
    generate()
elif study == "wind_spectrum":
    from wind_spectrum import analyze
    analyze()
elif study == "helios_spectrum":
    from helios_spectrum import analyze
    analyze()
else:
    import matplotlib.pyplot as plt
    from resolution import run_study
    run_study(Path(__file__).parent / "results")
    plt.show()

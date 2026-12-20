# Stroop Test Stimulus Sheets & Analysis

<p align="center">
  <img src="screenshot.png" alt="Stroop Test Stimulus Sheets" width="720" />
</p>

Interactive, printable Stroop test stimulus sheet generator with a built-in timer, paired with a p5.js reaction-time starter task and Python reanalysis scripts for the Hedge, Powell & Sumner (2018) Stroop dataset.

**Live Demo:** https://kylemath.github.io/stroop/

## Features

- **Printable Stimulus Sheets (`index.html`)**: Generate randomized 25-, 50-, or 100-item Stroop sheets across **Congruent**, **Incongruent**, and **Neutral (`XXXX`)** conditions, formatted for A4 printing, with an integrated stopwatch timer.
- **Reaction-Time Starter (`rt.html`)**: Browser-based p5.js reaction-time task (PSYCH 302 / 305 Week 7 Stroop starter).
- **Dataset Reanalysis (`analysze_stroop.py`)**: Reanalyzes Stroop effect sizes and test-retest reliability from Hedge, Powell, & Sumner (2018) (`hedge2018-stroop.csv`) and generates summary statistics and figures in `output/`.

## Usage

### Web App
Open [https://kylemath.github.io/stroop/](https://kylemath.github.io/stroop/) directly, or serve locally:

```bash
python3 -m http.server 8765
```

Then visit `http://127.0.0.1:8765/index.html` (stimulus sheets) or `http://127.0.0.1:8765/rt.html` (reaction-time starter).

### Python Analysis
```bash
pip install -r requirements.txt
python3 analysze_stroop.py
```

Outputs are written to `output/` (`numbers.md`, `conditions.png`, `effects.png`, `histograms.png`, `retest.png`).

## Reference

Hedge, C., Powell, G., & Sumner, P. (2018). The reliability paradox: Why robust cognitive tasks do not produce reliable individual differences. *Behavior Research Methods*, 50(3), 1166–1186. https://doi.org/10.3758/s13428-017-0935-1

# Documentation

Every document in this folder, what it is for, and the order to read them in. The code is mapped in [`../src/README.md`](../src/README.md) (the library: data, inputs, models) and [`../scripts/README.md`](../scripts/README.md) (the commands you run).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/system_diagram_dark.png">
  <img alt="LatticeIQ system diagram: outside data feeds a research half (download, frozen data, inputs, walk-forward tests, keep or drop, train once) and a daily half on an AWS server (update prices, rank every stock, price ranges, page data, web server, live track record), which serves the dashboard" src="assets/system_diagram_light.png" width="100%">
</picture>

<sub>Source: [`assets/diagram/system_diagram.html`](assets/diagram/system_diagram.html). Re-render with `python docs/assets/diagram/render.py`.</sub>

## Reading order

```mermaid
flowchart LR
    R["README.md<br/>the product and the headline numbers"] --> F["project-flow.md<br/>the project as 15 steps"]
    F --> M["methodology.md<br/>the methods and the research behind them"]
    M --> A["architecture.md<br/>how the system is built"]
    A --> RS["results.md<br/>every result table"]
    RS --> D["decisions.md<br/>what is in or out, and why"]
    D --> H["holdout-lock.md<br/>the one-time final test"]
    H --> P["PROGRESS.md<br/>to-do list and work log"]
```

| # | Document | Read it to learn | Kept up to date when |
|---|---|---|---|
| 1 | [`../README.md`](../README.md) | What the product does, the headline results, models picked and dropped, requirements, quick start | A result or the product changes |
| 2 | [`project-flow.md`](project-flow.md) | The whole project as one story in 15 steps, with the status of each | A step changes state |
| 3 | [`methodology.md`](methodology.md) | Each method in plain words and the published research behind it (38 references) | A method is added |
| 4 | [`architecture.md`](architecture.md) | The design: the two halves, the pipeline, look-ahead rules, the daily model, the range model, the server, failure handling | The design changes |
| 5 | [`results.md`](results.md) | Every result table, numbered by section (0–8), and the limitations | After every experiment |
| 6 | [`decisions.md`](decisions.md) | Every model, input and product decision with its numbers and the rule it was judged by | After every experiment |
| 7 | [`holdout-lock.md`](holdout-lock.md) | The rules of the one-time 2025–26 test, written before it ran, and its run log | Once (locked 17 Nov 2026) |
| 8 | [`PROGRESS.md`](PROGRESS.md) | The to-do list and the day-by-day work log, newest first | Every working day |

## Reference

| Document | Use it for |
|---|---|
| [`data-sources.md`](data-sources.md) | Every data source, its licence, its coverage of the real index, and known gaps |
| [`data-plan.md`](data-plan.md) | The data upgrade plan (longer, survivorship-free history through WRDS / CRSP) |
| [`market-comparison.md`](market-comparison.md) | What other tools and published research claim, and how we compare |
| [`kaggle-workflow.md`](kaggle-workflow.md) | Running jobs on Kaggle GPUs from the PC |
| [`../app/README.md`](../app/README.md) | Every part of the dashboard |
| [`../deploy/aws/README.md`](../deploy/aws/README.md) | Putting the dashboard on an AWS server, step by step |
| [`../models/README.md`](../models/README.md) | The saved model files, versions, promote and rollback |
| [`../kaggle/README.md`](../kaggle/README.md) | Code that runs inside Kaggle notebooks |
| [`../results/README.md`](../results/README.md) | How experiment outputs are stored |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | Rules for changes, branches and commits |

## How a result travels through the docs

One experiment touches the documents in a fixed order, so the numbers in every file agree:

1. The rule for keeping the change is written in `decisions.md` **before** the run.
2. The run writes `results/<time>_<name>/` (settings, metrics by year).
3. The table goes into `results.md` under a new section number.
4. The verdict (IN / OUT / PENDING, with the one-line reason) goes into `decisions.md` under the rule from step 1.
5. A dated entry goes at the top of the `PROGRESS.md` work log.
6. If the product changes, `README.md`, `project-flow.md` and `architecture.md` are updated.

## Assets

`assets/` holds the images used by the README and these documents: the system diagram (`system_diagram_*.png`, source in `assets/diagram/`), screenshots of the site (`screen_*`, made by `python -m scripts.readme_shots`), result charts (`rank_groups_*`, `rank_ic_by_year_*`, `ablation_*`, `bracket_coverage_*`, `horizons_*`) and the logo. Each image has a light and a dark version and follows GitHub's theme.

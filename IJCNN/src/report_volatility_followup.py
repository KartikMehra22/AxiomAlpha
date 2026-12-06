"""Render the complete verified follow-up report and a reproducible comparison figure."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    base = root/'results/industry_development'
    dirs = {k: base/f'{v}_2026-12-06' for k, v in [('audit', 'training_audit'), ('synthetic', 'volatility_synthetic'), ('real', 'volatility_graphs')]}
    summaries = {k: json.loads((p/'summary.json').read_text()) for k, p in dirs.items()}
    verifications = {k: json.loads((p/'verification.json').read_text()) for k, p in dirs.items()}
    if any(v['status'] != 'verified' for v in verifications.values()):
        raise ValueError('Complete numerical verification before rendering the report')
    report = root/'protocol/VOLATILITY_GRAPH_FOLLOWUP_RESULTS_2026-12-06.md'
    figure = dirs['real']/'followup.png'
    if report.exists() or figure.exists():
        raise FileExistsError('Preserve existing report and figure')
    a, s, r = summaries['audit'], summaries['synthetic'], summaries['real']
    metrics = r['equal_fold_metrics']
    baseline = metrics['identity_ensemble']['qlike']
    primary = r['primary_squared_minus_identity']
    audit_rows = [json.loads(p.read_text()) for p in sorted(dirs['audit'].glob('fold_*.json'))]
    real_rows = [json.loads(p.read_text()) for p in sorted(dirs['real'].glob('fold_*.json'))]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    keys = ['identity_ensemble', 'rolling_ensemble', 'squared_ensemble', 'surprise_ensemble', 'ewma']
    labels = ['No graph', 'Return graph', 'Squared-return graph', 'Surprise graph', 'EWMA']
    values = [metrics[k]['qlike'] for k in keys]
    axes[0].barh(labels, values, color=['#247a9b', '#8999aa', '#bb4938', '#bb4938', '#8999aa'])
    axes[0].invert_yaxis(); axes[0].set_xlim(0, .29)
    for i, value in enumerate(values):
        axes[0].text(value+.002, i, f'{value:.4f}', va='center', fontsize=9)
    axes[0].set_title('Graph changes, original training')
    x = np.arange(3)
    for shift, condition, color in [(-.18, 'identity', '#247a9b'), (.18, 'rolling', '#8999aa')]:
        values = [a['equal_fold_metrics'][f'{setting}_{condition}_ensemble']['qlike'] for setting in ('original', 'initial', 'slower')]
        axes[1].bar(x+shift, values, .35, label=condition, color=color)
    axes[1].set_xticks(x, ['Original', 'Epoch zero eligible', 'Slower + epoch zero'])
    axes[1].tick_params(axis='x', labelsize=8)
    axes[1].set_ylim(0, .30); axes[1].legend(frameon=False, fontsize=9)
    axes[1].set_title('Training changes, original graphs')
    for ax in axes:
        ax.set_xlabel('Equal-year mean QLIKE; lower is better')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Volatility graphs and training diagnostics | development results')
    fig.text(.5, .01, '2000–2018 · 30 industry portfolios · 5-seed ensembles · Post-hoc comparisons, not independent confirmation', ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .05, 1, .93]); fig.savefig(figure, dpi=170); plt.close(fig)

    lines = ['# Volatility graph and training follow-up — 6 December 2026', '', '## Decision', '',
             'The specified follow-up is complete. Neither changing the graph to squared-return/variation-surprise relationships nor the two training changes establishes added graph forecasting value. Preserve the original negative finding and do not add a reliability gate on this evidence. Stop extending this architecture merely to obtain a favorable result.', '',
             'This study was specified after the previous benchmark was inspected. Its [protocol](VOLATILITY_GRAPH_FOLLOWUP_PROTOCOL_2026-12-06.md) fixes the follow-up before these runs, but does not undo earlier research selection. All real-data results remain retrospective development on the same revised historical snapshot. There is no independent confirmation, causal contagion claim or established paper contribution.', '',
             '## Completed work', '',
             '- Training audit: 19 annual folds, two graph conditions, five seeds and three settings = **570 neural fits**.',
             '- Fresh synthetic diagnostics: 24 panels, 11 conditions and two neural seeds = **528 fits**, using generator seeds 307 and 401 rather than the previous 101 and 211.',
             '- Real-data graph comparison: 19 annual folds, nine conditions and five seeds = **855 fits**. Total follow-up fits: **1,953**; some intentionally reproduce earlier configurations.',
             '- **65 tests passed.** The new tests cover exact frozen-fitter reproduction on a small fixture, future-data isolation, lagged EWMA construction, graph degree preservation and independent versus grouped optimization.',
             '- Full saved predictions, all losses and ensembles, selected checkpoints, dates and hashes were independently recomputed for all three runs. Largest absolute metric discrepancies were at floating-point rounding scale. Full forecast arrays remain locally ignored; prior benchmark files and code were preserved.', '',
             '![Follow-up comparison](../results/industry_development/volatility_graphs_2026-12-06/followup.png)', '',
             '## Check A: early training checkpoints', '',
             'The instrumented original fitter reproduced all 190 original identity/rolling fits and selected epochs. Maximum absolute forecast difference was '+f'{max(max(row["reproduction_max_absolute_errors"].values()) for row in audit_rows):.3g}'+', within the prespecified numerical comparison tolerance. The original five-seed identity and rolling scores were reproduced.', '',
             '| Training setting | No-graph QLIKE | Return-graph QLIKE | Graph minus no graph |', '| --- | ---: | ---: | ---: |']
    for setting in ('original', 'initial', 'slower'):
        identity = a['equal_fold_metrics'][f'{setting}_identity_ensemble']['qlike']
        graph = a['equal_fold_metrics'][f'{setting}_rolling_ensemble']['qlike']
        lines.append(f'| {setting} | {identity:.6f} | {graph:.6f} | {graph-identity:+.6f} |')
    lines += ['', '`original` uses Adam .01, maximum 80 epochs, with epoch zero ineligible. `initial` allows epoch zero with the same optimizer. `slower` uses Adam .001, a 240-epoch cap and epoch-zero eligibility. The last setting changes both rate and cap and is not a pure rate experiment. Epoch zero is a small randomly initialized correction to persistence, not exactly persistence.', '',
              '| Setting | Fits | Epoch zero selected | Epoch one selected | Median selected epoch | Training hit cap | Best checkpoint at cap |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for setting in ('original', 'initial', 'slower'):
        training = [value for row in audit_rows for key, value in row['training'].items() if key.startswith(setting+'_')]
        lines.append(f'| {setting} | {len(training)} | {sum(t["best_epoch"] == 0 for t in training)} | {sum(t["best_epoch"] == 1 for t in training)} | {np.median([t["best_epoch"] for t in training]):.1f} | {sum(t["epochs_run"] == t["maximum_epochs"] for t in training)} | {sum(t["best_at_epoch_limit"] for t in training)} |')
    lines += ['',
              'The slower setting reduced epoch-one selection from 45/190 to 1/190, yet worsened mean evaluation QLIKE. Therefore fewer early checkpoints do not by themselves establish better forecasting. Four slower fits selected their maximum epoch, so convergence is not established either.', '',
              'For 17/190 original fits, the untrained validation score was better than the selected trained checkpoint; only seven of those belonged to the 45 epoch-one selections. Permitting the initial network is a reasonable diagnostic, but it worsened aggregate evaluation here. Validation-year selection did not generalize uniformly to the following year. Initial selection also changes the stopping path, explaining why it is not simply a retrospective replacement of those 17 forecasts.', '',
              'In 20/190 original fits, the first epoch lowered full training loss while raising validation loss. This is consistent with generalization or distribution mismatch, not proof of its cause. Full train/validation traces and target-to-persistence ratios are retained. Do not infer a software failure or universal neural-model failure from these counts.', '',
              '## Check B: volatility-based graphs', '',
              'All graph variants below use the original fitting procedure, identical node information, annual splits and five initialization seeds. The new candidates use correlations of squared log returns or normalized surprises computed from squared returns and one-session-lagged EWMA. No forecast target is used to estimate a graph. Each new graph has one relabeling and one degree-preserving rewire; these are limited controls, not a sampled null distribution.', '',
              '| Model | Mean QLIKE | RMS-scale MAE |', '| --- | ---: | ---: |']
    for name, values in metrics.items():
        if '_seed_' not in name:
            lines.append(f'| {name} | {values["qlike"]:.6f} | {values["rms_mae"]:.6f} |')
    lines += ['', f'The prespecified squared-minus-identity primary difference is **{primary["point"]:+.6f}**, or **{100*(metrics["squared_ensemble"]["qlike"]/baseline-1):.2f}% worse** relative to identity. Squared-return graphs improve annual QLIKE in **{primary["lower_qlike_folds"]}/19 years**. The surprise graph is **{100*(metrics["surprise_ensemble"]["qlike"]/baseline-1):.2f}% worse** on average. Both new graphs beat their randomized controls on the aggregate score but fail to beat no graph.', '',
              '| Block length | Conditional 95% interval: squared minus identity |', '| --- | --- |']
    for width, bounds in primary['conditional_block_intervals_95'].items():
        lines.append(f'| {width} | [{bounds[0]:+.6f}, {bounds[1]:+.6f}] |')
    lines += ['', f'The nonoverlapping phase-zero difference is {primary["nonoverlapping_phase_zero"]:+.6f}. These are exploratory fixed-forecast block summaries; they omit fitting/research-selection uncertainty and cross-year dependence. Positive intervals are not claimed as confirmatory significance. No significance claims are made for the other comparisons.', '',
              '| Seed | Squared graph minus identity QLIKE |', '| --- | ---: |']
    for seed in (17, 31, 47, 73, 101):
        lines.append(f'| {seed} | {metrics[f"squared_seed_{seed}"]["qlike"]-metrics[f"identity_seed_{seed}"]["qlike"]:+.6f} |')
    lines += ['', 'Seed 47 again favors a graph while the other four do not. All five remain included; no favorable-seed selection is permitted.', '',
              '| Year | No graph | Return graph | Squared graph | Surprise graph |', '| --- | ---: | ---: | ---: | ---: |']
    for row in real_rows:
        lines.append(f'| {row["year"]} | '+' | '.join(f'{row["metrics"][key+"_ensemble"]["qlike"]:.6f}' for key in ('identity', 'rolling', 'squared', 'surprise'))+' |')
    lines += ['', '## Fresh synthetic diagnostics', '',
              'Each row averages the fixed new generator seeds and, for transmission cases, both coupling strengths. Settings are paired and dependent, not independent discoveries. Known pairing is structural oracle information only in stable/changing cases; in null mechanisms it is an arbitrary graph.', '',
              '| Mechanism | Noise | No graph | Return graph | Squared graph | Surprise graph | Known/arbitrary pairing |', '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for mechanism in ('independent', 'common', 'stable', 'changing'):
        for noise in ('signed', 'gaussian'):
            rows = [row for row in s['settings'] if row['setting']['mechanism'] == mechanism and row['setting']['noise'] == noise]
            lines.append(f'| {mechanism} | {noise} | '+' | '.join(f'{np.mean([row["metrics"][key+"_ensemble"]["qlike"] for row in rows]):.6f}' for key in ('identity', 'rolling', 'squared', 'surprise', 'known'))+' |')
    lines += ['', '| Transmission setting | Return recall / precision | Squared recall / precision | Surprise recall / precision |', '| --- | --- | --- | --- |']
    for mechanism in ('stable', 'changing'):
        for noise in ('signed', 'gaussian'):
            rows = [row for row in s['settings'] if row['setting']['mechanism'] == mechanism and row['setting']['noise'] == noise]
            cells = [' / '.join(f'{np.mean([row["structural_recovery"][key][metric] for row in rows]):.3f}' for metric in ('recall', 'precision')) for key in ('rolling', 'squared', 'surprise')]
            lines.append(f'| {mechanism}, {noise} | '+' | '.join(cells)+' |')
    lines += ['',
              'In low-noise stable transmission, squared-return graphs recover roughly 93% of true edges versus 46% for return graphs, but their precision is only about 21%. With four nominated neighbors and only one true partner, many irrelevant edges are expected. The forecast improvement is small in that setting and does not carry through to the noisy stable or changing cases. This is consistent with dilution by extra neighbors, but the experiment does not isolate dilution as the cause.', '',
              'The known-pairing oracle retains a clearer forecasting advantage in transmission cases. Conversely, graph aggregation sometimes helps in common-factor cases with no direct cross-node variance transmission. Structural recovery, forecasting accuracy and causal interpretation are separate questions. None of these results establishes a real-market contagion mechanism.', '',
              '## Research decision and remaining limits', '',
              'The evidence now supports ending this round of graph and optimizer tuning. It does not support a claimed graph improvement, a reliability gate, or selecting a favorable seed. The code and negative results remain useful as a reproducible benchmark, but a publishable contribution and venue readiness are still unproven.', '',
              'A justified next work package is to audit the separately identified international volatility benchmark, including provenance, reuse conditions, date alignment and original preprocessing, before evaluating a fixed model specification there. That dataset would test a different measurement setting; overlapping market history still limits independence. If the dataset cannot be used credibly, reassess the paper question rather than continue searching these years for a favorable result.', '',
              'All existing limitations remain: daily squared-return proxies, revised data vintages, one graph window/neighbor rule, a small architecture, limited graph nulls, two fresh simulation seeds, overlapping outcomes, training selection and no prospective validation. The optimizer audit includes cap-selected fits. No new data acquisition, external publication, product modification or reliability gate was performed.', '',
              '## Reproduce and inspect', '',
              'Run from the repository root using new output directories. The code rejects overwrites; full predictions must remain under the ignored local artifact directory.', '', '```sh',
              'PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -p no:cacheprovider IJCNN/tests -q',
              '# Repeat with mode audit, synthetic, or real and a distinct directory for each:',
              'PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/run_volatility_followup.py real --output-dir /tmp/volatility-followup-new --local-dir IJCNN/data/local_artifacts/volatility-followup-new',
              'PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python IJCNN/src/verify_volatility_followup.py /tmp/volatility-followup-new IJCNN/data/local_artifacts/volatility-followup-new --output /tmp/volatility-followup-new/verification.json', '```', '',
              'The audit mode additionally requires the preserved original benchmark reports and local prediction archives. Manifests record protocol, dependency-source and input hashes. The report/figure renderer is `src/report_volatility_followup.py`; it reads the three dated verified runs and refuses to overwrite this report.', '']
    for key, directory in dirs.items():
        relative = '../results/industry_development/'+directory.name
        lines.append(f'- {key}: [summary]({relative}/summary.json) · [manifest]({relative}/manifest.json) · [verification]({relative}/verification.json). Individual fold/setting files retain every training trace and score.')
    with report.open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
    print(report)
    print(figure)


if __name__ == '__main__':
    main()

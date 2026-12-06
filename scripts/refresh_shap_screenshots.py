"""Refresh SHAP HTML/PNG from persisted values without recomputing explanations.

By default each chart is rewritten in place beside its saved shap_*.json. With
--output-dir the charts go to a new, empty directory instead, leaving the
prediction runs (and their run_manifest.json output hashes) untouched.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from libs.shap_visualization import build_force_plot, shap_chart_stem


def render_chart(record, output_dir):
    """Write the chart HTML for one saved explanation and return its path."""
    fig = build_force_plot(
        record['shap_values'],
        record['feature_names'],
        record['base_values'],
        fighter1_name=record['fighter1'],
        fighter2_name=record['fighter2'],
        win_prob=record['prediction_probability'],
    )
    html_path = Path(output_dir) / f"{shap_chart_stem(record['fighter1'], record['fighter2'])}.html"
    fig.write_html(html_path)
    return html_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('event_dirs', nargs='+', type=Path, help='Prediction run directories with */shap_*.json')
    parser.add_argument('--fighter1', help='Refresh only this fighter1 instead of every saved chart.')
    parser.add_argument('--output-dir', type=Path, help='Write charts to this new, empty directory instead of in place.')
    parser.add_argument('--no-screenshots', action='store_true', help='Write HTML only, without PNG screenshots.')
    args = parser.parse_args(argv)

    sources = [source for event_dir in args.event_dirs for source in sorted(event_dir.glob('*/shap_*.json'))]
    records = [(source, json.loads(source.read_text(encoding='utf-8'))) for source in sources]
    records = [(s, r) for s, r in records if not args.fighter1 or r['fighter1'] == args.fighter1]
    if args.output_dir is not None:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise FileExistsError(f'Output directory is not empty: {args.output_dir}')
        stems = [shap_chart_stem(r['fighter1'], r['fighter2']) for _, r in records]
        if len(stems) != len(set(stems)):
            raise ValueError('Chart name collision between event directories')
        args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_screenshots:
        from libs.screenshot import take_screenshots

    for source, record in records:
        render_chart(record, args.output_dir or source.parent)
        if args.output_dir is None and not args.no_screenshots:
            take_screenshots(str(source.parent))
        print('Refreshed', source, flush=True)
    if args.output_dir is not None and not args.no_screenshots:
        take_screenshots(str(args.output_dir))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

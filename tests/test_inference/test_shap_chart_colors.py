"""SHAP chart colors follow the corners: red favors fighter1, blue favors fighter2."""
import importlib.util
import json
from pathlib import Path

import pytest

from libs.shap_visualization import BLUE_CORNER_COLOR, RED_CORNER_COLOR, build_force_plot

FEATURES = ['win_diff', 'age_diff', 'ko_diff', 'reach_diff']


def _traces(fig):
    by_color = {trace.marker.color: trace for trace in fig.data}
    return by_color[RED_CORNER_COLOR], by_color[BLUE_CORNER_COLOR]


def _bars(trace):
    return {y: x for y, x in zip(trace.y, trace.x) if x is not None}


def test_red_bars_favor_red_corner_and_blue_bars_favor_blue_corner():
    fig = build_force_plot([0.03, -0.02, 0.01, -0.005], FEATURES, 0.6, 'alex red', 'blake blue', win_prob=0.615)

    red, blue = _traces(fig)
    assert red.name == 'Favors alex red (red corner)'
    assert blue.name == 'Favors blake blue (blue corner)'
    assert _bars(red) == {'win_diff': 0.03, 'ko_diff': 0.01}
    assert _bars(blue) == {'age_diff': -0.02, 'reach_diff': -0.005}
    assert red.legendrank < blue.legendrank


@pytest.mark.parametrize('values, empty_side', [
    ([-0.02, -0.012, -0.01, -0.003], 'red'),
    ([0.02, 0.012, 0.01, 0.003], 'blue'),
])
def test_one_sided_chart_still_explains_both_colors(values, empty_side):
    fig = build_force_plot(values, FEATURES, 0.596, 'alex red', 'blake blue', win_prob=0.509)

    red, blue = _traces(fig)
    assert fig.layout.showlegend is True
    assert red.showlegend is True and blue.showlegend is True
    empty = red if empty_side == 'red' else blue
    assert _bars(empty) == {}
    # The placeholder keeps a legend entry without adding a category.
    assert len(empty.y) == 1 and empty.y[0] in FEATURES
    assert set(fig.layout.yaxis.categoryarray) == set(FEATURES)


def test_bar_order_keeps_blue_corner_below_red_corner():
    fig = build_force_plot([0.03, -0.02, 0.01, -0.005], FEATURES, 0.6, 'alex red', 'blake blue')

    # Bottom to top: blue bars, then red bars; within each side bars grow upward.
    assert list(fig.layout.yaxis.categoryarray) == ['reach_diff', 'age_diff', 'ko_diff', 'win_diff']


def test_rejects_values_that_do_not_match_features():
    with pytest.raises(ValueError, match='Expected 4 SHAP values'):
        build_force_plot([0.1, 0.2], FEATURES, 0.6, 'alex red', 'blake blue')


def _load_refresh_script():
    path = Path(__file__).resolve().parents[2] / 'scripts' / 'refresh_shap_screenshots.py'
    spec = importlib.util.spec_from_file_location('refresh_shap_screenshots', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_refresh_script_writes_recolored_charts_to_a_new_directory(tmp_path):
    record = {
        'fighter1': 'alex red', 'fighter2': 'blake blue', 'feature_names': FEATURES,
        'feature_values': [[0.0, 0.0, 0.0, 0.0]], 'shap_values': [[-0.02, -0.01, -0.005, -0.001]],
        'base_values': 0.596, 'prediction_probability': 0.56,
    }
    saved = tmp_path / 'run' / 'alex_red_vs_blake_blue' / 'shap_alex_blake.json'
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps(record), encoding='utf-8')
    out = tmp_path / 'charts'
    refresh = _load_refresh_script()

    assert refresh.main([str(tmp_path / 'run'), '--output-dir', str(out), '--no-screenshots']) == 0

    html = (out / 'shap_alex_blake.html').read_text(encoding='utf-8')
    assert 'Favors alex red (red corner)' in html
    assert 'Favors blake blue (blue corner)' in html
    assert sorted(p.name for p in saved.parent.iterdir()) == ['shap_alex_blake.json']
    with pytest.raises(FileExistsError):
        refresh.main([str(tmp_path / 'run'), '--output-dir', str(out), '--no-screenshots'])

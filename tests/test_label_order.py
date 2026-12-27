"""Check that labels.json uses the same class order as training."""

import json

from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_labels_match_training_order() -> None:
    """Class names must be in the order the model was trained on."""
    labels_file = ROOT / 'skills' / 'skin_analysis' / 'labels.json'
    config_file = ROOT / 'outputs' / 'training_config.json'

    labels = json.loads(labels_file.read_text(encoding='utf-8'))
    config = json.loads(config_file.read_text(encoding='utf-8'))

    names = []
    for item in labels['classes']:
        names.append(item['name'])

    assert names == config['class_full_names']

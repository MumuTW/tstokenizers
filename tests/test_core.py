from datasets import load_from_disk
from tstokenizers.codebook import CODE_TO_VALUE, VALUE_TO_CODE
from tstokenizers.serialize_patches import serialize_patches
from tstokenizers.serializer import Serializer
from tstokenizers.transforms import normalize
import numpy as np
import pandas as pd
import pytest

def make_df():
    rng = np.random.default_rng(0)
    data = {'price': rng.normal(50000, 1000, 320), 'return': rng.normal(0, 1e-4, 320)}
    return pd.DataFrame(data, index=pd.RangeIndex(320, name='timestamp'))

def test_codebook():
    assert len(CODE_TO_VALUE) == 9025
    assert sorted(CODE_TO_VALUE.values()) == list(range(-4512, 4513))
    assert VALUE_TO_CODE == {value: code for code, value in CODE_TO_VALUE.items()}

@pytest.mark.parametrize('patch_len', [1, 8, 32])
def test_round_trip(patch_len):
    df = make_df()
    quantiles = df.quantile([0, 0.01, 0.99, 1])
    serializer = Serializer(quantiles, patch_len, quantization_scale=100)
    decoded = serializer.decode(serializer.encode(df))
    error = normalize(decoded, quantiles).to_numpy() - normalize(df, quantiles).to_numpy()
    assert np.abs(error).max() <= np.sqrt(patch_len) * 0.5 / 100 + 1e-9

def test_online_matches_offline(tmp_path, monkeypatch):
    # A fresh cache, so that datasets never reuses the output of older code
    monkeypatch.setattr('datasets.config.HF_DATASETS_CACHE', tmp_path / 'cache')
    df = make_df()
    quantiles = df.quantile([0, 0.01, 0.99, 1])
    df.to_csv(tmp_path / 'data.csv')
    quantiles.to_csv(tmp_path / 'quantiles.csv', index_label='quantile')
    serialize_patches(tmp_path / 'data.csv', tmp_path / 'quantiles.csv', tmp_path / 'patches',
        patch_len=8, patch_spacing=1, quantization_scale=100, num_proc=None)
    patch_texts = load_from_disk(tmp_path / 'patches')['patch_text'][::8]
    assert ''.join(patch_texts) == Serializer(quantiles, 8, 100).encode(df)

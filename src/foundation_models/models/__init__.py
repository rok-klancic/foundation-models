"""Forecasting models behind one interface (see ``base.BaseForecaster``)."""

import os

from foundation_models.paths import MODELS_DIR

# Keep downloaded foundation-model weights inside the (gitignored) repo `models/` folder unless the
# user already configured a Hugging Face cache.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))

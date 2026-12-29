# AgriNova — Smart Agriculture Expert System (Bangladesh)

## Features
- Existing ontology and forward-chaining rule engine (including exception priorities)
- Soil health heuristic, NPK inputs and crop suitability ranking
- Open-Meteo district weather forecast (internet required; no API key)
- Optional Keras plant disease model interface
- Plotly analytics, rule execution visualization and PDF consultation report
- Bangla knowledge-base assistant and Bangladesh district reference map

## Install
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## Optional disease model
Place a trained Keras model at `models/disease_model/model.keras` and a `labels.txt` file in the same folder, one output class per line. Model input must be RGB 224x224, normalized to [0,1]. Install a compatible TensorFlow version separately. The application does not ship a trained disease model and will not fabricate predictions when one is absent.

## Important limitations
- Soil health score and crop suitability percentages are transparent educational heuristics, not laboratory results, yield predictions or official agronomic ratings.
- Bangladesh map displays approximate district reference points, not official boundary polygons or verified district crop statistics.
- Weather forecasts are supplied by Open-Meteo and can change.
- Verify fertilizer doses, disease management and pesticide decisions with current BARC/DAE guidance, soil tests and a qualified local agricultural extension officer.

import os
import json

MODEL_DIR = 'app/trained_models'

registry = {}

for filename in os.listdir(MODEL_DIR):

    if filename.endswith('.pkl'):

        parts = filename.replace(
            '.pkl',
            ''
        ).split('_')

        state_name = parts[0]

        model_name = parts[1]

        registry[state_name] = model_name

with open(

    f'{MODEL_DIR}/model_registry.json',

    'w'

) as file:

    json.dump(
        registry,
        file,
        indent=4
    )

print("\nRegistry Generated:\n")

print(registry)
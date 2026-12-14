# Offline physical caption feedback

This deterministic experiment takes inspiration from the [Physis-Lang paper](https://arxiv.org/abs/2609.40358).
It selects among supplied guidelines using annotated events. It has no language
model, video reader, weight training or automatic data collection.

Each recording has four fields. A globally unique recording ID keeps the same
recording out of multiple splits. Cues describe observable context. Baseline
lists claims made by an existing captioner. Claims lists all supported labels
from an independent annotation. Each label has a matching cue and authored
positive and negative text. Leave no unknown labels in the evaluation set.
Treat omitted claims as unsupported only with exhaustive annotation.

The critic records missing and unsupported claims per recording. A training
error proposes adding or suppressing its label on matching cues. Every round
accepts the best strict validation micro-F1 improvement that also improves
training micro-F1, with deterministic tie breaking. Each label may change once.
Micro-F1 is twice the correct count divided by the sum of predicted and true
counts across recordings, with a perfect score when both are empty. The test
split is scored only after selection. The exported pair contains enabled
additions for the requested cue. Suppression changes the label set without
synthesizing new caption text.

```sh
python -m version.v8.scripts.physical_caption_feedback_v8 version/v8/test_assets/physical_captions.json build/feedback --cue blue_block_pickup
python -m pytest -q tests/test_v8_physical_caption_feedback.py
python -m tests.benchmark_cosmos_physics build/cosmos-physics build/paired --pair build/feedback/pair.json
```

The first command writes feedback.json and pair.json. Use the
[Cosmos checkpoint setup](cosmos-physics-ab.md) for the optional third command.
The benchmark enforces matched token lengths, so arbitrary additions may need
a matching control. The provided example exports the two treatment strings
measured in that benchmark.

The nine synthetic examples exercise the algorithm. The policy learns to add
grasp ordering and suppress an unsupported sliding claim. It declines a bounce
rule because the validation fall has no rebound. On three held-out examples the
result has one correct and one missed claim (micro-F1 2/3). These deliberately
small cases only verify control flow. They cannot establish real-world gains.

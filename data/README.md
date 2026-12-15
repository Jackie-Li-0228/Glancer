# Glancer-Anomaly-50K

The temporally labeled execution-anomaly dataset (**50,817 failure events** across RoboDojo, RoboTwin 2.0, and RoboCasa, plus **12,318 self-collected rollout videos**) is hosted on Hugging Face:

- **Dataset Repo:** https://huggingface.co/datasets/AlexLi0228/Glancer-Anomaly-50K

## Quick Download

```bash
pip install huggingface_hub
huggingface-cli download AlexLi0228/Glancer-Anomaly-50K --repo-type dataset --local-dir ./data/glancer-anomaly-50k
cd ./data/glancer-anomaly-50k
for f in videos/*.tar; do tar -xf "$f"; done
```

## Directory Layout

```text
Glancer-Anomaly-50K/
├── annotations/
│   ├── robodojo_events/              # 24,784 events (20,794 train / 1,775 val / 2,215 test)
│   │   ├── train.jsonl               # Official RoboDojo rollout IDs & source URLs (videos not re-hosted)
│   │   ├── validation.jsonl
│   │   └── test.jsonl
│   └── robotwin_robocasa_events/     # 26,033 events (19,841 train / 2,085 val / 4,107 test)
│       ├── train.jsonl
│       ├── validation.jsonl
│       └── test.jsonl
└── videos/                           # 12,318 self-collected rollout videos (~6.2 GB in 7 tar shards)
    ├── robotwin_00.tar .. robotwin_05.tar
    └── robocasa.tar
```

## Annotation Schemas

- **`robodojo_events/*.jsonl`**: `sample_id`, `split`, `source`, `robodojo_rollout_id`, `task`, `policy`, `robot`, `environment`, `instruction`, `event_id`, `event_type`, `end_time_s`, `frame_times_s`, `video_sha256`, `source_url`.
- **`robotwin_robocasa_events/*.jsonl`**: `sample_id`, `split`, `simulator`, `policy`, `task`, `event_id`, `event_type`, `start_time_s`, `end_time_s`, `key_time_s`, `confidence`, `video_sha256`, `video_relpath`.

## Licensing & Attribution

- **Annotations created by Glancer authors**: released under CC BY 4.0.
- **RoboTwin 2.0 rollouts**: generated with [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (MIT) and open VLA policies ($\pi_{0.5}$, X-VLA, Fast-WAM).
- **RoboCasa rollouts**: generated with [RoboCasa](https://robocasa.ai/) (CC BY 4.0 assets/datasets, MIT code) and open VLA policies ($\pi_0$, $\pi_{0.5}$).
- **RoboDojo**: only our event annotations and official RoboDojo rollout IDs / URLs are distributed; raw RoboDojo rollout videos are not re-hosted.

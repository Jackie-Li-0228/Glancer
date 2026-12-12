# Glancer Failure Dataset

The temporally labeled execution-anomaly dataset (**50,817 failure events** across RoboDojo, RoboTwin 2.0, and RoboCasa, plus **12,318 self-collected rollout videos** and **20,550 balanced 8-frame binary queries**) will be hosted on Hugging Face:

- **Dataset Repo:** Coming soon on Hugging Face

## Quick Download

```bash
pip install huggingface_hub
huggingface-cli download <HF_DATASET_ID> --repo-type dataset --local-dir ./data/glancer-failures
```

## Directory Layout

```text
Glancer-Failures/
├── annotations/
│   ├── robodojo_events/              # 24,784 events (20,794 train / 1,775 val / 2,215 test)
│   │   ├── train.jsonl               # Official RoboDojo rollout IDs & source URLs (videos not re-hosted)
│   │   ├── validation.jsonl
│   │   └── test.jsonl
│   ├── robotwin_robocasa_events/     # 26,033 events (19,841 train / 2,085 val / 4,107 test)
│   │   ├── train.jsonl
│   │   ├── validation.jsonl
│   │   └── test.jsonl
│   └── robotwin_robocasa_queries/    # Balanced 8-frame queries (17,774 train / 2,776 val)
│       ├── train.jsonl
│       └── validation.jsonl
└── videos/                           # 12,318 self-collected rollout videos (~6.67 GB)
    ├── robotwin/<video_id>.mp4
    └── robocasa/<video_id>.mp4
```

## Annotation Schemas

- **`robodojo_events/*.jsonl`**: `sample_id`, `split`, `source`, `robodojo_rollout_id`, `task`, `policy`, `robot`, `environment`, `instruction`, `event_id`, `event_type`, `end_time_s`, `frame_times_s`, `video_sha256`, `source_url`.
- **`robotwin_robocasa_events/*.jsonl`**: `sample_id`, `split`, `simulator`, `policy`, `task`, `event_id`, `event_type`, `start_time_s`, `end_time_s`, `key_time_s`, `confidence`, `video_sha256`, `video_relpath`.
- **`robotwin_robocasa_queries/*.jsonl`**: `sample_id`, `split`, `simulator`, `policy`, `task`, `instruction`, `label` (`1` = anomaly, `0` = normal), `video_id`, `video_relpath`, `frame_times_s`, `official_outcome`.

## Licensing & Attribution

- **Annotations created by Glancer authors**: released under CC BY 4.0.
- **RoboTwin 2.0 rollouts**: generated with [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (MIT) and open VLA policies ($\pi_{0.5}$, X-VLA, Fast-WAM).
- **RoboCasa rollouts**: generated with [RoboCasa](https://robocasa.ai/) (CC BY 4.0 assets/datasets, MIT code) and open VLA policies ($\pi_0$, $\pi_{0.5}$).
- **RoboDojo**: only our event annotations and official RoboDojo rollout IDs / URLs are distributed; raw RoboDojo rollout videos are not re-hosted.

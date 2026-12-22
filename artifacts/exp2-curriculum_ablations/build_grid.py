#!/usr/bin/env python3
"""Generate one shared base configuration and the curriculum-ablation sweep."""
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
SERIES_NAME = 'exp2-curriculum_ablations'
WEIGHTS = [(x, 1.0 - x) for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
SEEDS = (42,)
OBJECTIVES = ('tb', 'db')
SAMPLERS = ('sasrec_curriculum', 'random')
NUM_NEGATIVES = (10, 50)
REWARD_POWERS = (1.0,)
DATASETS = (('beauty', 2014),)
MONITOR = 'val/sft/ndcg@5'
MONITOR_MODE = 'max'


def weight_text(value):
    return f'{float(value):g}'


def build_template(dataset, year, protocol):
    source = f'configs/exp2-tuned-params/tiger_{dataset}_sft.json'
    config = json.loads((ROOT / source).read_text())
    schedule = protocol['shared_schedule']
    batching = protocol['datasets'][dataset]
    config['seed'] = SEEDS[0]
    config['experiment_name'] = f'{dataset}_template'
    config['data'].update(
        reviews_path=f'data/raw/dataframe_format/reviews_{dataset}_{year}.parquet',
        metadata_path=f'data/raw/dataframe_format/meta_{dataset}_{year}.parquet',
        semantic_id_path=f'datasets/semantic_ids/exp2-tuned-params/{dataset}/semantic_ids.json')
    config['dataset'].update(use_verified_only=False, positive_criterion='verified_purchase == True')
    config['dataloader'].update(
        train_batch_size=int(batching['batch_size']), batch_size=int(batching['batch_size']),
        validation_batch_size=int(batching['val_batch_size']), num_workers=4,
        persistent_workers=True)
    checkpoint = f'checkpoints/exp2/loo_split/initial/tiger/{dataset}/best.pt'
    teacher = f'checkpoints/exp2/loo_split/initial/sasrec/{dataset}/best.pt'
    config['method'] = dict(
        name='gflow', reward_model='mixed', reward_epsilon=1e-6,
        reward=dict(normalize='none', components=[]), sasrec=dict(checkpoint_path=teacher))
    config['model']['checkpoint_path'] = checkpoint
    config['optimizer'] = dict(lr=float(schedule['lr']), weight_decay=float(schedule['weight_decay']),
                               betas=[0.9, 0.999], eps=1e-8)
    config['scheduler'] = None
    config['training'] = dict(
        max_epochs=int(schedule['max_epochs']), max_steps=None,
        validate_every_epochs=int(schedule['validate_every']), validate_every_steps=None,
        gradient_accumulation_steps=int(batching['grad_accum']),
        max_grad_norm=float(schedule['max_grad_norm']), use_amp=True,
        amp_dtype=str(schedule['amp_dtype']), log_every_steps=200, progress_bar=False,
        run_validation_at_start=bool(schedule['run_validation_at_start']), save_best=True,
        save_last=False, save_every_epochs=None, monitor=MONITOR,
        monitor_mode=MONITOR_MODE, early_stopping_patience=int(schedule['patience']),
        early_stopping_min_epochs=int(schedule['early_stopping_min_epochs']),
        early_stopping_mode='best', min_delta=0, scheduler_step_on='none',
        val_sample_fraction=batching.get('val_sample_fraction'),
        val_sample_resample=bool(batching.get('val_sample_resample', False)),
        evaluate_generation=True, generation_constrain_valid_sequences=True,
        generation_num_beams=int(schedule['val_num_beams']),
        generation_num_return_sequences=int(schedule['val_num_beams']),
        generation_topk=[int(schedule['val_num_beams'])], test_evaluate_generation=True,
        test_generation_num_beams=int(schedule['eval_num_beams']),
        test_generation_num_return_sequences=int(schedule['eval_num_beams']),
        test_generation_topk=[int(k) for k in schedule['test_ks']])
    config['task01'] = dict(
        dataset=dataset, series_name=SERIES_NAME, source_config=source,
        source_protocol='configs/exp2-tuned-params/finetune_base_matched.json',
        weights=[0.0, 0.0],
        schedule=dict(schedule, monitor=MONITOR, monitor_mode=MONITOR_MODE,
                      save_best=True, save_last=False),
        batching=batching, objective=OBJECTIVES[0],
        seeds=list(SEEDS), objectives=list(OBJECTIVES),
        save_best=True, save_last=False,
        rho=1.0, reward_power=1.0, num_negatives=10,
        sampler=SAMPLERS[0], samplers=list(SAMPLERS),
        num_negatives_grid=list(NUM_NEGATIVES), reward_powers=list(REWARD_POWERS),
        calibration_batches=5,
        calibration_seed=1234, calibration_eps=1e-12, cache_dtype='float32',
        cache_batch_size=32, probe_example_index=0, probe_chunk_size=32,
        probe_eval_every=100, probe_steps=1000, sanity_nll_threshold=6.0,
        teacher_ndcg_threshold=0.02, teacher_sanity_batches=3)
    config['comet'] = dict(enabled=False, project_name='flowrec-exp2-curriculum-ablations')
    return config


def build():
    protocol = json.loads((ROOT / 'configs/exp2-tuned-params/finetune_base_matched.json').read_text())
    templates = {}
    for dataset, year in DATASETS:
        templates[dataset] = build_template(dataset, year, protocol)
    sweep = dict(
        version=1,
        series_name=SERIES_NAME,
        description='Declarative exp2 curriculum-ablation sweep; run.py expands the Cartesian product at launch.',
        dataset=[dataset for dataset, _ in DATASETS],
        seed=list(SEEDS),
        objective=list(OBJECTIVES),
        sampler=list(SAMPLERS),
        num_negatives=list(NUM_NEGATIVES),
        reward_power=list(REWARD_POWERS),
        reward_weights=[
            dict(sasrec=float(relevance), novelty=float(novelty))
            for relevance, novelty in WEIGHTS
        ],
    )
    base = dict(version=1, description='EXP2 curriculum-ablation protocol and dataset templates',
                weights_order=['sasrec', 'novelty'], objectives=list(OBJECTIVES),
                samplers=list(SAMPLERS), num_negatives=list(NUM_NEGATIVES),
                reward_powers=list(REWARD_POWERS), seeds=list(SEEDS), templates=templates)
    (PACKAGE / 'base_config.json').write_text(json.dumps(base, indent=2) + '\n')
    (PACKAGE / 'sweep.json').write_text(json.dumps(sweep, indent=2) + '\n')
    count = (len(DATASETS) * len(SEEDS) * len(OBJECTIVES) * len(SAMPLERS)
             * len(NUM_NEGATIVES) * len(REWARD_POWERS) * len(WEIGHTS))
    print(f'Generated base_config.json and compact sweep.json ({count} expanded runs).')


if __name__ == '__main__':
    build()
